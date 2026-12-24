"""Pure-stdlib routing closure, envelope evaluation, mute-fade pairing, and orphan-sidechain analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk, decode_reagate_chunk
from .indexer import RppIndex, read_envelope_points


def fmt_mmss(sec: float) -> str:
    """Format seconds as MM:SS or MM:SS.d."""
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}" if s % 1 >= 0.05 else f"{m:02d}:{round(s):02d}"


def eval_env_simple(pts: list[tuple[float, float, int]], t: float, side: str = "right") -> float:
    """Evaluate a REAPER envelope at time t, handling coincident vertical-step pairs cleanly.

    side='right' returns the post-step value at duplicate timestamps (t0 == t1);
    side='left' returns the pre-step value immediately before a vertical step at t.
    """
    if not pts:
        return 0.0
    if t < pts[0][0]:
        return pts[0][1]
    if t == pts[0][0]:
        if side == "left":
            return pts[0][1]
        i = 0
        while i + 1 < len(pts) and pts[i + 1][0] == t:
            i += 1
        return pts[i][1]
    if t > pts[-1][0]:
        return pts[-1][1]
    if t == pts[-1][0]:
        if side == "right":
            return pts[-1][1]
        i = len(pts) - 1
        while i > 0 and pts[i - 1][0] == t:
            i -= 1
        return pts[i][1]

    if side == "left":
        lo, hi = 0, len(pts) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pts[mid][0] < t:
                lo = mid
            else:
                hi = mid
        if pts[hi][0] == t and hi + 1 < len(pts) and pts[hi + 1][0] == t:
            return pts[hi][1]
        t0, v0, sh0 = pts[lo]
        t1, v1, _ = pts[hi]
        if sh0 == 1 or abs(t1 - t0) < 1e-9:
            return v0
        return v0 + (v1 - v0) * ((t - t0) / (t1 - t0))

    lo, hi = 0, len(pts) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pts[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    if pts[lo][0] == t:
        return pts[lo][1]
    t0, v0, sh0 = pts[lo]
    t1, v1, _ = pts[hi]
    if sh0 == 1 or abs(t1 - t0) < 1e-9:
        return v0
    return v0 + (v1 - v0) * ((t - t0) / (t1 - t0))


# Backwards-compatible underscore alias
_eval_env_simple = eval_env_simple


def is_muted_by_muteenv_entire_window(
    pts: list[tuple[float, float, int]], st: float, en: float
) -> bool:
    """Return True if a MUTEENV keeps the track muted (< 0.5) across the entire [st, en] window."""
    if not pts:
        return False
    if eval_env_simple(pts, st, side="right") >= 0.5:
        return False
    for t_p, v_p, _ in pts:
        if st < t_p < en and v_p >= 0.5:
            return False
    return eval_env_simple(pts, 0.5 * (st + en), side="right") < 0.5


def active_track_closure(
    idx: RppIndex,
    start_s: float,
    end_s: float,
    respect_mute_env: bool = True,
) -> tuple[set[int], dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    """Compute unmuted tracks sounding inside [start_s, end_s] via items + folders + AUXRECV sends."""
    tmap = idx.get_track_map()
    items = idx.get_items_in_range(start_s, end_s, unmuted_only=True)
    items_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    active: set[int] = set()

    mute_silenced: set[int] = set()
    if respect_mute_env and end_s < 1e8:
        for e in idx.get_all_envelopes(active_only=True):
            if e["env_type"] == "MUTEENV" and e["track_idx"] > 0:
                pts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
                if is_muted_by_muteenv_entire_window(pts, start_s, end_s):
                    mute_silenced.add(e["track_idx"])

    for it in items:
        tidx = it["track_idx"]
        t = tmap.get(tidx)
        if t and not t["effective_muted"] and tidx not in mute_silenced:
            items_by_track[tidx].append(it)
            active.add(tidx)

    sends = idx.get_sends()
    sends_by_src: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in sends:
        if not s["muted"]:
            sends_by_src[s["src_idx"]].append(s)

    changed = True
    while changed:
        changed = False
        for tidx in list(active):
            t = tmap.get(tidx)
            if not t:
                continue
            if t["mainsend"] and t["parent_idx"] > 0:
                p = tmap.get(t["parent_idx"])
                if (
                    p
                    and not p["effective_muted"]
                    and p["idx"] not in mute_silenced
                    and p["idx"] not in active
                ):
                    active.add(p["idx"])
                    changed = True
            for s in sends_by_src.get(tidx, []):
                dst = tmap.get(s["dst_idx"])
                if (
                    dst
                    and not dst["effective_muted"]
                    and dst["idx"] not in mute_silenced
                    and dst["idx"] not in active
                ):
                    active.add(dst["idx"])
                    changed = True

    active_sends_by_dst: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in sends:
        if not s["muted"] and s["src_idx"] in active and s["dst_idx"] in active:
            active_sends_by_dst[s["dst_idx"]].append(s)

    return active, items_by_track, active_sends_by_dst


# Backwards-compatible underscore alias
_active_track_closure = active_track_closure


def compute_routing_closure(idx: RppIndex, leaf_tracks: set[int]) -> tuple[set[int], set[int]]:
    """Return (closure_tracks, fx_send_buses) for a set of active leaf tracks."""
    tmap = idx.get_track_map()
    sends_by_src: dict[int, list[int]] = {}
    for s in idx.get_sends():
        if not s["muted"]:
            sends_by_src.setdefault(int(s["src_idx"]), []).append(int(s["dst_idx"]))

    closure: set[int] = set()
    send_buses: set[int] = set()
    queue = list(leaf_tracks)
    while queue:
        ti = queue.pop()
        if ti <= 0 or ti not in tmap or ti in closure:
            continue
        t = tmap[ti]
        if t.get("effective_muted"):
            continue
        closure.add(ti)
        p = t.get("parent_idx")
        if p and p > 0 and p not in closure:
            queue.append(int(p))
        for dst in sends_by_src.get(ti, ()):
            if dst in tmap and not tmap[dst].get("effective_muted"):
                send_buses.add(dst)
                if dst not in closure:
                    queue.append(dst)
    return closure, send_buses


def send_tap_mode(mode: int) -> str:
    """Translate REAPER AUXRECV send mode integer to a human label."""
    if mode == 3:
        return "PRE-FADER"
    if mode == 1:
        return "PRE-FX"
    return "POST-FADER"


def _fx_status(fx: dict[str, Any]) -> str:
    if fx["offline"]:
        return "OFFLINE"
    if fx["bypassed"]:
        return "BYPASSED"
    if not fx["is_active"] and fx["wet"] > 1e-6:
        return "CHAIN-BYP"
    if fx["wet"] <= 1e-6 and fx["has_wet_env"]:
        return "WET-ENV"
    if fx["wet"] <= 1e-6:
        return "WET-0%"
    return "ACTIVE"


def describe_fx(idx: RppIndex, fx: dict[str, Any], decode_details: bool = False) -> dict[str, Any]:
    """Summarize one FX row with optional Cockos/JSFX parameter decoding."""
    out: dict[str, Any] = {
        "id": fx["id"],
        "slot": fx["slot_idx"] + 1,
        "type": fx["plugin_type"],
        "name": fx["name"],
        "custom_name": fx["custom_name"],
        "preset_name": fx.get("preset_name", ""),
        "comment": fx.get("fx_comment", ""),
        "status": _fx_status(fx),
        "wet": round(fx["wet"], 3),
        "has_wet_env": bool(fx["has_wet_env"]),
        "is_active": bool(fx["is_active"]),
    }
    if decode_details and fx["is_active"]:
        low = fx["name"].lower()
        if "reaeq" in low:
            bands = decode_reaeq_chunk(idx.rpp_path, fx["byte_start"], fx["byte_end"])
            out["reaeq_bands"] = [
                b
                for b in bands
                if b["enabled"]
                and (abs(b["gain_db"]) >= 0.05 or b["type"] in ("HPF", "LPF", "Notch", "BandPass"))
            ]
        elif "reacomp" in low:
            rc = decode_reacomp_chunk(idx.rpp_path, fx["byte_start"], fx["byte_end"])
            if rc:
                out["is_sidechain"] = bool(rc.get("is_sidechain"))
                out["detector_input"] = rc.get("detector_input", "Main L+R")
                out["reacomp"] = {"thresh_db": rc.get("thresh_db"), "ratio": rc.get("ratio")}
        elif "reagate" in low:
            rg = decode_reagate_chunk(idx.rpp_path, fx["byte_start"], fx["byte_end"])
            if rg:
                out["is_sidechain"] = bool(rg.get("is_sidechain"))
                out["detector_input"] = rg.get("detector_input", "Main L+R")
                out["reagate"] = {"thresh_db": rg.get("thresh_db")}
        elif fx["plugin_type"] == "JS" and fx["js_sliders"]:
            out["js_sliders"] = fx["js_sliders"][:120]
    return out


def detect_orphaned_sidechains(
    idx: RppIndex,
    tmap: dict[int, dict[str, Any]],
    active_sends_by_dst: dict[int, list[dict[str, Any]]],
    fx_by_track: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Find active sidechain sends (dst_chan >= 2) whose destination has no active consumer."""
    audioctl_tracks = {pm["track_idx"] for pm in idx.get_param_mods() if pm.get("audioctl_enabled")}
    orphans: list[dict[str, Any]] = []
    for dst_idx, slist in sorted(active_sends_by_dst.items()):
        sc_sends = [s for s in slist if s["dst_chan"] >= 2]
        if not sc_sends:
            continue
        has_active_consumer = dst_idx in audioctl_tracks
        bypassed_sc_fx: list[str] = []
        if not has_active_consumer:
            for f in fx_by_track.get(dst_idx, []):
                low = f["name"].lower()
                dec: dict[str, Any] = {}
                if "reacomp" in low:
                    dec = decode_reacomp_chunk(idx.rpp_path, f["byte_start"], f["byte_end"])
                elif "reagate" in low:
                    dec = decode_reagate_chunk(idx.rpp_path, f["byte_start"], f["byte_end"])
                if dec.get("is_sidechain"):
                    if f["is_active"]:
                        has_active_consumer = True
                        break
                    state = "BYPASSED" if f["bypassed"] else "INACTIVE"
                    bypassed_sc_fx.append(f"#{f['slot_idx'] + 1} {f['name']} ({state})")
        if not has_active_consumer:
            dst_t = tmap.get(dst_idx, {})
            for s in sc_sends:
                src_t = tmap.get(s["src_idx"], {})
                reason = (
                    f"feeds bypassed sidechain FX: {', '.join(bypassed_sc_fx)}"
                    if bypassed_sc_fx
                    else "no active sidechain ReaComp/ReaGate or <PROGRAMENV> AudioCtl on destination"
                )
                orphans.append(
                    {
                        "src_idx": s["src_idx"],
                        "src_name": src_t.get("name", f"#{s['src_idx']}"),
                        "dst_idx": dst_idx,
                        "dst_name": dst_t.get("path", f"#{dst_idx}"),
                        "vol_db": s["vol_db"],
                        "tap_mode": send_tap_mode(s["mode"]),
                        "channels": f"{s['src_chan'] + 1}/{s['src_chan'] + 2}->{s['dst_chan'] + 1}/{s['dst_chan'] + 2}",
                        "reason": reason,
                    }
                )
    return orphans


def analyze_routing(idx: RppIndex, song_query: str | None = None) -> dict[str, Any]:
    """Signal-flow tree with folder nesting, AUXRECV sends, tap modes, sidechains, and decoded FX."""
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        active_set, _, active_sends_by_dst = active_track_closure(
            idx, song["start_s"], song["end_s"]
        )
        scope_name = song["name"]
    else:
        active_set = {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        active_sends_by_dst = defaultdict(list)
        for s in idx.get_sends():
            if not s["muted"] and s["src_idx"] in active_set and s["dst_idx"] in active_set:
                active_sends_by_dst[s["dst_idx"]].append(s)
        scope_name = "ALL UNMUTED TRACKS"

    fx_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in idx.get_fx():
        fx_by_track[f["track_idx"]].append(f)

    pmods_by_fx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pm in idx.get_param_mods():
        if pm["fx_id"] is not None and pm.get("audioctl_enabled"):
            pmods_by_fx[pm["fx_id"]].append(pm)

    orphaned_sidechains = detect_orphaned_sidechains(idx, tmap, active_sends_by_dst, fx_by_track)
    master_fx = [describe_fx(idx, f, decode_details=True) for f in fx_by_track.get(0, [])]
    nodes: list[dict[str, Any]] = []
    for tidx in sorted(active_set):
        t = tmap[tidx]
        af = [
            describe_fx(idx, f, decode_details=True)
            for f in fx_by_track.get(tidx, [])
            if f["is_active"]
        ]
        for fx_desc in af:
            pms = pmods_by_fx.get(fx_desc["id"], [])
            if pms:
                fx_desc["audioctl_params"] = [pm["param_name"] or pm["param_idx"] for pm in pms]
        inf = [f for f in fx_by_track.get(tidx, []) if not f["is_active"]]
        sends_in = [
            {
                "src_idx": s["src_idx"],
                "src_name": tmap[s["src_idx"]]["name"],
                "vol_db": s["vol_db"],
                "mode": s["mode"],
                "tap_mode": send_tap_mode(s["mode"]),
                "src_chan": s["src_chan"],
                "dst_chan": s["dst_chan"],
                "is_sidechain": s["dst_chan"] >= 2,
            }
            for s in active_sends_by_dst.get(tidx, [])
            if s["src_idx"] in tmap
        ]
        if t["depth"] <= 2 or af or sends_in:
            nodes.append(
                {
                    "idx": tidx,
                    "name": t["name"],
                    "depth": t["depth"],
                    "vol_db": t["vol_db"],
                    "pan": round(t["pan"], 2),
                    "mainsend": bool(t["mainsend"]),
                    "active_fx": af,
                    "inactive_fx_count": len(inf),
                    "receives": sends_in,
                }
            )
    return {
        "scope": scope_name,
        "master_fx": master_fx,
        "orphaned_sidechains": orphaned_sidechains,
        "nodes": nodes,
    }


def trace_signal_path(
    idx: RppIndex,
    start_idx: int,
    tmap: dict[int, dict[str, Any]],
    sends_by_src: dict[int, list[dict[str, Any]]],
) -> list[int]:
    """Trace serial path from track -> parent folders (or primary audio send if mainsend=0) -> Master (0)."""
    del idx
    if start_idx == 0:
        return [0]
    path = [start_idx]
    visited = {start_idx}
    cur = start_idx
    while cur != 0:
        t = tmap.get(cur)
        if not t:
            break
        if t["mainsend"]:
            nxt = t["parent_idx"]
        else:
            cand = [
                s
                for s in sends_by_src.get(cur, [])
                if not s["muted"] and s["src_chan"] >= 0 and s["dst_idx"] not in visited
            ]
            cand.sort(key=lambda s: -s["vol_lin"])
            nxt = cand[0]["dst_idx"] if cand else 0
        if nxt in visited:
            break
        path.append(nxt)
        visited.add(nxt)
        cur = nxt
    if path[-1] != 0:
        path.append(0)
    return path


def resolve_track(tmap: dict[int, dict[str, Any]], active_set: set[int], query: str) -> int:
    """Resolve a track query ('master', '0', '#4', '4', exact name, or substring) to track index."""
    q = query.strip()
    if q.lower() == "master" or q == "0":
        return 0
    if q.startswith("#") and q[1:].isdigit():
        ti = int(q[1:])
        if ti in tmap:
            return ti
    if q.isdigit() and int(q) in tmap:
        return int(q)
    ql = q.lower()
    for pool in (active_set, set(tmap.keys())):
        exact = [i for i in sorted(pool) if tmap[i]["name"].lower() == ql]
        if exact:
            return exact[0]
        part = [i for i in sorted(pool) if ql in tmap[i]["path"].lower()]
        if part:
            return part[0]
    raise KeyError(f"Track {query!r} not found.")


_resolve_track = resolve_track


def compute_song_silence_gaps(
    st: float,
    en: float,
    items_by_track: dict[int, list[dict[str, Any]]],
    mute_pts: dict[int, list[tuple[float, float, int]]],
    vol_pts: dict[int, list[tuple[float, float, int]]],
    min_gap_s: float = 3.0,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute (finished_duration_s, fill_pct, silence_gaps) for a song region [st, en]."""
    dur, intervals = max(en - st, 1e-6), []
    for ti, its in items_by_track.items():
        for it in its:
            a, b = max(st, it["pos_s"]), min(en, it["end_s"])
            mid = 0.5 * (a + b)
            if (
                b <= a
                or (ti in mute_pts and eval_env_simple(mute_pts[ti], mid) < 0.5)
                or (ti in vol_pts and eval_env_simple(vol_pts[ti], mid) <= 1e-4)
            ):
                continue
            intervals.append((a - st, b - st))
    merged: list[list[float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    gaps: list[dict[str, Any]] = []
    cur = 0.0
    for a, b in merged:
        if a - cur >= min_gap_s:
            gaps.append(
                {
                    "start_s": round(cur, 2),
                    "end_s": round(a, 2),
                    "dur_s": round(a - cur, 1),
                    "window": f"{fmt_mmss(cur)}-{fmt_mmss(a)} ({a - cur:.0f}s)",
                }
            )
        cur = max(cur, b)
    if dur - cur >= min_gap_s:
        gaps.append(
            {
                "start_s": round(cur, 2),
                "end_s": round(dur, 2),
                "dur_s": round(dur - cur, 1),
                "window": f"{fmt_mmss(cur)}-{fmt_mmss(dur)} ({dur - cur:.0f}s)",
            }
        )
    return (
        round(gaps[0]["start_s"] if gaps else dur, 2),
        min(100.0, round(100.0 * sum(b - a for a, b in merged) / dur, 1)),
        gaps,
    )
