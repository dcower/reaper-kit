"""Pure-stdlib automation transition analyzer, arrangement heatmap, and PLAYRATE/stretch-marker audit."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry
from .analyzers import analyze_mute_fade_pairs, compute_song_silence_gaps
from .decoders_cockos import reaeq_norm_to_bw, reaeq_norm_to_db, reaeq_norm_to_hz, reapitch_norm_to_st
from .indexer import RppIndex, read_envelope_points
from .routing import active_track_closure, eval_env_simple, fmt_mmss

# Re-export alias for API compatibility.
_eval_env_simple = eval_env_simple


def _eval_env_at(pts: list[tuple[float, float, int]], t: float, side: str = "right") -> float:
    return eval_env_simple(pts, t, side=side)


def _fmt_hz(hz: float) -> str:
    return f"{hz / 1000.0:.2f}kHz" if hz >= 1000.0 else f"{hz:.0f}Hz"


def _fmt_env_val(env_type: str, param_name: str, v: float, fx_name: str = "", param_idx: str = "") -> str:
    if env_type in ("VOLENV2", "VOLENV", "AUXVOLENV", "MASTERVOLENV2"):
        return "-inf dB" if v <= 1e-5 else f"{20.0 * math.log10(v):+.1f} dB"
    if env_type in ("MUTEENV", "AUXMUTEENV"):
        return "UNMUTED" if v >= 0.5 else "MUTED"
    if env_type == "PANENV2":
        if abs(v) < 0.01:
            return "C"
        return f"{abs(v) * 100:.0f}%{'L' if v > 0 else 'R'}"
    if env_type == "WIDTHENV2":
        return f"{v * 100:.0f}%W"

    pname_l, fx_l, pidx_l = param_name.lower(), fx_name.lower(), param_idx.lower()
    if pidx_l.endswith(":bypass") or "bypass" in pname_l:
        return "BYPASSED" if v >= 0.5 else "ACTIVE"
    if pidx_l.endswith(":wet") or pname_l.startswith("wet ") or pname_l == "wet":
        return f"{v * 100:.0f}%"
    if "reaeq" in fx_l:
        if "freq-" in pname_l or "_freq_" in pidx_l:
            return _fmt_hz(reaeq_norm_to_hz(v))
        if "bw-" in pname_l or "_q_" in pidx_l:
            return f"{reaeq_norm_to_bw(v):.2f}oct"
        if "gain-" in pname_l or "_gain_" in pidx_l:
            gdb = reaeq_norm_to_db(v)
            return "-inf dB" if gdb <= -100.0 else f"{gdb:+.1f} dB"
    if "reapitch" in fx_l:
        if "shift" in pname_l:
            return f"{reapitch_norm_to_st(v):+.2f}st"
        if "enabled" in pname_l:
            return "ON" if v >= 0.5 else "OFF"
    if "(db)" in pname_l or " db" in pname_l:
        return f"{v:+.2f} dB"
    if "(hz)" in pname_l:
        return f"{v:.1f}Hz"
    if "(st)" in pname_l:
        return f"{v:+.2f}st"
    return f"{v:.3g}"


def _env_is_default_static(env_type: str, param_name: str, v: float) -> bool:
    if env_type in ("VOLENV2", "VOLENV", "AUXVOLENV", "MASTERVOLENV2"):
        return abs(v - 1.0) < 0.03
    if env_type in ("MUTEENV", "AUXMUTEENV"):
        return v >= 0.5
    if env_type == "PANENV2":
        return abs(v) < 0.02
    if env_type == "WIDTHENV2":
        return abs(v - 1.0) < 0.02
    pname_l = param_name.lower()
    if "wet" in pname_l:
        return v <= 0.005
    if "bypass" in pname_l:
        return v >= 0.5
    return "adjustment" in pname_l and "db" in pname_l and abs(v) < 0.05


def _mute_unmuted_fraction(pts: list[tuple[float, float, int]], st: float, en: float) -> tuple[float, list[tuple[float, float]]]:
    dur = max(en - st, 1e-6)
    times = [st] + [t for t, _, _ in pts if st < t < en] + [en]
    unmuted_s = 0.0
    windows: list[tuple[float, float]] = []
    cur_start: float | None = None
    for i in range(len(times) - 1):
        a, b = times[i], times[i + 1]
        if b <= a + 1e-9:
            continue
        if _eval_env_at(pts, 0.5 * (a + b)) >= 0.5:
            unmuted_s += b - a
            if cur_start is None:
                cur_start = a
        elif cur_start is not None:
            windows.append((cur_start, a))
            cur_start = None
    if cur_start is not None:
        windows.append((cur_start, en))
    return unmuted_s / dur, windows


def analyze_automation(
    idx: RppIndex,
    song_query: str,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Extract automation transitions, held non-default states, and MUTEENV silence flags for a song."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    active_set, items_by_track, _ = active_track_closure(idx, st, en, respect_mute_env=False)

    fx_by_id = {f["id"]: f for f in idx.get_fx()}
    envs = idx.get_envelopes_for_tracks({0} | active_set, active_only=True)
    meta = idx.get_meta()
    codec_cache: dict[int, dict[str, Any]] = {}

    master_lanes: list[dict[str, Any]] = []
    track_lanes: list[dict[str, Any]] = []
    muted_by_auto: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []

    for e in envs:
        pts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        if not pts:
            continue
        tidx, etype, pidx_str, pname = e["track_idx"], e["env_type"], e["param_idx"], e["param_name"]
        fx_row = fx_by_id.get(e["fx_id"]) if e["fx_id"] is not None else None
        fx_name = fx_row["name"] if fx_row else ""
        if fx_row and (fx_row["bypassed"] or fx_row["offline"]):
            continue
        if fx_row and tidx > 0 and not tmap[tidx].get("fx_enabled", 1):
            continue

        # Allow pluggable codecs to enrich opaque parameter slot names (e.g., Slot N / XY pads).
        if fx_row and codecs is not None:
            fid = fx_row["id"]
            if fid not in codec_cache:
                codec_cache[fid] = codecs.decode(idx.rpp_path, fx_row) or {}
            cd = codec_cache[fid]
            slots = cd.get("automation_slots")
            if isinstance(slots, dict) and pname.lower().startswith("slot "):
                parts = pname.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mapped = slots.get(int(parts[1]))
                    if mapped:
                        pname = f"Slot {parts[1]} [{mapped}] / {fx_name}"
            xy = cd.get("xy")
            m_xy = re.match(r"^([XY][1-4])\s*/", pname) if isinstance(xy, dict) else None
            if m_xy and isinstance(xy.get(m_xy.group(1)), dict):
                ax_info = xy[m_xy.group(1)]
                lbl = ": ".join(x for x in (ax_info.get("pad"), ax_info.get("label")) if x)
                tgts = ", ".join(t["target"] for t in ax_info.get("targets", [])[:3])
                desc = f"{lbl} -> {tgts}" if (lbl and tgts) else (lbl or tgts)
                if desc:
                    pname = f"{m_xy.group(1)} [{desc}] / {fx_name}"

        tname = "MASTER" if tidx == 0 else tmap[tidx]["name"]
        tpath = "MASTER" if tidx == 0 else tmap[tidx]["path"]
        v_start, v_end = _eval_env_at(pts, st), _eval_env_at(pts, en)
        interior = [(t, v, sh) for t, v, sh in pts if st < t < en]
        vals_in_song = [v_start, v_end] + [v for _, v, _ in interior]
        vmin, vmax = min(vals_in_song), max(vals_in_song)

        eps = 0.02 if etype in ("VOLENV2", "VOLENV", "AUXVOLENV", "MASTERVOLENV2", "PANENV2", "WIDTHENV2") else 0.01
        if etype in ("MUTEENV", "AUXMUTEENV"):
            eps = 0.25
        elif "(db)" in pname.lower():
            eps = 0.15
        is_dynamic = (vmax - vmin) > eps

        if etype == "MUTEENV" and tidx > 0:
            frac_on, _ = _mute_unmuted_fraction(pts, st, en)
            if frac_on < 0.01:
                muted_by_auto.append({"track_idx": tidx, "track": tpath, "reason": "MUTEENV=0 (muted entire song)",
                                      "items_in_song": len(items_by_track.get(tidx, []))})
                continue
        if etype in ("VOLENV2", "VOLENV") and tidx > 0 and vmax <= 1e-4:
            muted_by_auto.append({"track_idx": tidx, "track": tpath, "reason": "VOLENV=0 (-inf dB entire song)",
                                  "items_in_song": len(items_by_track.get(tidx, []))})
            continue
        if not is_dynamic and _env_is_default_static(etype, pname, v_start):
            continue

        transitions: list[dict[str, Any]] = []
        last_val = v_start
        for t, v, _sh in interior:
            if abs(v - last_val) > eps:
                rel_s = t - st
                ev = {
                    "rel_s": round(rel_s, 2), "song_mmss": fmt_mmss(rel_s),
                    "from": _fmt_env_val(etype, pname, last_val, fx_name, pidx_str),
                    "to": _fmt_env_val(etype, pname, v, fx_name, pidx_str),
                    "raw_from": round(last_val, 4), "raw_to": round(v, 4),
                }
                transitions.append(ev)
                timeline.append({
                    "rel_s": round(rel_s, 2), "song_mmss": fmt_mmss(rel_s), "track_idx": tidx, "track": tname,
                    "lane": f"{fx_name} :: {pname}" if fx_name else f"{etype}:{pname}",
                    "change": f"{ev['from']} -> {ev['to']}",
                })
                last_val = v

        lane_obj: dict[str, Any] = {
            "track_idx": tidx, "track": tpath, "env_type": etype, "fx_name": fx_name, "param": pname,
            "kind": "DYNAMIC" if is_dynamic else "HELD_OFFSET",
            "start_val": _fmt_env_val(etype, pname, v_start, fx_name, pidx_str),
            "end_val": _fmt_env_val(etype, pname, v_end, fx_name, pidx_str),
            "range_str": f"{_fmt_env_val(etype, pname, vmin, fx_name, pidx_str)} .. {_fmt_env_val(etype, pname, vmax, fx_name, pidx_str)}",
            "transition_count": len(transitions), "transitions": transitions[:16],
        }
        if etype == "MUTEENV":
            frac_on, windows = _mute_unmuted_fraction(pts, st, en)
            lane_obj["unmuted_pct"] = round(frac_on * 100.0, 1)
            lane_obj["unmuted_windows"] = [f"{fmt_mmss(a - st)}-{fmt_mmss(b - st)}" for a, b in windows[:8]]
        (master_lanes if tidx == 0 else track_lanes).append(lane_obj)

    sc_sends_by_dst: dict[int, list[str]] = defaultdict(list)
    for s in idx.get_sends():
        if not s["muted"] and s["dst_chan"] >= 2 and s["src_idx"] in tmap:
            sc_sends_by_dst[s["dst_idx"]].append(
                f"#{s['src_idx']} {tmap[s['src_idx']]['name']} (ch {s['src_chan']+1}/{s['src_chan']+2}->{s['dst_chan']+1}/{s['dst_chan']+2})"
            )

    lfo_shapes = {0: "Sine", 1: "Square", 2: "SawL", 3: "SawR", 4: "Triangle", 5: "Random"}
    param_mods_out: list[dict[str, Any]] = []
    for pm in idx.get_param_mods({0} | active_set):
        fx_row = fx_by_id.get(pm["fx_id"]) if pm["fx_id"] is not None else None
        if fx_row and not fx_row["is_active"]:
            continue
        tidx = pm["track_idx"]
        tpath = "MASTER" if tidx == 0 else tmap[tidx]["path"]
        fx_name = fx_row["name"] if fx_row else ""
        modes: list[str] = []
        if pm["audioctl_enabled"]:
            direction = "DUCK(-)" if pm["audioctl_dir"] < 0 else "BOOST(+)"
            srcs = sc_sends_by_dst.get(tidx, [])
            src_str = f" from {', '.join(srcs)}" if srcs else ""
            modes.append(
                f"AUDIO-SIDECHAIN {direction} on ch {pm['audioctl_chan']+1}/{pm['audioctl_chan']+2}{src_str} "
                f"(att={pm['audioctl_att_ms']:g}ms rel={pm['audioctl_rel_ms']:g}ms floor={pm['audioctl_dblo']:.1f}dB)"
            )
        if pm["lfo_enabled"]:
            modes.append(
                f"LFO({lfo_shapes.get(pm['lfo_shape'], pm['lfo_shape'])}, "
                f"strength={pm['lfo_strength']*100:.0f}%, speed={pm['lfo_speed']:.4f})"
            )
        if modes:
            param_mods_out.append({
                "track_idx": tidx, "track": tpath, "fx_name": fx_name, "param": pm["param_name"],
                "base_val": _fmt_env_val("PARMENV", pm["param_name"], pm["param_base"], fx_name, pm["param_idx"]),
                "modulation": " + ".join(modes),
            })

    timeline.sort(key=lambda x: (x["rel_s"], x["track_idx"]))
    track_lanes.sort(key=lambda x: (0 if x["kind"] == "DYNAMIC" else 1, -x["transition_count"], x["track_idx"]))
    muted_merged: dict[int, dict[str, Any]] = {}
    for m in muted_by_auto:
        ti = m["track_idx"]
        if ti in muted_merged:
            muted_merged[ti]["reason"] += " + " + m["reason"]
        else:
            muted_merged[ti] = m

    mf_audit = analyze_mute_fade_pairs(idx, {0} | active_set, st, en, tmap, items_by_track=items_by_track, rel_origin_s=st)
    return {
        "song": song["name"], "region_num": song["region_num"], "duration_mmss": fmt_mmss(song["duration_s"]),
        "master_vol_db": float(meta["master_vol_db"]) if "master_vol_db" in meta else 0.0,
        "master_lanes": master_lanes, "param_modulations": param_mods_out,
        "muted_by_automation": list(muted_merged.values()), "mute_fade_audit": mf_audit,
        "dynamic_track_lanes": [x for x in track_lanes if x["kind"] == "DYNAMIC"],
        "held_offset_track_lanes": [x for x in track_lanes if x["kind"] == "HELD_OFFSET"],
        "timeline_count": len(timeline), "timeline": timeline[:60],
    }


ROLE_ORDER = [
    "Drums MIDI", "Bass", "Dist Guit L/R", "Dist Guit Extra",
    "Leads / Solo", "Clean / Amb Guit", "Synth Leads", "Synth Pads / FX", "Other",
]


def _classify_track_role(t: dict[str, Any], has_midi: bool) -> str:
    pl, nl = t["path"].lower(), t["name"].lower()
    if any(k in pl for k in ("drum", "kick", "snare", "tom", "perc")):
        return "Drums MIDI" if has_midi else "Other"
    if "bass" in pl or nl in ("di", "bass amp"):
        return "Bass"
    if "synths: leads" in pl or ("synth" in pl and "lead" in pl):
        return "Synth Leads"
    if "synths: pads" in pl or "synth" in pl or any(k in nl for k in ("pad", "boop", "noise", "ambient", "drone", "organ", "piano", "strings")):
        return "Synth Pads / FX"
    if any(k in pl for k in ("lead", "solo", "wah", "melody", "ghost guitar", "ebow", "octave")):
        return "Leads / Solo"
    if "distorted guitars" in pl or "dist" in pl:
        if any(k in nl for k in ("l3", "r3", "center", "3", "4", "harmony", "extra", "layer", "high", "quad")):
            return "Dist Guit Extra"
        return "Dist Guit L/R"
    if "all guitars" in pl or "guitar" in pl or "guit" in nl or "acoustic" in pl or "clean" in pl:
        return "Clean / Amb Guit"
    return "Other"


def analyze_arrangement(idx: RppIndex, song_query: str, step_s: float = 15.0) -> dict[str, Any]:
    """Build a role-based arrangement heatmap, auto-detect transitions, collisions, and marker mapping."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    dur = max(en - st, 1.0)
    tmap = idx.get_track_map()
    _active_set, items_by_track, _ = active_track_closure(idx, st, en)

    item_tracks = sorted(items_by_track.keys())
    mute_pts: dict[int, list[tuple[float, float, int]]] = {}
    vol_pts: dict[int, list[tuple[float, float, int]]] = {}
    for e in idx.get_envelopes_for_tracks(item_tracks, active_only=True):
        if e["env_type"] == "MUTEENV":
            mute_pts[e["track_idx"]] = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        elif e["env_type"] in ("VOLENV2", "VOLENV"):
            vol_pts[e["track_idx"]] = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])

    track_role: dict[int, str] = {}
    role_tracks: dict[str, list[str]] = defaultdict(list)
    for tidx in item_tracks:
        role = _classify_track_role(tmap[tidx], any(i["active_type"] == "MIDI" for i in items_by_track[tidx]))
        track_role[tidx] = role
        role_tracks[role].append(f"#{tidx} {tmap[tidx]['name']}")

    nbuckets = max(1, int(math.ceil(dur / step_s)))
    role_counts: dict[str, list[int]] = {r: [0] * nbuckets for r in ROLE_ORDER}
    bucket_total_tracks = [0] * nbuckets

    def _audible(tidx: int, a: float, b: float) -> bool:
        if not any(it["pos_s"] < b and it["end_s"] > a for it in items_by_track[tidx]):
            return False
        mid = 0.5 * (a + b)
        if tidx in mute_pts and _eval_env_at(mute_pts[tidx], mid) < 0.5:
            return False
        return not (tidx in vol_pts and _eval_env_at(vol_pts[tidx], mid) <= 1e-4)

    for bi in range(nbuckets):
        a, b = st + bi * step_s, min(en, st + (bi + 1) * step_s)
        for tidx in item_tracks:
            if _audible(tidx, a, b):
                role_counts[track_role[tidx]][bi] += 1
                bucket_total_tracks[bi] += 1

    present_roles = [r for r in ROLE_ORDER if any(c > 0 for c in role_counts[r])]
    heatmap_rows = [
        {
            "role": r, "track_count": len(role_tracks[r]), "tracks": role_tracks[r][:6],
            "active_pct": round(100.0 * sum(1 for c in role_counts[r] if c > 0) / nbuckets, 1),
            "bar": "".join("·" if c == 0 else ("▓" if c == 1 else "█") for c in role_counts[r]),
        }
        for r in present_roles
    ]

    transitions: list[dict[str, Any]] = []
    collisions: list[dict[str, Any]] = []
    prev_sig: set[str] | None = None
    for bi in range(nbuckets):
        rel_s = bi * step_s
        cur_sig = {r for r in present_roles if role_counts[r][bi] > 0}
        if prev_sig is not None:
            entered, exited = sorted(cur_sig - prev_sig), sorted(prev_sig - cur_sig)
            if len(entered) + len(exited) >= 2 or "Drums MIDI" in entered or "Drums MIDI" in exited:
                transitions.append({"song_mmss": fmt_mmss(rel_s), "entered": entered, "exited": exited,
                                    "active_tracks": bucket_total_tracks[bi]})
        prev_sig = cur_sig
        mid_roles = [r for r in ("Dist Guit L/R", "Dist Guit Extra", "Leads / Solo", "Synth Leads", "Clean / Amb Guit") if role_counts[r][bi] > 0]
        if (len(mid_roles) >= 3 and "Dist Guit L/R" in mid_roles) or bucket_total_tracks[bi] >= 10:
            collisions.append({"song_mmss": fmt_mmss(rel_s), "end_mmss": fmt_mmss(min(dur, rel_s + step_s)),
                               "active_tracks": bucket_total_tracks[bi], "competing_roles": mid_roles})

    merged_collisions: list[dict[str, Any]] = []
    for col in collisions:
        if merged_collisions and merged_collisions[-1]["end_mmss"] == col["song_mmss"] and merged_collisions[-1]["competing_roles"] == col["competing_roles"]:
            merged_collisions[-1]["end_mmss"] = col["end_mmss"]
            merged_collisions[-1]["peak_tracks"] = max(merged_collisions[-1]["peak_tracks"], col["active_tracks"])
        else:
            merged_collisions.append({"window": f"{col['song_mmss']}-{col['end_mmss']}", "end_mmss": col["end_mmss"],
                                      "peak_tracks": col["active_tracks"], "competing_roles": col["competing_roles"]})
    for mc in merged_collisions:
        mc["window"] = f"{mc['window'].split('-')[0]}-{mc['end_mmss']}"
        mc.pop("end_mmss", None)

    marker_context = []
    for m in idx.get_markers_in_range(st, en):
        if not m["name"].strip():
            continue
        p = m["pos_s"]
        sounding = [f"#{ti} {tmap[ti]['name']}" for ti in item_tracks if _audible(ti, max(st, p - 0.5), min(en, p + 0.5))]
        marker_context.append({"song_mmss": fmt_mmss(p - st), "text": m["name"], "sounding_count": len(sounding), "sounding_tracks": sounding[:8]})

    fin_dur_s, fill_pct, silence_gaps = compute_song_silence_gaps(st, en, items_by_track, mute_pts, vol_pts, min_gap_s=3.0)
    return {
        "song": song["name"], "duration_mmss": fmt_mmss(dur), "finished_duration_mmss": fmt_mmss(fin_dur_s),
        "fill_pct": fill_pct, "silence_gaps": [g["window"] for g in silence_gaps],
        "step_s": step_s, "buckets": nbuckets, "peak_simultaneous_tracks": max(bucket_total_tracks) if bucket_total_tracks else 0,
        "heatmap": heatmap_rows, "transitions": transitions[:20],
        "masking_collisions": merged_collisions[:15], "marker_context": marker_context,
    }


def analyze_stretch(idx: RppIndex, song_query: str | None = None, min_ratio: float = 1.5) -> dict[str, Any]:
    """Audit PLAYRATE time-stretching/pitch-shifting and SM stretch-marker severity."""
    tmap = idx.get_track_map()
    songs = idx.get_regions(songs_only=True)
    if song_query:
        song = idx.find_song(song_query)
        st, en, scope = song["start_s"], song["end_s"], f"Song: {song['name']}"
    else:
        song, st, en, scope = None, 0.0, 1e9, "Full Album"

    items = [it for it in idx.get_items_in_range(st, en, unmuted_only=True) if not tmap[it["track_idx"]]["effective_muted"]]

    def _song_label(p: float) -> tuple[str, float]:
        if song is not None:
            return song["name"], p - st
        for s in songs:
            if s["start_s"] <= p <= s["end_s"]:
                return s["name"], p - s["start_s"]
        return "(outside)", p

    rate_stretched: list[dict[str, Any]] = []
    pitch_shifted: list[dict[str, Any]] = []
    sm_buckets: Counter[str] = Counter()
    sm_hazards: list[dict[str, Any]] = []
    for it in items:
        tidx, rate, pitch = it["track_idx"], float(it.get("playrate", 1.0)), float(it.get("pitch_st", 0.0))
        sm_cnt, sm_sev = int(it.get("sm_count", 0)), float(it.get("sm_max_ratio", 1.0))
        fname = Path(it["active_file"]).name if it["active_file"] else it["active_name"]
        sname, rel_s = _song_label(it["pos_s"])
        if abs(rate - 1.0) > 1e-4:
            rate_stretched.append({"song": sname, "song_mmss": fmt_mmss(rel_s), "track_idx": tidx, "track": tmap[tidx]["path"],
                                   "rate": round(rate, 4), "preserve_pitch": bool(it.get("preserve_pitch", 1)),
                                   "pitch_st": round(pitch, 2), "len_s": round(it["len_s"], 2), "file": fname})
        if abs(pitch) > 1e-3:
            pitch_shifted.append({"song": sname, "song_mmss": fmt_mmss(rel_s), "track_idx": tidx, "track": tmap[tidx]["path"],
                                  "pitch_st": round(pitch, 2), "rate": round(rate, 4), "file": fname})
        if sm_cnt > 0:
            if sm_sev < 1.05:
                sm_buckets["<1.05x (transparent)"] += 1
            elif sm_sev < 1.15:
                sm_buckets["1.05-1.15x (normal)"] += 1
            elif sm_sev < 1.30:
                sm_buckets["1.15-1.30x (moderate)"] += 1
            elif sm_sev < 1.50:
                sm_buckets["1.30-1.50x (noticeable)"] += 1
            elif sm_sev < 2.00:
                sm_buckets["1.50-2.00x (artifact risk)"] += 1
            else:
                sm_buckets[">=2.00x (EXTREME)"] += 1
            if sm_sev >= min_ratio:
                sm_hazards.append({"song": sname, "song_mmss": fmt_mmss(rel_s), "track_idx": tidx, "track": tmap[tidx]["path"],
                                   "max_ratio": sm_sev, "sm_count": sm_cnt, "len_s": round(it["len_s"], 2), "file": fname})

    sm_hazards.sort(key=lambda x: (-x["max_ratio"], x["song"], x["song_mmss"]))
    return {
        "scope": scope, "audible_items_scanned": len(items),
        "rate_stretched_count": len(rate_stretched), "pitch_shifted_count": len(pitch_shifted),
        "sm_items_count": sum(sm_buckets.values()), "sm_severity_histogram": dict(sm_buckets),
        "pitch_shifted_items": pitch_shifted[:20], "rate_stretched_sample": rate_stretched[:20],
        "sm_hazard_count": len(sm_hazards), "sm_hazards": sm_hazards[:30],
    }
