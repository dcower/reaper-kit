"""Pure-stdlib automation transition analyzer and mute-fade pairing helper."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from ..config import ChunkCodecRegistry
from .analyzers import analyze_mute_fade_pairs
from .decoders_cockos import (
    reaeq_norm_to_bw,
    reaeq_norm_to_db,
    reaeq_norm_to_hz,
    reapitch_norm_to_st,
)
from .indexer import RppIndex, read_envelope_points
from .routing import active_track_closure, eval_env_simple, fmt_mmss

_eval_env_simple = eval_env_simple


def _eval_env_at(pts: list[tuple[float, float, int]], t: float, side: str = "right") -> float:
    return eval_env_simple(pts, t, side=side)


def _fmt_hz(hz: float) -> str:
    return f"{hz / 1000.0:.2f}kHz" if hz >= 1000.0 else f"{hz:.0f}Hz"


def _fmt_env_val(
    env_type: str, param_name: str, v: float, fx_name: str = "", param_idx: str = ""
) -> str:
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


def _mute_unmuted_fraction(
    pts: list[tuple[float, float, int]], st: float, en: float
) -> tuple[float, list[tuple[float, float]]]:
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
        tidx, etype, pidx_str, pname = (
            e["track_idx"],
            e["env_type"],
            e["param_idx"],
            e["param_name"],
        )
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
            if m_xy and isinstance(xy, dict) and isinstance(xy.get(m_xy.group(1)), dict):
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

        eps = (
            0.02
            if etype in ("VOLENV2", "VOLENV", "AUXVOLENV", "MASTERVOLENV2", "PANENV2", "WIDTHENV2")
            else 0.01
        )
        if etype in ("MUTEENV", "AUXMUTEENV"):
            eps = 0.25
        elif "(db)" in pname.lower():
            eps = 0.15
        is_dynamic = (vmax - vmin) > eps

        if etype == "MUTEENV" and tidx > 0:
            frac_on, _ = _mute_unmuted_fraction(pts, st, en)
            if frac_on < 0.01:
                muted_by_auto.append(
                    {
                        "track_idx": tidx,
                        "track": tpath,
                        "reason": "MUTEENV=0 (muted entire song)",
                        "items_in_song": len(items_by_track.get(tidx, [])),
                    }
                )
                continue
        if etype in ("VOLENV2", "VOLENV") and tidx > 0 and vmax <= 1e-4:
            muted_by_auto.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "reason": "VOLENV=0 (-inf dB entire song)",
                    "items_in_song": len(items_by_track.get(tidx, [])),
                }
            )
            continue
        if not is_dynamic and _env_is_default_static(etype, pname, v_start):
            continue

        transitions: list[dict[str, Any]] = []
        last_val = v_start
        for t, v, _sh in interior:
            if abs(v - last_val) > eps:
                rel_s = t - st
                ev = {
                    "rel_s": round(rel_s, 2),
                    "song_mmss": fmt_mmss(rel_s),
                    "from": _fmt_env_val(etype, pname, last_val, fx_name, pidx_str),
                    "to": _fmt_env_val(etype, pname, v, fx_name, pidx_str),
                    "raw_from": round(last_val, 4),
                    "raw_to": round(v, 4),
                }
                transitions.append(ev)
                timeline.append(
                    {
                        "rel_s": round(rel_s, 2),
                        "song_mmss": fmt_mmss(rel_s),
                        "track_idx": tidx,
                        "track": tname,
                        "lane": f"{fx_name} :: {pname}" if fx_name else f"{etype}:{pname}",
                        "change": f"{ev['from']} -> {ev['to']}",
                    }
                )
                last_val = v

        lane_obj: dict[str, Any] = {
            "track_idx": tidx,
            "track": tpath,
            "env_type": etype,
            "fx_name": fx_name,
            "param": pname,
            "kind": "DYNAMIC" if is_dynamic else "HELD_OFFSET",
            "start_val": _fmt_env_val(etype, pname, v_start, fx_name, pidx_str),
            "end_val": _fmt_env_val(etype, pname, v_end, fx_name, pidx_str),
            "range_str": f"{_fmt_env_val(etype, pname, vmin, fx_name, pidx_str)} .. {_fmt_env_val(etype, pname, vmax, fx_name, pidx_str)}",
            "transition_count": len(transitions),
            "transitions": transitions[:16],
        }
        if etype == "MUTEENV":
            frac_on, windows = _mute_unmuted_fraction(pts, st, en)
            lane_obj["unmuted_pct"] = round(frac_on * 100.0, 1)
            lane_obj["unmuted_windows"] = [
                f"{fmt_mmss(a - st)}-{fmt_mmss(b - st)}" for a, b in windows[:8]
            ]
        (master_lanes if tidx == 0 else track_lanes).append(lane_obj)

    sc_sends_by_dst: dict[int, list[str]] = defaultdict(list)
    for s in idx.get_sends():
        if not s["muted"] and s["dst_chan"] >= 2 and s["src_idx"] in tmap:
            sc_sends_by_dst[s["dst_idx"]].append(
                f"#{s['src_idx']} {tmap[s['src_idx']]['name']} (ch {s['src_chan'] + 1}/{s['src_chan'] + 2}->{s['dst_chan'] + 1}/{s['dst_chan'] + 2})"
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
                f"AUDIO-SIDECHAIN {direction} on ch {pm['audioctl_chan'] + 1}/{pm['audioctl_chan'] + 2}{src_str} "
                f"(att={pm['audioctl_att_ms']:g}ms rel={pm['audioctl_rel_ms']:g}ms floor={pm['audioctl_dblo']:.1f}dB)"
            )
        if pm["lfo_enabled"]:
            modes.append(
                f"LFO({lfo_shapes.get(pm['lfo_shape'], pm['lfo_shape'])}, "
                f"strength={pm['lfo_strength'] * 100:.0f}%, speed={pm['lfo_speed']:.4f})"
            )
        if modes:
            param_mods_out.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "fx_name": fx_name,
                    "param": pm["param_name"],
                    "base_val": _fmt_env_val(
                        "PARMENV", pm["param_name"], pm["param_base"], fx_name, pm["param_idx"]
                    ),
                    "modulation": " + ".join(modes),
                }
            )

    timeline.sort(key=lambda x: (x["rel_s"], x["track_idx"]))
    track_lanes.sort(
        key=lambda x: (0 if x["kind"] == "DYNAMIC" else 1, -x["transition_count"], x["track_idx"])
    )
    muted_merged: dict[int, dict[str, Any]] = {}
    for m in muted_by_auto:
        ti = m["track_idx"]
        if ti in muted_merged:
            muted_merged[ti]["reason"] += " + " + m["reason"]
        else:
            muted_merged[ti] = m

    mf_audit = analyze_mute_fade_pairs(
        idx, {0} | active_set, st, en, tmap, items_by_track=items_by_track, rel_origin_s=st
    )
    return {
        "song": song["name"],
        "region_num": song["region_num"],
        "duration_mmss": fmt_mmss(song["duration_s"]),
        "master_vol_db": float(meta["master_vol_db"]) if "master_vol_db" in meta else 0.0,
        "master_lanes": master_lanes,
        "param_modulations": param_mods_out,
        "muted_by_automation": list(muted_merged.values()),
        "mute_fade_audit": mf_audit,
        "dynamic_track_lanes": [x for x in track_lanes if x["kind"] == "DYNAMIC"],
        "held_offset_track_lanes": [x for x in track_lanes if x["kind"] == "HELD_OFFSET"],
        "timeline_count": len(timeline),
        "timeline": timeline[:60],
    }


__all__ = ["analyze_automation"]
