"""Album/song REAPER analysis, mix-hygiene audit, mute-fade pairs, stem plan, and project diff."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, default_plugin_registry
from .decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk, decode_reagate_chunk
from .decoders_jsfx import decode_jsfx_named
from .indexer import RppIndex, read_envelope_points
from .routing import (
    active_track_closure,
    compute_song_silence_gaps,
    describe_fx,
    detect_orphaned_sidechains,
    eval_env_simple,
    fmt_mmss,
)

PHASE_HAZARD_PATTERNS = (
    ("centercanceler", "Subtracts Mid signal -> severe anti-phase / mono cancellation"),
    ("stereoenhancer", "Synthetic phase/width enhancer -> check mono translation"),
    ("stereowidth", "Stereo width processor -> verify >150 Hz mono safety"),
)
DYNAMICS_PATTERNS = ("reacomp", "reaxcomp", "limiter", "compressor", "comp", "maximizer", "dynamics")


def _is_dynamics_fx(fx: dict[str, Any], registry: PluginRegistry) -> bool:
    low = (fx.get("name", "") + " " + fx.get("js_path", "")).lower()
    if any(p in low for p in DYNAMICS_PATTERNS):
        return True
    if fx.get("plugin_type") == "JS":
        op = {"op": "insert_jsfx", "js_path": fx.get("js_path") or fx.get("name", ""), "sliders": fx.get("js_sliders") or []}
        return registry.classify_nonlinear(op)[0]
    return False


def _estimate_ramp_ms(vpts: list[tuple[float, float, int]], t_tog: float, turning_off: bool) -> float | None:
    if not vpts:
        return None
    if turning_off:
        prev_a = [p[0] for p in vpts if t_tog - 5.0 <= p[0] < t_tog - 1e-4 and p[1] > 0.01]
        return round((t_tog - max(prev_a)) * 1000.0, 1) if prev_a else None
    next_a = [p[0] for p in vpts if t_tog + 1e-4 < p[0] <= t_tog + 5.0 and p[1] > 0.01]
    return round((min(next_a) - t_tog) * 1000.0, 1) if next_a else None


def analyze_mute_fade_pairs(
    idx: RppIndex, track_idxs: set[int] | list[int], st: float, en: float,
    tmap: dict[int, dict[str, Any]], items_by_track: dict[int, list[dict[str, Any]]] | None = None,
    rel_origin_s: float = 0.0,
) -> dict[str, Any]:
    """Pair MUTEENV and FX :bypass toggles with VOLENV2/:wet ramps to flag hard clicks vs clean fades."""
    vol_pts_by_t: dict[int, list[tuple[float, float, int]]] = {}
    wet_pts_by_fx: dict[int, list[tuple[float, float, int]]] = {}
    mute_envs, byp_envs = [], []
    for e in idx.get_envelopes_for_tracks(sorted(track_idxs), active_only=True):
        et, pidx = e["env_type"], (e["param_idx"] or "").lower()
        if et in ("VOLENV2", "VOLENV", "MASTERVOLENV2"):
            vol_pts_by_t[e["track_idx"]] = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        elif et == "MUTEENV":
            mute_envs.append(e)
        elif et == "PARMENV" and pidx.endswith(":wet") and e["fx_id"] is not None:
            wet_pts_by_fx[e["fx_id"]] = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        elif et == "PARMENV" and pidx.endswith(":bypass"):
            byp_envs.append(e)

    clean_pairs: list[dict[str, Any]] = []
    hard_toggles: list[dict[str, Any]] = []
    for e in mute_envs:
        tidx = e["track_idx"]
        tpath = "MASTER" if tidx == 0 else tmap.get(tidx, {}).get("path", f"#{tidx}")
        mpts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        vpts = vol_pts_by_t.get(tidx, [])
        for k in range(1, len(mpts)):
            _, v_prev, _ = mpts[k - 1]
            t_cur, v_cur, _ = mpts[k]
            if abs(v_cur - v_prev) < 0.5 or not (st - 0.02 <= t_cur <= en + 0.02):
                continue
            turning_off = v_prev >= 0.5 and v_cur < 0.5
            vol_lin = eval_env_simple(vpts, t_cur, side=("left" if turning_off else "right")) if vpts else 1.0
            rec = {
                "track_idx": tidx, "track": tpath, "kind": "MUTEENV",
                "direction": "UNMUTED->MUTED" if turning_off else "MUTED->UNMUTED",
                "abs_s": round(t_cur, 3), "song_mmss": fmt_mmss(max(0.0, t_cur - rel_origin_s)),
                "vol_db_at_toggle": -150.0 if vol_lin <= 1e-6 else round(20.0 * math.log10(vol_lin), 1),
                "has_volenv": bool(vpts),
                "item_overlapping": any(it["pos_s"] <= t_cur + 0.2 and it["end_s"] >= t_cur - 0.2 for it in items_by_track[tidx]) if items_by_track is not None and tidx in items_by_track else True,
            }
            if vpts and vol_lin <= 0.005:
                rec.update({"fade_ms": _estimate_ramp_ms(vpts, t_cur, turning_off), "status": "CLEAN_FADE_MUTE"})
                clean_pairs.append(rec)
            else:
                rec["status"] = "HARD_UNFADED_MUTE"
                hard_toggles.append(rec)

    for e in byp_envs:
        tidx = e["track_idx"]
        tpath = "MASTER" if tidx == 0 else tmap.get(tidx, {}).get("path", f"#{tidx}")
        bpts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        wpts = wet_pts_by_fx.get(e["fx_id"], []) if e["fx_id"] is not None else []
        vpts = vol_pts_by_t.get(tidx, [])
        for k in range(1, len(bpts)):
            _, v_prev, _ = bpts[k - 1]
            t_cur, v_cur, _ = bpts[k]
            if abs(v_cur - v_prev) < 0.5 or not (st - 0.02 <= t_cur <= en + 0.02):
                continue
            turning_off = v_prev < 0.5 and v_cur >= 0.5
            side = "left" if turning_off else "right"
            if (wpts and eval_env_simple(wpts, t_cur, side=side) <= 0.01) or (vpts and eval_env_simple(vpts, t_cur, side=side) <= 0.005):
                clean_pairs.append({
                    "track_idx": tidx, "track": tpath, "kind": f"FX_BYPASS ({e['param_name']})",
                    "direction": "ACTIVE->BYPASSED" if turning_off else "BYPASSED->ACTIVE",
                    "abs_s": round(t_cur, 3), "song_mmss": fmt_mmss(max(0.0, t_cur - rel_origin_s)), "status": "CLEAN_FADE_BYPASS",
                })
    return {"clean_fade_mutes": clean_pairs, "hard_mute_toggles": hard_toggles}


def analyze_album(idx: RppIndex) -> dict[str, Any]:
    """Album-level summary of every song region in a multi-song .rpp project."""
    meta = idx.get_meta()
    base_bpm = float(meta.get("tempo", "120 4 4").split()[0])
    regions = idx.get_regions(songs_only=False)
    songs, sub_regions = [r for r in regions if r["is_song"]], [r for r in regions if not r["is_song"]]
    all_tracks = idx.get_tracks()
    tmap = {t["idx"]: t for t in all_tracks}
    master_fx = [describe_fx(idx, fx, decode_details=True) for fx in idx.get_fx(track_idx=0)]

    mute_pts, vol_pts = {}, {}
    envs_by_t: dict[int, list[list[tuple[float, float, int]]]] = defaultdict(list)
    for e in idx.get_all_envelopes(active_only=True):
        pts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        if pts:
            envs_by_t[e["track_idx"]].append(pts)
            if e["env_type"] == "MUTEENV":
                mute_pts[e["track_idx"]] = pts
            elif e["env_type"] in ("VOLENV2", "VOLENV"):
                vol_pts[e["track_idx"]] = pts

    song_rows = []
    for r in songs:
        st, en, dur = r["start_s"], r["end_s"], r["duration_s"]
        active_set, items_by_track, _ = active_track_closure(idx, st, en)
        tpts = idx.get_tempo_points(st, en)
        bpms = sorted({round(tp["bpm"], 2) for tp in tpts}) if tpts else [base_bpm]
        fin_dur_s, fill_pct, gaps = compute_song_silence_gaps(st, en, items_by_track, mute_pts, vol_pts, min_gap_s=3.0)
        max_gap_s = max((g["dur_s"] for g in gaps), default=0.0)
        l_g = [ti for ti in items_by_track if tmap[ti]["pan"] <= -0.5 and "guitar" in tmap[ti]["path"].lower()]
        r_g = [ti for ti in items_by_track if tmap[ti]["pan"] >= 0.5 and "guitar" in tmap[ti]["path"].lower()]
        d_t = [ti for ti in items_by_track if "drum" in tmap[ti]["path"].lower() and any(i["active_type"] == "MIDI" for i in items_by_track[ti])]
        nb = max(1, int(math.ceil(dur / 2.0)))
        lr_cov = drum_cov = 0
        for bi in range(nb):
            a, b = st + bi * 2.0, min(en, st + (bi + 1) * 2.0)
            if any(i["pos_s"] < b and i["end_s"] > a for ti in l_g for i in items_by_track[ti]) and any(i["pos_s"] < b and i["end_s"] > a for ti in r_g for i in items_by_track[ti]):
                lr_cov += 1
            if any(i["pos_s"] < b and i["end_s"] > a for ti in d_t for i in items_by_track[ti]):
                drum_cov += 1
        lr_guit_pct, drum_pct = round(100.0 * lr_cov / nb, 1), round(100.0 * drum_cov / nb, 1)
        dyn_envs = sum(
            1 for ti in ({0} | active_set) for pts in envs_by_t.get(ti, [])
            if (vs := [eval_env_simple(pts, st), eval_env_simple(pts, en)] + [v for t_p, v, _ in pts if st < t_p < en]) and (max(vs) - min(vs) > 0.02)
        )
        leaf_tracks = len(items_by_track)
        stage = (
            "FINISHED" if (fill_pct >= 99.0 and max_gap_s < 3.0 and lr_guit_pct >= 85.0 and leaf_tracks >= 40 and dyn_envs >= 50 and dur >= 180.0 and "?" not in r["name"])
            else ("SKETCH" if ("?" in r["name"] or drum_pct < 30.0 or fin_dur_s < 90.0 or leaf_tracks < 15) else "WIP")
        )
        song_rows.append({
            "region_num": r["region_num"], "name": r["name"], "start_s": round(st, 2), "end_s": round(en, 2), "start_mmss": fmt_mmss(st),
            "duration_s": round(dur, 2), "duration_mmss": fmt_mmss(dur), "finished_duration_s": fin_dur_s, "finished_duration_mmss": fmt_mmss(fin_dur_s),
            "fill_pct": fill_pct, "max_gap_s": max_gap_s, "silence_gaps": [g["window"] for g in gaps[:5]],
            "drum_pct": drum_pct, "lr_guit_pct": lr_guit_pct, "stage": stage,
            "bpm_range": f"{bpms[0]:g}" if len(bpms) == 1 else f"{bpms[0]:g}-{bpms[-1]:g}",
            "tempo_changes": len(tpts), "active_tracks": len(active_set), "leaf_tracks": leaf_tracks,
            "audio_tracks": sum(1 for its in items_by_track.values() if any(i["active_type"] != "MIDI" for i in its)),
            "midi_tracks": sum(1 for its in items_by_track.values() if any(i["active_type"] == "MIDI" for i in its)),
            "dyn_envelopes": dyn_envs, "markers": sum(1 for m in idx.get_markers_in_range(st, en) if m["name"].strip()),
        })

    return {
        "rpp_path": str(idx.rpp_path), "rpp_size_mb": round(idx.rpp_path.stat().st_size / 1048576.0, 2),
        "index_cache_hit": idx.cache_hit, "index_build_s": idx.build_seconds,
        "base_tempo": meta.get("tempo", ""), "samplerate": meta.get("samplerate", ""),
        "master_vol_db": float(meta["master_vol_db"]) if "master_vol_db" in meta else 0.0,
        "total_tracks": len(all_tracks), "unmuted_tracks": sum(1 for t in all_tracks if not t["effective_muted"]),
        "total_songs": len(song_rows), "total_sub_regions": len(sub_regions),
        "total_album_min": round(sum(s["duration_s"] for s in song_rows) / 60.0, 2),
        "total_finished_min": round(sum(s["finished_duration_s"] for s in song_rows) / 60.0, 2),
        "master_fx_active": [f for f in master_fx if f["is_active"]],
        "master_fx_inactive": [f for f in master_fx if not f["is_active"]], "songs": song_rows,
    }


def analyze_song(idx: RppIndex, song_query: str) -> dict[str, Any]:
    """Region-scoped deep slice showing ONLY tracks, buses, FX, envelopes, and notes active in a song."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    active_set, items_by_track, active_sends_by_dst = active_track_closure(idx, st, en)
    fx_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fx in idx.get_fx():
        fx_by_track[fx["track_idx"]].append(fx)
    envs_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in idx.get_envelopes_in_range(st, en):
        envs_by_track[e["track_idx"]].append(e)

    bus_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tidx in sorted(active_set):
        t, its = tmap[tidx], items_by_track.get(tidx, [])
        tfx = [describe_fx(idx, f, decode_details=(t["depth"] <= 1)) for f in fx_by_track.get(tidx, [])]
        bus_groups[t["path"].split(" / ")[0]].append({
            "idx": tidx, "name": t["name"], "depth": t["depth"], "path": t["path"],
            "vol_db": t["vol_db"], "pan": round(t["pan"], 2), "width": round(t["width"], 2), "mainsend": bool(t["mainsend"]),
            "items_audio": sum(1 for i in its if i["active_type"] != "MIDI"),
            "items_midi": sum(1 for i in its if i["active_type"] == "MIDI"),
            "active_fx": [f for f in tfx if f["is_active"]], "inactive_fx_count": sum(1 for f in tfx if not f["is_active"]),
            "sends_in": [f"{tmap[s['src_idx']]['name'] or ('#' + str(s['src_idx']))} ({s['vol_db']:+.1f}dB)" for s in active_sends_by_dst.get(tidx, []) if s["src_idx"] in tmap],
            "envelopes": [f"{e['env_type']}:{e['param_name']}({e['point_count']}pts)" for e in envs_by_track.get(tidx, [])],
        })

    master_fx = [describe_fx(idx, f, decode_details=True) for f in fx_by_track.get(0, [])]
    notes = [{"song_mmss": fmt_mmss(m["pos_s"] - st), "abs_mmss": fmt_mmss(m["pos_s"]), "pos_s": round(m["pos_s"], 2), "text": m["name"]}
             for m in idx.get_markers_in_range(st, en) if m["name"].strip()]
    return {
        "song": {"region_num": song["region_num"], "name": song["name"], "start_s": round(st, 2), "end_s": round(en, 2),
                 "duration_s": round(song["duration_s"], 2), "duration_mmss": fmt_mmss(song["duration_s"])},
        "active_track_count": len(active_set), "total_project_tracks": len(tmap),
        "master_fx_active": [f for f in master_fx if f["is_active"]], "master_fx_inactive": [f for f in master_fx if not f["is_active"]],
        "master_envelopes": [f"{e['env_type']}:{e['param_name']} ({e['point_count']}pts, {e['v_min']:.2f}..{e['v_max']:.2f})" for e in envs_by_track.get(0, [])],
        "bus_groups": dict(bus_groups), "producer_notes": notes,
    }


def audit_song(idx: RppIndex, song_query: str | None = None, *, plugins: PluginRegistry | None = None) -> dict[str, Any]:
    """Automated mix-hygiene and engineering audit for a song (or full album)."""
    reg = plugins if plugins is not None else default_plugin_registry()
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        st, en, scope = song["start_s"], song["end_s"], f"Song: {song['name']} ({fmt_mmss(song['start_s'])}-{fmt_mmss(song['end_s'])})"
        active_set, items_by_track, active_sends_by_dst = active_track_closure(idx, st, en)
        markers = idx.get_markers_in_range(st, en)
    else:
        st, en, scope = 0.0, 1e9, "Full Album (All Unmuted Tracks)"
        active_set = {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        items_by_track = defaultdict(list)
        for it in idx.get_items_in_range(0.0, 1e9, unmuted_only=True):
            if it["track_idx"] in active_set:
                items_by_track[it["track_idx"]].append(it)
        active_sends_by_dst = defaultdict(list)
        for s in idx.get_sends():
            if not s["muted"] and s["src_idx"] in active_set and s["dst_idx"] in active_set:
                active_sends_by_dst[s["dst_idx"]].append(s)
        markers = idx.get_markers_in_range(0.0, 1e9)

    fx_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in idx.get_fx():
        fx_by_track[f["track_idx"]].append(f)
    mf = analyze_mute_fade_pairs(idx, active_set, st, en, tmap, items_by_track=items_by_track, rel_origin_s=st if song_query else 0.0)
    mfx = [describe_fx(idx, f, decode_details=True) for f in fx_by_track.get(0, [])]
    findings: dict[str, Any] = {
        "phase_hazards": [], "hard_clippers": [], "stretch_hazards": [],
        "orphaned_sidechains": detect_orphaned_sidechains(idx, tmap, active_sends_by_dst, fx_by_track),
        "hard_mute_toggles": mf["hard_mute_toggles"], "clean_fade_mutes_count": len(mf["clean_fade_mutes"]),
        "same_track_overlaps": [], "take_vol_outliers": [],
        "zero_fade_summary": {"audio_items_total": 0, "zero_fadein": 0, "zero_fadeout": 0, "top_tracks": []},
        "stacked_dynamics": [], "stacked_eq": [], "gain_staging": [], "missing_media": [], "fx_clutter": [],
        "master_bus": [{
            "active_count": sum(1 for f in mfx if f["is_active"]), "inactive_count": sum(1 for f in mfx if not f["is_active"]),
            "active_chain": [f"{f['slot']}. {f['name']}" + (f" [{f['status']}, wet={f['wet']}]" if f["status"] != "ACTIVE" else "") for f in mfx if f["is_active"]],
            "inactive_chain": [f"{f['slot']}. {f['name']} [{f['status']}]" for f in mfx if not f["is_active"]],
        }],
    }
    rpp_dir, checked_files, total_inactive_fx, zf_by_t = idx.rpp_path.parent, set(), 0, []
    origin = st if song_query else 0.0
    for tidx in sorted(active_set):
        t, tfx = tmap[tidx], fx_by_track.get(tidx, [])
        active_fx, inactive_fx = [f for f in tfx if f["is_active"]], [f for f in tfx if not f["is_active"]]
        total_inactive_fx += len(inactive_fx)
        for f in active_fx:
            low = (f["name"] + " " + f["js_path"]).lower()
            js_dec = decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"]) if f["plugin_type"] == "JS" else {}
            js_p = js_dec.get("params", {})
            for pat, reason in PHASE_HAZARD_PATTERNS:
                if pat in low:
                    extra = f" [Center Boost={js_p['Center Boost (dB)']} dB -> VANISHES IN MONO!]" if ("stereowidth" in low and isinstance(js_p.get("Center Boost (dB)"), (int, float)) and js_p["Center Boost (dB)"] <= -6) else (
                        f" [Width High={js_p['Width High (%)']}% >{js_p.get('Crossover (Hz)', 500)}Hz]" if ("stereoenhancer" in low and isinstance(js_p.get("Width High (%)"), (int, float)) and js_p["Width High (%)"] > 120) else ""
                    )
                    findings["phase_hazards"].append({"track_idx": tidx, "track": t["path"], "plugin": f["name"], "wet": f["wet"], "reason": reason + extra})
            if "hard_clip_ceiling_db" in js_dec and js_dec["hard_clip_ceiling_db"] <= 0.5:
                findings["hard_clippers"].append({"track_idx": tidx, "track": t["path"], "plugin": f["name"], "adj_db": js_p.get("Adjustment (dB)", 0), "ceiling_db": js_dec["hard_clip_ceiling_db"]})

        t_items = items_by_track.get(tidx, [])
        audio_items = sorted([it for it in t_items if it["active_type"] != "MIDI"], key=lambda x: x["pos_s"])
        zf_in = zf_out = 0
        for ai, it in enumerate(audio_items):
            findings["zero_fade_summary"]["audio_items_total"] += 1
            if (it.get("fadein_s") or 0.0) <= 1e-6:
                zf_in += 1; findings["zero_fade_summary"]["zero_fadein"] += 1
            if (it.get("fadeout_s") or 0.0) <= 1e-6:
                zf_out += 1; findings["zero_fade_summary"]["zero_fadeout"] += 1
            if ai > 0 and (ov := audio_items[ai - 1]["end_s"] - it["pos_s"]) > 0.25:
                prev = audio_items[ai - 1]
                findings["same_track_overlaps"].append({
                    "track_idx": tidx, "track": t["path"], "song_mmss": fmt_mmss(it["pos_s"] - origin), "overlap_s": round(ov, 2),
                    "fixed_lanes": bool(t.get("fixed_lanes")), "file_a": Path(prev["active_file"]).name if prev["active_file"] else prev["active_name"],
                    "file_b": Path(it["active_file"]).name if it["active_file"] else it["active_name"],
                })
        if zf_in or zf_out:
            zf_by_t.append((zf_in + zf_out, zf_in, zf_out, tidx, t["path"]))
        for it in t_items:
            fn = it["active_file"]
            if it.get("sm_max_ratio", 1.0) >= 2.0:
                findings["stretch_hazards"].append({"track_idx": tidx, "track": t["path"], "song_mmss": fmt_mmss(it["pos_s"] - origin), "ratio": it["sm_max_ratio"], "sm_count": it["sm_count"], "file": Path(fn).name if fn else it["active_name"]})
            tv, tp = it.get("take_vol_db") or 0.0, it.get("take_pan") or 0.0
            if abs(tv) >= 6.0 or abs(tp) >= 0.05:
                findings["take_vol_outliers"].append({"track_idx": tidx, "track": t["path"], "song_mmss": fmt_mmss(it["pos_s"] - origin), "take_vol_db": round(tv, 2), "take_pan": round(tp, 2), "file": Path(fn).name if fn else it["active_name"]})
            if fn and fn not in checked_files:
                checked_files.add(fn)
                if not (Path(fn) if os.path.isabs(fn) else (rpp_dir / fn)).exists():
                    findings["missing_media"].append({"track_idx": tidx, "track": t["name"], "file": fn})
        dyn = [f["name"] for f in active_fx if _is_dynamics_fx(f, reg)]
        if len(dyn) >= 3:
            findings["stacked_dynamics"].append({"track_idx": tidx, "track": t["path"], "count": len(dyn), "plugins": dyn})
        eqs = [f["name"] for f in active_fx if "reaeq" in f["name"].lower() or "equalizer" in f["name"].lower()]
        if len(eqs) >= 3:
            findings["stacked_eq"].append({"track_idx": tidx, "track": t["path"], "count": len(eqs), "plugins": eqs})
        if t["vol_db"] > 6.0 or (-140.0 < t["vol_db"] < -24.0):
            findings["gain_staging"].append({"track_idx": tidx, "track": t["path"], "vol_db": t["vol_db"], "pan": round(t["pan"], 2)})
        if len(inactive_fx) >= 4:
            findings["fx_clutter"].append({"track_idx": tidx, "track": t["path"], "inactive_count": len(inactive_fx), "active_count": len(active_fx)})

    findings["same_track_overlaps"].sort(key=lambda x: -x["overlap_s"])
    findings["take_vol_outliers"].sort(key=lambda x: -abs(x["take_vol_db"]))
    zf_by_t.sort(key=lambda x: -x[0])
    findings["zero_fade_summary"]["top_tracks"] = [{"track_idx": ti, "track": p, "zero_fadein": zfi, "zero_fadeout": zfo} for _tot, zfi, zfo, ti, p in zf_by_t[:8]]
    return {
        "scope": scope, "active_tracks_audited": len(active_set), "total_inactive_fx_on_active_tracks": total_inactive_fx,
        "findings": findings, "producer_notes": [{"song_mmss": fmt_mmss(m["pos_s"] - origin), "text": m["name"]} for m in markers if m["name"].strip()],
    }


def generate_stem_plan(idx: RppIndex, song_query: str) -> dict[str, Any]:
    """Generate a minimal clean pre-master bus stem export plan for a song."""
    song = idx.find_song(song_query)
    tmap = idx.get_track_map()
    active_set, _, _ = active_track_closure(idx, song["start_s"], song["end_s"])
    fx_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        fx_by_track[f["track_idx"]].append(f)
    rules = [
        ("Kick", lambda t: t["name"].lower() == "kick" and "drum" in t["path"].lower()),
        ("Snare", lambda t: t["name"].lower() == "snare" and "drum" in t["path"].lower()),
        ("Overheads", lambda t: "overhead" in t["name"].lower() and "drum" in t["path"].lower()),
        ("Drum Room", lambda t: t["name"].lower() == "room" and "drum" in t["path"].lower()),
        ("Drum Toms / FX / Reverbs", lambda t: t["depth"] == 1 and ("reverb" in t["name"].lower() or "tom" in t["name"].lower()) and "guitar" not in t["path"].lower()),
        ("Bass (DI + Amp)", lambda t: t["name"].lower() in ("all bass", "di", "bass amp", "distorted") and "bass" in t["path"].lower()),
        ("Distorted Guitars", lambda t: t["name"].lower() == "distorted guitars"),
        ("Clean / Ambient Guitars", lambda t: "all guitars /" in t["path"].lower() and t["depth"] == 1 and t["name"].lower() != "distorted guitars"),
        ("Synths: Leads", lambda t: t["name"].lower() == "synths: leads"),
        ("Synths: Pads", lambda t: t["name"].lower() == "synths: pads"),
    ]
    stems = [
        {"stem_group": lbl, "tracks": [{"idx": m["idx"], "name": m["name"], "vol_db": m["vol_db"], "active_fx": [f["name"] for f in fx_by_track.get(m["idx"], [])]} for m in matches]}
        for lbl, pred in rules if (matches := [tmap[i] for i in sorted(active_set) if pred(tmap[i])])
    ]
    master_active = [f["name"] for f in fx_by_track.get(0, [])]
    phase_active = [f"{tmap[ti]['name']} ({f['name']})" for ti in sorted(active_set) for f in fx_by_track.get(ti, []) if any(p in (f["name"] + " " + f["js_path"]).lower() for p, _ in PHASE_HAZARD_PATTERNS)]
    checklist = [f"Bypass all {len(master_active)} active Master FX before rendering stems ({', '.join(master_active[:6])})" if master_active else "Master FX already clear"]
    if phase_active:
        checklist.append(f"Check/bypass active phase-width FX: {', '.join(phase_active[:4])}")
    checklist.append(f"Render Settings: Region Render Matrix -> Selected Region (R{song['region_num']}), 44.1 kHz / 24-bit WAV, Tail 3000ms, No Normalize")
    return {"song": song["name"], "region_num": song["region_num"], "range": f"{fmt_mmss(song['start_s'])} -> {fmt_mmss(song['end_s'])} ({fmt_mmss(song['duration_s'])})", "pre_export_checklist": checklist, "recommended_stems": stems}


stem_plan = generate_stem_plan


def _read_raw_span(rpp_path: Path, byte_start: int, byte_end: int) -> bytes:
    if byte_end <= byte_start:
        return b""
    with open(rpp_path, "rb") as f:
        f.seek(byte_start)
        return f.read(byte_end - byte_start)


def _diff_fx_params(old_rpp: Path, old_fx: dict[str, Any], new_rpp: Path, new_fx: dict[str, Any], codecs: ChunkCodecRegistry | None = None) -> list[str]:
    low = new_fx["name"].lower()
    if new_fx["plugin_type"] == "JS":
        d_old = decode_jsfx_named(old_fx["js_path"] or old_fx["name"], old_fx["js_sliders"]).get("params", {})
        d_new = decode_jsfx_named(new_fx["js_path"] or new_fx["name"], new_fx["js_sliders"]).get("params", {})
        return [f"{k}: {d_old.get(k)}->{d_new.get(k)}" for k in sorted(set(d_old) | set(d_new)) if d_old.get(k) != d_new.get(k)]
    if "reaeq" in low:
        m_old = {b["band"]: b for b in decode_reaeq_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"])}
        m_new = {b["band"]: b for b in decode_reaeq_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"])}
        diffs: list[str] = []
        for bn in sorted(set(m_old) | set(m_new)):
            bo, bn_ = m_old.get(bn), m_new.get(bn)
            if bo is None and bn_ is not None:
                diffs.append(f"+B{bn} {bn_['type']} {bn_['freq_hz']}Hz {bn_['gain_db']:+.1f}dB")
            elif bn_ is None and bo is not None:
                diffs.append(f"-B{bn} {bo['type']} {bo['freq_hz']}Hz")
            elif bo and bn_:
                ch = [
                    x for x in (
                        f"en:{bo['enabled']}->{bn_['enabled']}" if bo["enabled"] != bn_["enabled"] else "",
                        f"{bo['type']}->{bn_['type']}" if bo["type"] != bn_["type"] else "",
                        f"{bo['freq_hz']}->{bn_['freq_hz']}Hz" if abs(bo["freq_hz"] - bn_["freq_hz"]) >= 0.5 else "",
                        f"{bo['gain_db']:+.1f}->{bn_['gain_db']:+.1f}dB" if abs(bo["gain_db"] - bn_["gain_db"]) >= 0.05 else "",
                        f"bw:{bo['bw_oct']}->{bn_['bw_oct']}" if abs(bo["bw_oct"] - bn_["bw_oct"]) >= 0.02 else "",
                    ) if x
                ]
                if ch:
                    diffs.append(f"B{bn}({', '.join(ch)})")
        return diffs
    if "reacomp" in low:
        co, cn = decode_reacomp_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"]), decode_reacomp_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"])
        return [f"{k}:{co.get(k)}->{cn.get(k)}" for k in ("thresh_db", "ratio", "attack_ms", "release_ms", "detector_input", "wet_db") if co.get(k) != cn.get(k)]
    if "reagate" in low:
        go, gn = decode_reagate_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"]), decode_reagate_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"])
        return [f"{k}:{go.get(k)}->{gn.get(k)}" for k in ("thresh_db", "attack_ms", "release_ms", "detector_input") if go.get(k) != gn.get(k)]
    if codecs is not None:
        do, dn = codecs.decode(old_rpp, old_fx) or {}, codecs.decode(new_rpp, new_fx) or {}
        return [f"{k}:{do.get(k)}->{dn.get(k)}" for k in sorted(set(do) | set(dn)) if k != "decoder" and do.get(k) != dn.get(k)]
    return []


def diff_projects(idx_old: RppIndex, idx_new: RppIndex, *, codecs: ChunkCodecRegistry | None = None) -> dict[str, Any]:
    """Compare two .rpp snapshots (regions, tracks, deep FX diffs, markers)."""
    old_reg, new_reg = {r["name"]: r for r in idx_old.get_regions(songs_only=True)}, {r["name"]: r for r in idx_new.get_regions(songs_only=True)}
    reg_resized = [
        {"name": nm, "old_s": round(old_reg[nm]["duration_s"], 1), "new_s": round(new_reg[nm]["duration_s"], 1), "delta_s": round(new_reg[nm]["duration_s"] - old_reg[nm]["duration_s"], 2)}
        for nm in sorted(set(old_reg) & set(new_reg)) if abs(new_reg[nm]["duration_s"] - old_reg[nm]["duration_s"]) >= 0.5
    ]
    old_tr, new_tr = {t["guid"] or t["path"]: t for t in idx_old.get_tracks()}, {t["guid"] or t["path"]: t for t in idx_new.get_tracks()}
    tr_added, tr_removed = [new_tr[g]["path"] for g in sorted(set(new_tr) - set(old_tr))], [old_tr[g]["path"] for g in sorted(set(old_tr) - set(new_tr))]
    tr_changed = [
        {"track": new_tr[g]["path"], "changes": ch} for g in set(old_tr) & set(new_tr)
        if (ch := [x for x in (
            f"mute:{old_tr[g]['muted']}->{new_tr[g]['muted']}" if old_tr[g]["muted"] != new_tr[g]["muted"] else "",
            f"vol:{old_tr[g]['vol_db']:+.1f}->{new_tr[g]['vol_db']:+.1f}dB" if abs(old_tr[g]["vol_db"] - new_tr[g]["vol_db"]) >= 0.3 else "",
            f"pan:{old_tr[g]['pan']:+.2f}->{new_tr[g]['pan']:+.2f}" if abs(old_tr[g]["pan"] - new_tr[g]["pan"]) >= 0.05 else "",
        ) if x])
    ]
    old_fx_by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
    new_fx_by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in idx_old.get_fx():
        old_fx_by_t[f["track_idx"]].append(f)
    for f in idx_new.get_fx():
        new_fx_by_t[f["track_idx"]].append(f)

    fx_diffs: list[dict[str, Any]] = []
    for label, old_ti, new_ti in [("MASTER", 0, 0)] + [(f"#{new_tr[g]['idx']} {new_tr[g]['path']}", old_tr[g]["idx"], new_tr[g]["idx"]) for g in sorted(set(old_tr) & set(new_tr), key=lambda x: new_tr[x]["idx"])]:
        ofxs, nfxs = old_fx_by_t.get(old_ti, []), new_fx_by_t.get(new_ti, [])
        if not ofxs and not nfxs:
            continue
        o_by_id, n_by_id = {f["fxid"]: f for f in ofxs if f.get("fxid")}, {f["fxid"]: f for f in nfxs if f.get("fxid")}
        matched_old, matched_new, pairs = set(), set(), []
        for fid, nf in n_by_id.items():
            if fid in o_by_id:
                pairs.append((o_by_id[fid], nf)); matched_old.add(o_by_id[fid]["id"]); matched_new.add(nf["id"])
        for nf in nfxs:
            if nf["id"] not in matched_new:
                for of in ofxs:
                    if of["id"] not in matched_old and of["name"] == nf["name"] and of["slot_idx"] == nf["slot_idx"]:
                        pairs.append((of, nf)); matched_old.add(of["id"]); matched_new.add(nf["id"]); break
        t_changes = [f"+FX #{nf['slot_idx']+1} {nf['name']}" + (f" ({nf['custom_name']})" if nf["custom_name"] else "") + f" [{'ACT' if nf['is_active'] else ('BYP' if nf['bypassed'] else 'OFF')}]" for nf in nfxs if nf["id"] not in matched_new]
        t_changes.extend(f"-FX #{of['slot_idx']+1} {of['name']}" for of in ofxs if of["id"] not in matched_old)
        for of, nf in pairs:
            cb = [x for x in (
                f"bypass:{of['bypassed']}->{nf['bypassed']}" if of["bypassed"] != nf["bypassed"] else "",
                f"offline:{of['offline']}->{nf['offline']}" if of["offline"] != nf["offline"] else "",
                f"wet:{of['wet']:.2f}->{nf['wet']:.2f}" if abs(of["wet"] - nf["wet"]) >= 0.02 else "",
                f"preset:{of.get('preset_name')!r}->{nf.get('preset_name')!r}" if (of.get("preset_name") or "") != (nf.get("preset_name") or "") else "",
            ) if x]
            same = (of["byte_end"] - of["byte_start"]) == (nf["byte_end"] - nf["byte_start"]) and (_read_raw_span(idx_old.rpp_path, of["byte_start"], of["byte_end"]) == _read_raw_span(idx_new.rpp_path, nf["byte_start"], nf["byte_end"]))
            if not same and (of["is_active"] or nf["is_active"]):
                pd = _diff_fx_params(idx_old.rpp_path, of, idx_new.rpp_path, nf, codecs=codecs)
                cb.extend(pd[:6] if pd else ["chunk_modified"])
            if cb:
                t_changes.append(f"~FX #{nf['slot_idx']+1} {nf['name']}: {'; '.join(cb)}")
        if t_changes:
            fx_diffs.append({"track": label, "track_idx": new_ti, "changes": t_changes})

    master_fx_diff = next((d["changes"] for d in fx_diffs if d["track_idx"] == 0), [])
    old_mk = {(round(m["pos_s"], 1), m["name"]) for m in idx_old.get_markers_in_range(0, 1e9) if m["name"].strip()}
    new_mk = {(round(m["pos_s"], 1), m["name"]) for m in idx_new.get_markers_in_range(0, 1e9) if m["name"].strip()}
    return {
        "old_rpp": str(idx_old.rpp_path.name), "new_rpp": str(idx_new.rpp_path.name),
        "songs_added": sorted(set(new_reg) - set(old_reg)), "songs_removed": sorted(set(old_reg) - set(new_reg)),
        "songs_resized": reg_resized, "tracks_added_count": len(tr_added), "tracks_added_sample": tr_added[:20],
        "tracks_removed_count": len(tr_removed), "tracks_removed_sample": tr_removed[:20],
        "tracks_mix_changed_count": len(tr_changed), "tracks_mix_changed_sample": tr_changed[:25],
        "master_fx_changed": bool(master_fx_diff), "master_fx_diff": master_fx_diff,
        "fx_tracks_changed_count": len(fx_diffs), "fx_diffs": fx_diffs[:40],
        "markers_added": sorted(f"{fmt_mmss(p)} {n}" for p, n in (new_mk - old_mk))[:25],
        "markers_removed": sorted(f"{fmt_mmss(p)} {n}" for p, n in (old_mk - new_mk))[:25],
    }
