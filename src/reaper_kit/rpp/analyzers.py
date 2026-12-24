"""Album/song REAPER analysis, mix-hygiene audit, mute-fade pairs, stem plan, and project diff."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .audit import (
    DYNAMICS_PATTERNS,
    PHASE_HAZARD_PATTERNS,
    audit_song,
    generate_stem_plan,
    stem_plan,
)
from .diff import diff_projects
from .indexer import RppIndex, read_envelope_points
from .mute_fade import analyze_mute_fade_pairs
from .routing import (
    active_track_closure,
    compute_song_silence_gaps,
    describe_fx,
    eval_env_simple,
    fmt_mmss,
)
from .schema import EnvelopeDict, FxDict


def analyze_album(idx: RppIndex) -> dict[str, Any]:
    """Album-level summary of every song region in a multi-song .rpp project."""
    meta = idx.get_meta()
    base_bpm = float(meta.get("tempo", "120 4 4").split()[0])
    regions = idx.get_regions(songs_only=False)
    songs, sub_regions = (
        [r for r in regions if r["is_song"]],
        [r for r in regions if not r["is_song"]],
    )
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

    song_rows: list[dict[str, Any]] = []
    for r in songs:
        st, en, dur = r["start_s"], r["end_s"], r["duration_s"]
        active_set, items_by_track, _ = active_track_closure(idx, st, en)
        tpts = idx.get_tempo_points(st, en)
        bpms = sorted({round(tp["bpm"], 2) for tp in tpts}) if tpts else [base_bpm]
        fin_dur_s, fill_pct, gaps = compute_song_silence_gaps(
            st, en, items_by_track, mute_pts, vol_pts, min_gap_s=3.0
        )
        max_gap_s = max((g["dur_s"] for g in gaps), default=0.0)
        l_g = [
            ti
            for ti in items_by_track
            if tmap[ti]["pan"] <= -0.5 and "guitar" in tmap[ti]["path"].lower()
        ]
        r_g = [
            ti
            for ti in items_by_track
            if tmap[ti]["pan"] >= 0.5 and "guitar" in tmap[ti]["path"].lower()
        ]
        d_t = [
            ti
            for ti in items_by_track
            if "drum" in tmap[ti]["path"].lower()
            and any(i["active_type"] == "MIDI" for i in items_by_track[ti])
        ]
        nb = max(1, math.ceil(dur / 2.0))
        lr_cov = drum_cov = 0
        for bi in range(nb):
            a, b = st + bi * 2.0, min(en, st + (bi + 1) * 2.0)
            if any(
                i["pos_s"] < b and i["end_s"] > a for ti in l_g for i in items_by_track[ti]
            ) and any(i["pos_s"] < b and i["end_s"] > a for ti in r_g for i in items_by_track[ti]):
                lr_cov += 1
            if any(i["pos_s"] < b and i["end_s"] > a for ti in d_t for i in items_by_track[ti]):
                drum_cov += 1
        lr_guit_pct, drum_pct = round(100.0 * lr_cov / nb, 1), round(100.0 * drum_cov / nb, 1)
        dyn_envs = sum(
            1
            for ti in ({0} | active_set)
            for pts in envs_by_t.get(ti, [])
            if (
                vs := [eval_env_simple(pts, st), eval_env_simple(pts, en)]
                + [v for t_p, v, _ in pts if st < t_p < en]
            )
            and (max(vs) - min(vs) > 0.02)
        )
        leaf_tracks = len(items_by_track)
        stage = (
            "FINISHED"
            if (
                fill_pct >= 99.0
                and max_gap_s < 3.0
                and lr_guit_pct >= 85.0
                and leaf_tracks >= 40
                and dyn_envs >= 50
                and dur >= 180.0
                and "?" not in r["name"]
            )
            else (
                "SKETCH"
                if ("?" in r["name"] or drum_pct < 30.0 or fin_dur_s < 90.0 or leaf_tracks < 15)
                else "WIP"
            )
        )
        song_rows.append(
            {
                "region_num": r["region_num"],
                "name": r["name"],
                "start_s": round(st, 2),
                "end_s": round(en, 2),
                "start_mmss": fmt_mmss(st),
                "duration_s": round(dur, 2),
                "duration_mmss": fmt_mmss(dur),
                "finished_duration_s": fin_dur_s,
                "finished_duration_mmss": fmt_mmss(fin_dur_s),
                "fill_pct": fill_pct,
                "max_gap_s": max_gap_s,
                "silence_gaps": [g["window"] for g in gaps[:5]],
                "drum_pct": drum_pct,
                "lr_guit_pct": lr_guit_pct,
                "stage": stage,
                "bpm_range": f"{bpms[0]:g}" if len(bpms) == 1 else f"{bpms[0]:g}-{bpms[-1]:g}",
                "tempo_changes": len(tpts),
                "active_tracks": len(active_set),
                "leaf_tracks": leaf_tracks,
                "audio_tracks": sum(
                    1
                    for its in items_by_track.values()
                    if any(i["active_type"] != "MIDI" for i in its)
                ),
                "midi_tracks": sum(
                    1
                    for its in items_by_track.values()
                    if any(i["active_type"] == "MIDI" for i in its)
                ),
                "dyn_envelopes": dyn_envs,
                "markers": sum(1 for m in idx.get_markers_in_range(st, en) if m["name"].strip()),
            }
        )

    return {
        "rpp_path": str(idx.rpp_path),
        "rpp_size_mb": round(idx.rpp_path.stat().st_size / 1048576.0, 2),
        "index_cache_hit": idx.cache_hit,
        "index_build_s": idx.build_seconds,
        "base_tempo": meta.get("tempo", ""),
        "samplerate": meta.get("samplerate", ""),
        "master_vol_db": float(meta["master_vol_db"]) if "master_vol_db" in meta else 0.0,
        "total_tracks": len(all_tracks),
        "unmuted_tracks": sum(1 for t in all_tracks if not t["effective_muted"]),
        "total_songs": len(song_rows),
        "total_sub_regions": len(sub_regions),
        "total_album_min": round(sum(s["duration_s"] for s in song_rows) / 60.0, 2),
        "total_finished_min": round(sum(s["finished_duration_s"] for s in song_rows) / 60.0, 2),
        "master_fx_active": [f for f in master_fx if f["is_active"]],
        "master_fx_inactive": [f for f in master_fx if not f["is_active"]],
        "songs": song_rows,
    }


def analyze_song(idx: RppIndex, song_query: str) -> dict[str, Any]:
    """Region-scoped deep slice showing ONLY tracks, buses, FX, envelopes, and notes active in a song."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    active_set, items_by_track, active_sends_by_dst = active_track_closure(idx, st, en)
    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for fx in idx.get_fx():
        fx_by_track[fx["track_idx"]].append(fx)
    envs_by_track: dict[int, list[EnvelopeDict]] = defaultdict(list)
    for e in idx.get_envelopes_in_range(st, en):
        envs_by_track[e["track_idx"]].append(e)

    bus_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tidx in sorted(active_set):
        t, its = tmap[tidx], items_by_track.get(tidx, [])
        tfx = [
            describe_fx(idx, f, decode_details=(t["depth"] <= 1)) for f in fx_by_track.get(tidx, [])
        ]
        bus_groups[t["path"].split(" / ")[0]].append(
            {
                "idx": tidx,
                "name": t["name"],
                "depth": t["depth"],
                "path": t["path"],
                "vol_db": t["vol_db"],
                "pan": round(t["pan"], 2),
                "width": round(t["width"], 2),
                "mainsend": bool(t["mainsend"]),
                "items_audio": sum(1 for i in its if i["active_type"] != "MIDI"),
                "items_midi": sum(1 for i in its if i["active_type"] == "MIDI"),
                "active_fx": [f for f in tfx if f["is_active"]],
                "inactive_fx_count": sum(1 for f in tfx if not f["is_active"]),
                "sends_in": [
                    f"{tmap[s['src_idx']]['name'] or ('#' + str(s['src_idx']))} ({s['vol_db']:+.1f}dB)"
                    for s in active_sends_by_dst.get(tidx, [])
                    if s["src_idx"] in tmap
                ],
                "envelopes": [
                    f"{e['env_type']}:{e['param_name']}({e['point_count']}pts)"
                    for e in envs_by_track.get(tidx, [])
                ],
            }
        )

    master_fx = [describe_fx(idx, f, decode_details=True) for f in fx_by_track.get(0, [])]
    notes = [
        {
            "song_mmss": fmt_mmss(m["pos_s"] - st),
            "abs_mmss": fmt_mmss(m["pos_s"]),
            "pos_s": round(m["pos_s"], 2),
            "text": m["name"],
        }
        for m in idx.get_markers_in_range(st, en)
        if m["name"].strip()
    ]
    return {
        "song": {
            "region_num": song["region_num"],
            "name": song["name"],
            "start_s": round(st, 2),
            "end_s": round(en, 2),
            "duration_s": round(song["duration_s"], 2),
            "duration_mmss": fmt_mmss(song["duration_s"]),
        },
        "active_track_count": len(active_set),
        "total_project_tracks": len(tmap),
        "master_fx_active": [f for f in master_fx if f["is_active"]],
        "master_fx_inactive": [f for f in master_fx if not f["is_active"]],
        "master_envelopes": [
            f"{e['env_type']}:{e['param_name']} ({e['point_count']}pts, {e['v_min']:.2f}..{e['v_max']:.2f})"
            for e in envs_by_track.get(0, [])
        ],
        "bus_groups": dict(bus_groups),
        "producer_notes": notes,
    }


__all__ = [
    "DYNAMICS_PATTERNS",
    "PHASE_HAZARD_PATTERNS",
    "analyze_album",
    "analyze_mute_fade_pairs",
    "analyze_song",
    "audit_song",
    "diff_projects",
    "generate_stem_plan",
    "stem_plan",
]
