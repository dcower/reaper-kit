"""Pure-stdlib automation transition analyzer, arrangement heatmap, and PLAYRATE/stretch-marker audit."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .indexer import RppIndex, read_envelope_points
from .inspect_automation import analyze_automation
from .routing import active_track_closure, compute_song_silence_gaps, eval_env_simple, fmt_mmss
from .schema import TrackDict

# Re-export alias for API compatibility.
_eval_env_simple = eval_env_simple
_eval_env_at = eval_env_simple

ROLE_ORDER = [
    "Drums MIDI",
    "Bass",
    "Dist Guit L/R",
    "Dist Guit Extra",
    "Leads / Solo",
    "Clean / Amb Guit",
    "Synth Leads",
    "Synth Pads / FX",
    "Other",
]


def _classify_track_role(t: TrackDict, has_midi: bool) -> str:
    pl, nl = t["path"].lower(), t["name"].lower()
    if any(k in pl for k in ("drum", "kick", "snare", "tom", "perc")):
        return "Drums MIDI" if has_midi else "Other"
    if "bass" in pl or nl in ("di", "bass amp"):
        return "Bass"
    if "synths: leads" in pl or ("synth" in pl and "lead" in pl):
        return "Synth Leads"
    if (
        "synths: pads" in pl
        or "synth" in pl
        or any(
            k in nl
            for k in ("pad", "boop", "noise", "ambient", "drone", "organ", "piano", "strings")
        )
    ):
        return "Synth Pads / FX"
    if any(k in pl for k in ("lead", "solo", "wah", "melody", "ghost guitar", "ebow", "octave")):
        return "Leads / Solo"
    if "distorted guitars" in pl or "dist" in pl:
        if any(
            k in nl
            for k in ("l3", "r3", "center", "3", "4", "harmony", "extra", "layer", "high", "quad")
        ):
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
            mute_pts[e["track_idx"]] = read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )
        elif e["env_type"] in ("VOLENV2", "VOLENV"):
            vol_pts[e["track_idx"]] = read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )

    track_role: dict[int, str] = {}
    role_tracks: dict[str, list[str]] = defaultdict(list)
    for tidx in item_tracks:
        role = _classify_track_role(
            tmap[tidx], any(i["active_type"] == "MIDI" for i in items_by_track[tidx])
        )
        track_role[tidx] = role
        role_tracks[role].append(f"#{tidx} {tmap[tidx]['name']}")

    nbuckets = max(1, math.ceil(dur / step_s))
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
            "role": r,
            "track_count": len(role_tracks[r]),
            "tracks": role_tracks[r][:6],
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
                transitions.append(
                    {
                        "song_mmss": fmt_mmss(rel_s),
                        "entered": entered,
                        "exited": exited,
                        "active_tracks": bucket_total_tracks[bi],
                    }
                )
        prev_sig = cur_sig
        mid_roles = [
            r
            for r in (
                "Dist Guit L/R",
                "Dist Guit Extra",
                "Leads / Solo",
                "Synth Leads",
                "Clean / Amb Guit",
            )
            if role_counts[r][bi] > 0
        ]
        if (len(mid_roles) >= 3 and "Dist Guit L/R" in mid_roles) or bucket_total_tracks[bi] >= 10:
            collisions.append(
                {
                    "song_mmss": fmt_mmss(rel_s),
                    "end_mmss": fmt_mmss(min(dur, rel_s + step_s)),
                    "active_tracks": bucket_total_tracks[bi],
                    "competing_roles": mid_roles,
                }
            )

    merged_collisions: list[dict[str, Any]] = []
    for col in collisions:
        if (
            merged_collisions
            and merged_collisions[-1]["end_mmss"] == col["song_mmss"]
            and merged_collisions[-1]["competing_roles"] == col["competing_roles"]
        ):
            merged_collisions[-1]["end_mmss"] = col["end_mmss"]
            merged_collisions[-1]["peak_tracks"] = max(
                merged_collisions[-1]["peak_tracks"], col["active_tracks"]
            )
        else:
            merged_collisions.append(
                {
                    "window": f"{col['song_mmss']}-{col['end_mmss']}",
                    "end_mmss": col["end_mmss"],
                    "peak_tracks": col["active_tracks"],
                    "competing_roles": col["competing_roles"],
                }
            )
    for mc in merged_collisions:
        mc["window"] = f"{mc['window'].split('-')[0]}-{mc['end_mmss']}"
        mc.pop("end_mmss", None)

    marker_context = []
    for m in idx.get_markers_in_range(st, en):
        if not m["name"].strip():
            continue
        p = m["pos_s"]
        sounding = [
            f"#{ti} {tmap[ti]['name']}"
            for ti in item_tracks
            if _audible(ti, max(st, p - 0.5), min(en, p + 0.5))
        ]
        marker_context.append(
            {
                "song_mmss": fmt_mmss(p - st),
                "text": m["name"],
                "sounding_count": len(sounding),
                "sounding_tracks": sounding[:8],
            }
        )

    fin_dur_s, fill_pct, silence_gaps = compute_song_silence_gaps(
        st, en, items_by_track, mute_pts, vol_pts, min_gap_s=3.0
    )
    return {
        "song": song["name"],
        "duration_mmss": fmt_mmss(dur),
        "finished_duration_mmss": fmt_mmss(fin_dur_s),
        "fill_pct": fill_pct,
        "silence_gaps": [g["window"] for g in silence_gaps],
        "step_s": step_s,
        "buckets": nbuckets,
        "peak_simultaneous_tracks": max(bucket_total_tracks) if bucket_total_tracks else 0,
        "heatmap": heatmap_rows,
        "transitions": transitions[:20],
        "masking_collisions": merged_collisions[:15],
        "marker_context": marker_context,
    }


def analyze_stretch(
    idx: RppIndex, song_query: str | None = None, min_ratio: float = 1.5
) -> dict[str, Any]:
    """Audit PLAYRATE time-stretching/pitch-shifting and SM stretch-marker severity."""
    tmap = idx.get_track_map()
    songs = idx.get_regions(songs_only=True)
    if song_query:
        song = idx.find_song(song_query)
        st, en, scope = song["start_s"], song["end_s"], f"Song: {song['name']}"
    else:
        song, st, en, scope = None, 0.0, 1e9, "Full Album"

    items = [
        it
        for it in idx.get_items_in_range(st, en, unmuted_only=True)
        if not tmap[it["track_idx"]]["effective_muted"]
    ]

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
        tidx, rate, pitch = (
            it["track_idx"],
            float(it.get("playrate", 1.0)),
            float(it.get("pitch_st", 0.0)),
        )
        sm_cnt, sm_sev = int(it.get("sm_count", 0)), float(it.get("sm_max_ratio", 1.0))
        fname = Path(it["active_file"]).name if it["active_file"] else it["active_name"]
        sname, rel_s = _song_label(it["pos_s"])
        if abs(rate - 1.0) > 1e-4:
            rate_stretched.append(
                {
                    "song": sname,
                    "song_mmss": fmt_mmss(rel_s),
                    "track_idx": tidx,
                    "track": tmap[tidx]["path"],
                    "rate": round(rate, 4),
                    "preserve_pitch": bool(it.get("preserve_pitch", 1)),
                    "pitch_st": round(pitch, 2),
                    "len_s": round(it["len_s"], 2),
                    "file": fname,
                }
            )
        if abs(pitch) > 1e-3:
            pitch_shifted.append(
                {
                    "song": sname,
                    "song_mmss": fmt_mmss(rel_s),
                    "track_idx": tidx,
                    "track": tmap[tidx]["path"],
                    "pitch_st": round(pitch, 2),
                    "rate": round(rate, 4),
                    "file": fname,
                }
            )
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
                sm_hazards.append(
                    {
                        "song": sname,
                        "song_mmss": fmt_mmss(rel_s),
                        "track_idx": tidx,
                        "track": tmap[tidx]["path"],
                        "max_ratio": sm_sev,
                        "sm_count": sm_cnt,
                        "len_s": round(it["len_s"], 2),
                        "file": fname,
                    }
                )

    sm_hazards.sort(key=lambda x: (-x["max_ratio"], x["song"], x["song_mmss"]))
    return {
        "scope": scope,
        "audible_items_scanned": len(items),
        "rate_stretched_count": len(rate_stretched),
        "pitch_shifted_count": len(pitch_shifted),
        "sm_items_count": sum(sm_buckets.values()),
        "sm_severity_histogram": dict(sm_buckets),
        "pitch_shifted_items": pitch_shifted[:20],
        "rate_stretched_sample": rate_stretched[:20],
        "sm_hazard_count": len(sm_hazards),
        "sm_hazards": sm_hazards[:30],
    }


__all__ = ["analyze_arrangement", "analyze_automation", "analyze_stretch"]
