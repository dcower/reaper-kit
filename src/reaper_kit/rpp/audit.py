"""Pure-stdlib mix-hygiene audit and pre-master stem export planner."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import PluginRegistry, default_plugin_registry
from .decoders_jsfx import decode_jsfx_named
from .indexer import RppIndex
from .mute_fade import analyze_mute_fade_pairs
from .routing import (
    active_track_closure,
    describe_fx,
    detect_orphaned_sidechains,
    fmt_mmss,
)
from .schema import FxDict

PHASE_HAZARD_PATTERNS = (
    ("centercanceler", "Subtracts Mid signal -> severe anti-phase / mono cancellation"),
    ("stereoenhancer", "Synthetic phase/width enhancer -> check mono translation"),
    ("stereowidth", "Stereo width processor -> verify >150 Hz mono safety"),
)
DYNAMICS_PATTERNS = (
    "reacomp",
    "reaxcomp",
    "limiter",
    "compressor",
    "comp",
    "maximizer",
    "dynamics",
)


def _is_dynamics_fx(fx: FxDict, registry: PluginRegistry) -> bool:
    low = (fx.get("name", "") + " " + fx.get("js_path", "")).lower()
    if any(p in low for p in DYNAMICS_PATTERNS):
        return True
    if fx.get("plugin_type") == "JS":
        op: dict[str, Any] = {
            "op": "insert_jsfx",
            "js_path": fx.get("js_path") or fx.get("name", ""),
            "sliders": fx.get("js_sliders") or [],
        }
        return registry.classify_nonlinear(op)[0]
    return False


def audit_song(
    idx: RppIndex, song_query: str | None = None, *, plugins: PluginRegistry | None = None
) -> dict[str, Any]:
    """Automated mix-hygiene and engineering audit for a song (or full album)."""
    reg = plugins if plugins is not None else default_plugin_registry()
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        st, en, scope = (
            song["start_s"],
            song["end_s"],
            f"Song: {song['name']} ({fmt_mmss(song['start_s'])}-{fmt_mmss(song['end_s'])})",
        )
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

    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx.get_fx():
        fx_by_track[f["track_idx"]].append(f)
    mf = analyze_mute_fade_pairs(
        idx,
        active_set,
        st,
        en,
        tmap,
        items_by_track=items_by_track,
        rel_origin_s=st if song_query else 0.0,
    )
    mfx = [describe_fx(idx, f, decode_details=True) for f in fx_by_track.get(0, [])]
    findings: dict[str, Any] = {
        "phase_hazards": [],
        "hard_clippers": [],
        "stretch_hazards": [],
        "orphaned_sidechains": detect_orphaned_sidechains(
            idx, tmap, active_sends_by_dst, fx_by_track
        ),
        "hard_mute_toggles": mf["hard_mute_toggles"],
        "clean_fade_mutes_count": len(mf["clean_fade_mutes"]),
        "same_track_overlaps": [],
        "take_vol_outliers": [],
        "zero_fade_summary": {
            "audio_items_total": 0,
            "zero_fadein": 0,
            "zero_fadeout": 0,
            "top_tracks": [],
        },
        "stacked_dynamics": [],
        "stacked_eq": [],
        "gain_staging": [],
        "missing_media": [],
        "fx_clutter": [],
        "master_bus": [
            {
                "active_count": sum(1 for f in mfx if f["is_active"]),
                "inactive_count": sum(1 for f in mfx if not f["is_active"]),
                "active_chain": [
                    f"{f['slot']}. {f['name']}"
                    + (f" [{f['status']}, wet={f['wet']}]" if f["status"] != "ACTIVE" else "")
                    for f in mfx
                    if f["is_active"]
                ],
                "inactive_chain": [
                    f"{f['slot']}. {f['name']} [{f['status']}]" for f in mfx if not f["is_active"]
                ],
            }
        ],
    }
    rpp_dir, checked_files, total_inactive_fx, zf_by_t = idx.rpp_path.parent, set(), 0, []
    origin = st if song_query else 0.0
    for tidx in sorted(active_set):
        t, tfx = tmap[tidx], fx_by_track.get(tidx, [])
        active_fx, inactive_fx = (
            [f for f in tfx if f["is_active"]],
            [f for f in tfx if not f["is_active"]],
        )
        total_inactive_fx += len(inactive_fx)
        for f in active_fx:
            low = (f["name"] + " " + f["js_path"]).lower()
            js_dec = (
                decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"])
                if f["plugin_type"] == "JS"
                else {}
            )
            js_p = js_dec.get("params", {})
            for pat, reason in PHASE_HAZARD_PATTERNS:
                if pat in low:
                    extra = (
                        f" [Center Boost={js_p['Center Boost (dB)']} dB -> VANISHES IN MONO!]"
                        if (
                            "stereowidth" in low
                            and isinstance(js_p.get("Center Boost (dB)"), (int, float))
                            and js_p["Center Boost (dB)"] <= -6
                        )
                        else (
                            f" [Width High={js_p['Width High (%)']}% >{js_p.get('Crossover (Hz)', 500)}Hz]"
                            if (
                                "stereoenhancer" in low
                                and isinstance(js_p.get("Width High (%)"), (int, float))
                                and js_p["Width High (%)"] > 120
                            )
                            else ""
                        )
                    )
                    findings["phase_hazards"].append(
                        {
                            "track_idx": tidx,
                            "track": t["path"],
                            "plugin": f["name"],
                            "wet": f["wet"],
                            "reason": reason + extra,
                        }
                    )
            if "hard_clip_ceiling_db" in js_dec and js_dec["hard_clip_ceiling_db"] <= 0.5:
                findings["hard_clippers"].append(
                    {
                        "track_idx": tidx,
                        "track": t["path"],
                        "plugin": f["name"],
                        "adj_db": js_p.get("Adjustment (dB)", 0),
                        "ceiling_db": js_dec["hard_clip_ceiling_db"],
                    }
                )

        t_items = items_by_track.get(tidx, [])
        audio_items = sorted(
            [it for it in t_items if it["active_type"] != "MIDI"], key=lambda x: x["pos_s"]
        )
        zf_in = zf_out = 0
        for ai, it in enumerate(audio_items):
            findings["zero_fade_summary"]["audio_items_total"] += 1
            if (it.get("fadein_s") or 0.0) <= 1e-6:
                zf_in += 1
                findings["zero_fade_summary"]["zero_fadein"] += 1
            if (it.get("fadeout_s") or 0.0) <= 1e-6:
                zf_out += 1
                findings["zero_fade_summary"]["zero_fadeout"] += 1
            if ai > 0 and (ov := audio_items[ai - 1]["end_s"] - it["pos_s"]) > 0.25:
                prev = audio_items[ai - 1]
                findings["same_track_overlaps"].append(
                    {
                        "track_idx": tidx,
                        "track": t["path"],
                        "song_mmss": fmt_mmss(it["pos_s"] - origin),
                        "overlap_s": round(ov, 2),
                        "fixed_lanes": bool(t.get("fixed_lanes")),
                        "file_a": Path(prev["active_file"]).name
                        if prev["active_file"]
                        else prev["active_name"],
                        "file_b": Path(it["active_file"]).name
                        if it["active_file"]
                        else it["active_name"],
                    }
                )
        if zf_in or zf_out:
            zf_by_t.append((zf_in + zf_out, zf_in, zf_out, tidx, t["path"]))
        for it in t_items:
            fn = it["active_file"]
            if it.get("sm_max_ratio", 1.0) >= 2.0:
                findings["stretch_hazards"].append(
                    {
                        "track_idx": tidx,
                        "track": t["path"],
                        "song_mmss": fmt_mmss(it["pos_s"] - origin),
                        "ratio": it["sm_max_ratio"],
                        "sm_count": it["sm_count"],
                        "file": Path(fn).name if fn else it["active_name"],
                    }
                )
            tv, tp = it.get("take_vol_db") or 0.0, it.get("take_pan") or 0.0
            if abs(tv) >= 6.0 or abs(tp) >= 0.05:
                findings["take_vol_outliers"].append(
                    {
                        "track_idx": tidx,
                        "track": t["path"],
                        "song_mmss": fmt_mmss(it["pos_s"] - origin),
                        "take_vol_db": round(tv, 2),
                        "take_pan": round(tp, 2),
                        "file": Path(fn).name if fn else it["active_name"],
                    }
                )
            if fn and fn not in checked_files:
                checked_files.add(fn)
                if not (Path(fn) if os.path.isabs(fn) else (rpp_dir / fn)).exists():
                    findings["missing_media"].append(
                        {"track_idx": tidx, "track": t["name"], "file": fn}
                    )
        dyn = [f["name"] for f in active_fx if _is_dynamics_fx(f, reg)]
        if len(dyn) >= 3:
            findings["stacked_dynamics"].append(
                {"track_idx": tidx, "track": t["path"], "count": len(dyn), "plugins": dyn}
            )
        eqs = [
            f["name"]
            for f in active_fx
            if "reaeq" in f["name"].lower() or "equalizer" in f["name"].lower()
        ]
        if len(eqs) >= 3:
            findings["stacked_eq"].append(
                {"track_idx": tidx, "track": t["path"], "count": len(eqs), "plugins": eqs}
            )
        if t["vol_db"] > 6.0 or (-140.0 < t["vol_db"] < -24.0):
            findings["gain_staging"].append(
                {
                    "track_idx": tidx,
                    "track": t["path"],
                    "vol_db": t["vol_db"],
                    "pan": round(t["pan"], 2),
                }
            )
        if len(inactive_fx) >= 4:
            findings["fx_clutter"].append(
                {
                    "track_idx": tidx,
                    "track": t["path"],
                    "inactive_count": len(inactive_fx),
                    "active_count": len(active_fx),
                }
            )

    findings["same_track_overlaps"].sort(key=lambda x: -x["overlap_s"])
    findings["take_vol_outliers"].sort(key=lambda x: -abs(x["take_vol_db"]))
    zf_by_t.sort(key=lambda x: -x[0])
    findings["zero_fade_summary"]["top_tracks"] = [
        {"track_idx": ti, "track": p, "zero_fadein": zfi, "zero_fadeout": zfo}
        for _tot, zfi, zfo, ti, p in zf_by_t[:8]
    ]
    return {
        "scope": scope,
        "active_tracks_audited": len(active_set),
        "total_inactive_fx_on_active_tracks": total_inactive_fx,
        "findings": findings,
        "producer_notes": [
            {"song_mmss": fmt_mmss(m["pos_s"] - origin), "text": m["name"]}
            for m in markers
            if m["name"].strip()
        ],
    }


def generate_stem_plan(idx: RppIndex, song_query: str) -> dict[str, Any]:
    """Generate a minimal clean pre-master bus stem export plan for a song."""
    song = idx.find_song(song_query)
    tmap = idx.get_track_map()
    active_set, _, _ = active_track_closure(idx, song["start_s"], song["end_s"])
    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        fx_by_track[f["track_idx"]].append(f)
    rules = [
        ("Kick", lambda t: t["name"].lower() == "kick" and "drum" in t["path"].lower()),
        ("Snare", lambda t: t["name"].lower() == "snare" and "drum" in t["path"].lower()),
        ("Overheads", lambda t: "overhead" in t["name"].lower() and "drum" in t["path"].lower()),
        ("Drum Room", lambda t: t["name"].lower() == "room" and "drum" in t["path"].lower()),
        (
            "Drum Toms / FX / Reverbs",
            lambda t: (
                t["depth"] == 1
                and ("reverb" in t["name"].lower() or "tom" in t["name"].lower())
                and "guitar" not in t["path"].lower()
            ),
        ),
        (
            "Bass (DI + Amp)",
            lambda t: (
                t["name"].lower() in ("all bass", "di", "bass amp", "distorted")
                and "bass" in t["path"].lower()
            ),
        ),
        ("Distorted Guitars", lambda t: t["name"].lower() == "distorted guitars"),
        (
            "Clean / Ambient Guitars",
            lambda t: (
                "all guitars /" in t["path"].lower()
                and t["depth"] == 1
                and t["name"].lower() != "distorted guitars"
            ),
        ),
        ("Synths: Leads", lambda t: t["name"].lower() == "synths: leads"),
        ("Synths: Pads", lambda t: t["name"].lower() == "synths: pads"),
    ]
    stems = [
        {
            "stem_group": lbl,
            "tracks": [
                {
                    "idx": m["idx"],
                    "name": m["name"],
                    "vol_db": m["vol_db"],
                    "active_fx": [f["name"] for f in fx_by_track.get(m["idx"], [])],
                }
                for m in matches
            ],
        }
        for lbl, pred in rules
        if (matches := [tmap[i] for i in sorted(active_set) if pred(tmap[i])])
    ]
    master_active = [f["name"] for f in fx_by_track.get(0, [])]
    phase_active = [
        f"{tmap[ti]['name']} ({f['name']})"
        for ti in sorted(active_set)
        for f in fx_by_track.get(ti, [])
        if any(p in (f["name"] + " " + f["js_path"]).lower() for p, _ in PHASE_HAZARD_PATTERNS)
    ]
    checklist = [
        f"Bypass all {len(master_active)} active Master FX before rendering stems ({', '.join(master_active[:6])})"
        if master_active
        else "Master FX already clear"
    ]
    if phase_active:
        checklist.append(f"Check/bypass active phase-width FX: {', '.join(phase_active[:4])}")
    checklist.append(
        f"Render Settings: Region Render Matrix -> Selected Region (R{song['region_num']}), 44.1 kHz / 24-bit WAV, Tail 3000ms, No Normalize"
    )
    return {
        "song": song["name"],
        "region_num": song["region_num"],
        "range": f"{fmt_mmss(song['start_s'])} -> {fmt_mmss(song['end_s'])} ({fmt_mmss(song['duration_s'])})",
        "pre_export_checklist": checklist,
        "recommended_stems": stems,
    }


stem_plan = generate_stem_plan


__all__ = [
    "DYNAMICS_PATTERNS",
    "PHASE_HAZARD_PATTERNS",
    "audit_song",
    "generate_stem_plan",
    "stem_plan",
]
