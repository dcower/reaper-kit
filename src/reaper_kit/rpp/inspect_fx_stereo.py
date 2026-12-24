"""Pure-stdlib deep FX inspection, stereo/panning symmetry audit, and cross-song bus safety matrix."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from ..config import ChunkCodecRegistry, ProtectionPolicy
from .decoders_cockos import decode_reaeq_chunk
from .decoders_jsfx import decode_jsfx_named, decode_plugin_deep
from .indexer import RppIndex, read_envelope_points
from .routing import active_track_closure, eval_env_simple, resolve_track


def _decode_plugin_generic(
    idx: RppIndex,
    fx: dict[str, Any],
    codecs: ChunkCodecRegistry | None,
) -> dict[str, Any]:
    if codecs is not None:
        dec = codecs.decode(idx.rpp_path, fx)
        if dec:
            return dec
    res = decode_plugin_deep(idx.rpp_path, fx)
    if res:
        return res
    if fx["plugin_type"] == "JS":
        js = decode_jsfx_named(fx["js_path"] or fx["name"], fx["js_sliders"])
        if js:
            return {"decoder": "JSFX", **js}
    return {}


def inspect_fx(
    idx: RppIndex,
    song_query: str | None = None,
    track_query: str | None = None,
    plugin_filter: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Deep plugin inspection across Cockos, JSFX, and any registered ChunkCodecRegistry codecs."""
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        active_set, _, _ = active_track_closure(idx, song["start_s"], song["end_s"])
        scope_tracks = {0} | active_set
        scope_label = f"Song: {song['name']}"
    else:
        scope_tracks = {0} | {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        scope_label = "Full Album (All Unmuted Tracks)"

    if track_query:
        ti = resolve_track(tmap, scope_tracks - {0}, track_query)
        scope_tracks = {ti}
        scope_label += f" | Track: {'MASTER' if ti == 0 else tmap[ti]['path']}"

    pf_low = plugin_filter.lower() if plugin_filter else None
    decoded_entries: list[dict[str, Any]] = []
    decoder_counts: Counter[str] = Counter()
    reafir_pdc: list[dict[str, Any]] = []
    reatune_list: list[dict[str, Any]] = []
    jsfx_clippers: list[dict[str, Any]] = []
    codec_summaries: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for fx in idx.get_fx(active_only=True):
        tidx = fx["track_idx"]
        if tidx not in scope_tracks:
            continue
        if pf_low and pf_low not in fx["name"].lower() and pf_low not in fx["custom_name"].lower():
            continue
        decoded = _decode_plugin_generic(idx, fx, codecs)
        if not decoded and not pf_low:
            continue

        tpath = "MASTER" if tidx == 0 else tmap[tidx]["path"]
        decoded_entries.append(
            {
                "track_idx": tidx,
                "track": tpath,
                "slot": fx["slot_idx"] + 1,
                "plugin": fx["name"],
                "comment": fx.get("fx_comment", ""),
                "wet": round(fx["wet"], 3),
                "wet_env": bool(fx["has_wet_env"]),
                "decoded": decoded,
            }
        )
        dec_name = str(decoded.get("decoder", "Opaque"))
        decoder_counts[dec_name] += 1

        if dec_name == "ReaFir" and decoded.get("pdc_ms"):
            reafir_pdc.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "fft_size": decoded["fft_size"],
                    "pdc_ms": decoded["pdc_ms"],
                    "mode": decoded.get("mode", ""),
                }
            )
        elif dec_name == "ReaTune":
            reatune_list.append({"track_idx": tidx, "track": tpath, **decoded})
        elif dec_name == "JSFX" and "hard_clip_ceiling_db" in decoded:
            jsfx_clippers.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "plugin": fx["name"],
                    "params": decoded.get("params", {}),
                    "ceiling_db": decoded["hard_clip_ceiling_db"],
                }
            )
        elif dec_name not in ("Opaque", "ReaEQ", "ReaComp", "ReaGate", "ReaXcomp", "JSFX"):
            codec_summaries[dec_name].append(
                {"track_idx": tidx, "track": tpath, "plugin": fx["name"], **decoded}
            )

    return {
        "scope": scope_label,
        "plugin_filter": plugin_filter,
        "total_decoded": len(decoded_entries),
        "by_decoder": dict(decoder_counts.most_common()),
        "summary": {
            "reafir_pdc": reafir_pdc,
            "reatune": reatune_list,
            "jsfx_clippers": jsfx_clippers,
            "codecs": dict(codec_summaries),
        },
        "entries": decoded_entries,
    }


def _pair_key_and_side(t: dict[str, Any]) -> tuple[str, str] | None:
    """Detect L/R paired track names within the same parent folder."""
    nm = t["name"].strip()
    parent = t["parent_idx"]
    patterns = [
        (r"^(.*?\b)L(\d*)$", "L"),
        (r"^(.*?\b)R(\d*)$", "R"),
        (r"^(.*?\b)L(\s+Amp|\s*\(.*\))$", "L"),
        (r"^(.*?\b)R(\s+Amp|\s*\(.*\))$", "R"),
        (r"^LC(\b.*)$", "L"),
        (r"^RC(\b.*)$", "R"),
    ]
    for pat, side in patterns:
        m = re.match(pat, nm)
        if m:
            suffix = m.group(2) if m.lastindex and m.lastindex >= 2 else ""
            return f"{parent}::{m.group(1)}|{suffix}", side
    return None


def analyze_stereo(
    idx: RppIndex,
    song_query: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Audit stereo/panning architecture, L/R pair symmetry, and mono-collapse risks."""
    meta = idx.get_meta()
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        st, en = song["start_s"], song["end_s"]
        active_set, items_by_track, _ = active_track_closure(idx, st, en)
        scope = f"Song: {song['name']}"
    else:
        st, en = 0.0, 1e9
        active_set = {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        items_by_track = defaultdict(list)
        for it in idx.get_items_in_range(0.0, 1e9, unmuted_only=True):
            if it["track_idx"] in active_set:
                items_by_track[it["track_idx"]].append(it)
        scope = "Full Album (All Unmuted Tracks)"

    fx_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        if f["track_idx"] in active_set:
            fx_by_track[f["track_idx"]].append(f)

    mono_risks: list[dict[str, Any]] = []
    for tidx in sorted(active_set):
        t = tmap[tidx]
        for f in fx_by_track.get(tidx, []):
            low = (f["name"] + " " + f["js_path"]).lower()
            if f["plugin_type"] == "JS":
                p = decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"]).get("params", {})
                if "stereowidth" in low:
                    cb = p.get("Center Boost (dB)", 0)
                    mono_risks.append(
                        {
                            "severity": "HIGH"
                            if isinstance(cb, (int, float)) and cb <= -6
                            else "MED",
                            "track_idx": tidx,
                            "track": t["path"],
                            "plugin": f["name"],
                            "detail": f"Center Boost={cb} dB, Width Balance={p.get('Width Balance (%)', 0)}%",
                        }
                    )
                elif "stereoenhancer" in low:
                    mono_risks.append(
                        {
                            "severity": "HIGH",
                            "track_idx": tidx,
                            "track": t["path"],
                            "plugin": f["name"],
                            "detail": f"Width High={p.get('Width High (%)', 100)}% above {p.get('Crossover (Hz)', 500)}Hz",
                        }
                    )
                elif (
                    "tremolo" in low
                    and isinstance(p.get("Stereo Seperation"), (int, float))
                    and p["Stereo Seperation"] >= 0.5
                ):
                    mono_risks.append(
                        {
                            "severity": "LOW",
                            "track_idx": tidx,
                            "track": t["path"],
                            "plugin": f["name"],
                            "detail": f"Opposite-phase stereo tremolo (sep={p['Stereo Seperation']}, amt={p.get('Amount (dB)', 0)}dB)",
                        }
                    )

    width_envs: list[dict[str, Any]] = []
    for e in idx.get_envelopes_for_tracks(active_set, active_only=True):
        if e["env_type"] == "WIDTHENV2":
            pts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
            vals = [eval_env_simple(pts, st), eval_env_simple(pts, en)] + [
                v for t_p, v, _ in pts if st < t_p < en
            ]
            if vals and min(vals) < 0.95:
                width_envs.append(
                    {
                        "track_idx": e["track_idx"],
                        "track": tmap[e["track_idx"]]["path"],
                        "min_width_pct": round(min(vals) * 100.0, 1),
                        "max_width_pct": round(max(vals) * 100.0, 1),
                    }
                )

    low_end_mono_flags: list[dict[str, Any]] = []
    for tidx in sorted(active_set):
        t = tmap[tidx]
        pl, nl = t["path"].lower(), t["name"].lower()
        is_low_end = ("all bass" in pl) or ("kick" in nl)
        is_drum_rev = "master drum bus" in pl and "reverb" in nl
        if is_low_end and abs(t["pan"]) >= 0.05:
            low_end_mono_flags.append(
                {
                    "severity": "HIGH",
                    "track_idx": tidx,
                    "track": t["path"],
                    "detail": f"Off-center pan={t['pan']:+.2f} ({len(items_by_track.get(tidx, []))} items)",
                }
            )
        if (is_low_end or is_drum_rev) and codecs is not None:
            has_hpf = any(
                any(
                    b["type"] == "HPF" and b["enabled"] and b["freq_hz"] >= 60.0
                    for b in decode_reaeq_chunk(idx.rpp_path, f["byte_start"], f["byte_end"])
                )
                for f in fx_by_track.get(tidx, [])
                if "reaeq" in f["name"].lower()
            )
            for f in fx_by_track.get(tidx, []):
                dec = codecs.decode(idx.rpp_path, f)
                if not isinstance(dec, dict):
                    continue
                if (
                    "LowCut" in dec
                    and float(dec.get("LowCut", 1.0)) <= 0.005
                    and float(dec.get("Mix", 0.0)) >= 0.1
                    and not has_hpf
                ):
                    low_end_mono_flags.append(
                        {
                            "severity": "HIGH"
                            if ("bass" in pl or "kick" in nl or is_drum_rev)
                            else "MED",
                            "track_idx": tidx,
                            "track": t["path"],
                            "detail": f"{f['name']} (Mix={dec.get('Mix')}, LowCut=0.0, no HPF)",
                        }
                    )

    narrowed_tracks = [
        {
            "track_idx": tidx,
            "track": tmap[tidx]["path"],
            "width_pct": round(tmap[tidx]["width"] * 100.0, 1),
        }
        for tidx in sorted(active_set)
        if tmap[tidx]["width"] < 0.99
    ]

    pairs_map: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    paired_ids: set[int] = set()
    for tidx in sorted(active_set):
        res = _pair_key_and_side(tmap[tidx])
        if res and res[1] not in pairs_map[res[0]]:
            pairs_map[res[0]][res[1]] = tmap[tidx]

    lr_pairs: list[dict[str, Any]] = []
    for _pkey, sides in sorted(pairs_map.items()):
        if "L" not in sides or "R" not in sides:
            continue
        tl, tr = sides["L"], sides["R"]
        paired_ids.update((tl["idx"], tr["idx"]))
        issues: list[str] = []
        if abs(round(tl["pan"] + tr["pan"], 2)) >= 0.08:
            issues.append(f"pan asymmetry (L={tl['pan']:+.2f}, R={tr['pan']:+.2f})")
        vol_diff = round(tl["vol_db"] - tr["vol_db"], 2)
        if abs(vol_diff) >= 1.0:
            issues.append(
                f"fader delta {vol_diff:+.1f} dB (L={tl['vol_db']:+.1f}, R={tr['vol_db']:+.1f})"
            )
        if tl.get("fx_enabled", 1) != tr.get("fx_enabled", 1):
            issues.append(
                f"FX chain enable mismatch (L={tl.get('fx_enabled')}, R={tr.get('fx_enabled')})"
            )
        if codecs is not None:
            for fl in fx_by_track.get(tl["idx"], []):
                dl = codecs.decode(idx.rpp_path, fl)
                if not isinstance(dl, dict) or "active_rig" not in dl:
                    continue
                fr = next(
                    (f for f in fx_by_track.get(tr["idx"], []) if f["name"] == fl["name"]), None
                )
                dr = codecs.decode(idx.rpp_path, fr) if fr else None
                if isinstance(dr, dict):
                    if dl.get("active_rig") != dr.get("active_rig"):
                        issues.append(f"dual-rig diff ({fl['name']})")
                    if (
                        "master_out_db" in dl
                        and "master_out_db" in dr
                        and abs(dl["master_out_db"] - dr["master_out_db"]) >= 1.0
                    ):
                        od = round(dl["master_out_db"] - dr["master_out_db"], 2)
                        issues.append(
                            f"out_level delta {od:+.2f} dB (L={dl['master_out_db']:+.2f} vs R={dr['master_out_db']:+.2f})"
                        )
                break
        il, ir = len(items_by_track.get(tl["idx"], [])), len(items_by_track.get(tr["idx"], []))
        if (il > 0 or ir > 0) and abs(il - ir) >= max(2, int(0.4 * max(il, ir))):
            issues.append(f"item count imbalance (L={il}, R={ir})")
        lr_pairs.append(
            {
                "left": f"#{tl['idx']} {tl['name']} (pan={tl['pan']:+.2f}, {tl['vol_db']:+.1f}dB)",
                "right": f"#{tr['idx']} {tr['name']} (pan={tr['pan']:+.2f}, {tr['vol_db']:+.1f}dB)",
                "parent": tmap[tl["parent_idx"]]["path"] if tl["parent_idx"] in tmap else "TOP",
                "issues": issues,
            }
        )

    unpaired_panned = [
        {
            "track_idx": tidx,
            "track": tmap[tidx]["path"],
            "pan": round(tmap[tidx]["pan"], 2),
            "vol_db": tmap[tidx]["vol_db"],
            "items": len(items_by_track[tidx]),
        }
        for tidx in sorted(active_set)
        if tidx not in paired_ids and abs(tmap[tidx]["pan"]) >= 0.25 and items_by_track.get(tidx)
    ]
    return {
        "scope": scope,
        "panmode": meta.get("panmode", ""),
        "panlaw": meta.get("panlaw", ""),
        "mono_collapse_risks": mono_risks,
        "narrowed_width_tracks": narrowed_tracks,
        "width_envelopes": width_envs,
        "low_end_mono_flags": low_end_mono_flags,
        "lr_pairs_total": len(lr_pairs),
        "lr_pairs_with_asymmetry": [p for p in lr_pairs if p["issues"]],
        "unpaired_panned_tracks": unpaired_panned,
    }


def _safety_tier(song_count: int, policy: ProtectionPolicy | None = None) -> str:
    album_thr = policy.blast_radius_album_wide_threshold if policy else 10
    multi_thr = policy.blast_radius_multi_song_threshold if policy else 3
    if song_count >= album_thr:
        return "ALBUM-WIDE"
    if song_count >= multi_thr:
        return "MULTI-SONG"
    if song_count >= 1:
        return "SONG-EXCLUSIVE"
    return "UNUSED"


def analyze_album_matrix(
    idx: RppIndex,
    blast_track: str | None = None,
    *,
    policy: ProtectionPolicy | None = None,
) -> dict[str, Any]:
    """Build cross-song shared-bus safety matrix plus optional track blast-radius lookup."""
    songs = idx.get_regions(songs_only=True)
    tmap = idx.get_track_map()
    fx_counts = Counter(f["track_idx"] for f in idx.get_fx(active_only=True))

    song_active_sets: dict[str, set[int]] = {}
    track_songs: dict[int, list[str]] = defaultdict(list)
    track_direct_songs: dict[int, list[str]] = defaultdict(list)
    for s in songs:
        sname = s["name"]
        aset, items_by_t, _ = active_track_closure(idx, s["start_s"], s["end_s"])
        song_active_sets[sname] = aset
        for tidx in aset:
            track_songs[tidx].append(sname)
        for tidx in items_by_t:
            track_direct_songs[tidx].append(sname)

    blast_results = None
    if blast_track:
        ql = blast_track.strip().lower()
        if ql in ("master", "0"):
            matched_ids = [0]
        elif ql.startswith("#") and ql[1:].isdigit() and int(ql[1:]) in tmap:
            matched_ids = [int(ql[1:])]
        elif ql.isdigit() and int(ql) in tmap:
            matched_ids = [int(ql)]
        else:
            matched_ids = [
                t["idx"]
                for t in tmap.values()
                if ql in t["path"].lower() and not t["effective_muted"]
            ]
        blast_results = []
        for tidx in matched_ids[:20]:
            aff = [s["name"] for s in songs] if tidx == 0 else track_songs.get(tidx, [])
            tpath = "MASTER" if tidx == 0 else tmap[tidx]["path"]
            tier = _safety_tier(len(aff), policy)
            advice = (
                "DANGER: Affects most/all of album — use region-scoped automation or clone bus before editing!"
                if tier == "ALBUM-WIDE"
                else (
                    "CAUTION: Shared across multiple songs — automate per region or verify all listed songs."
                    if tier == "MULTI-SONG"
                    else (
                        "SAFE: Exclusive to 1-2 songs — direct FX/fader edits have minimal blast radius."
                        if tier == "SONG-EXCLUSIVE"
                        else "UNUSED in all song regions."
                    )
                )
            )
            blast_results.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "safety_tier": tier,
                    "affected_song_count": len(aff),
                    "total_songs": len(songs),
                    "affected_songs": aff,
                    "direct_item_songs": track_direct_songs.get(tidx, []),
                    "active_fx_count": fx_counts.get(tidx, 0),
                    "advice": advice,
                }
            )

    tier_counts: Counter[str] = Counter()
    bus_rows: list[dict[str, Any]] = []
    for tidx, s_list in track_songs.items():
        t = tmap[tidx]
        tier = _safety_tier(len(s_list), policy)
        tier_counts[tier] += 1
        if (
            t["depth"] <= 2
            or t["isbus_type"] == 1
            or (len(s_list) >= 3 and fx_counts.get(tidx, 0) > 0)
        ):
            bus_rows.append(
                {
                    "idx": tidx,
                    "name": t["name"],
                    "path": t["path"],
                    "depth": t["depth"],
                    "song_count": len(s_list),
                    "direct_count": len(track_direct_songs.get(tidx, [])),
                    "safety_tier": tier,
                    "active_fx": fx_counts.get(tidx, 0),
                    "songs": s_list,
                }
            )

    bus_rows.sort(key=lambda x: (-x["song_count"], x["depth"], x["idx"]))
    interesting_cols = [
        b
        for b in bus_rows
        if b["active_fx"] > 0 and 3 <= b["song_count"] <= max(3, int(len(songs) * 0.8))
    ][:14]
    if len(interesting_cols) < 6:
        interesting_cols = [
            b for b in bus_rows if b["active_fx"] > 0 and 2 <= b["song_count"] < len(songs)
        ][:14]
    matrix_rows = [
        {
            "song": s["name"],
            "active_tracks": len(song_active_sets[s["name"]]),
            "flags": [
                1 if col["idx"] in song_active_sets[s["name"]] else 0 for col in interesting_cols
            ],
        }
        for s in songs
    ]
    return {
        "total_songs": len(songs),
        "tier_summary": dict(tier_counts),
        "album_wide_buses": [b for b in bus_rows if b["safety_tier"] == "ALBUM-WIDE"][:25],
        "multi_song_buses": [b for b in bus_rows if b["safety_tier"] == "MULTI-SONG"][:25],
        "song_exclusive_fx_tracks": [
            {
                "idx": tidx,
                "path": tmap[tidx]["path"],
                "songs": s_list,
                "active_fx": fx_counts.get(tidx, 0),
            }
            for tidx, s_list in sorted(track_songs.items())
            if _safety_tier(len(s_list), policy) == "SONG-EXCLUSIVE" and fx_counts.get(tidx, 0) >= 2
        ][:25],
        "matrix_columns": [
            {"idx": c["idx"], "name": c["name"], "song_count": c["song_count"]}
            for c in interesting_cols
        ],
        "matrix_rows": matrix_rows,
        "blast_radius": blast_results,
    }
