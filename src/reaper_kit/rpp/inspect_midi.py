"""Pure-stdlib MIDI CC/pitch-bend audit and drum MIDI analysis."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry
from .decoders_jsfx import decode_jsfx_named
from .indexer import RppIndex, read_envelope_points
from .midi import extract_midi_notes_from_item
from .routing import active_track_closure, eval_env_simple, fmt_mmss
from .schema import FxDict

# General MIDI standard drum note mapping.
GM_DRUM_MAP: dict[int, tuple[str, str]] = {
    35: ("Kick", "Acoustic Bass Drum"),
    36: ("Kick", "Bass Drum 1"),
    37: ("Snare", "Side Stick"),
    38: ("Snare", "Acoustic Snare"),
    39: ("Snare", "Hand Clap"),
    40: ("Snare", "Electric Snare"),
    41: ("Tom", "Low Floor Tom"),
    42: ("Hi-Hat", "Closed Hi-Hat"),
    43: ("Tom", "High Floor Tom"),
    44: ("Hi-Hat", "Pedal Hi-Hat"),
    45: ("Tom", "Low Tom"),
    46: ("Hi-Hat", "Open Hi-Hat"),
    47: ("Tom", "Low-Mid Tom"),
    48: ("Tom", "Hi-Mid Tom"),
    49: ("Crash", "Crash Cymbal 1"),
    50: ("Tom", "High Tom"),
    51: ("Ride", "Ride Cymbal 1"),
    52: ("Crash", "Chinese Cymbal"),
    53: ("Ride", "Ride Bell"),
    54: ("Perc", "Tambourine"),
    55: ("Crash", "Splash Cymbal"),
    56: ("Perc", "Cowbell"),
    57: ("Crash", "Crash Cymbal 2"),
    58: ("Perc", "Vibraslap"),
    59: ("Ride", "Ride Cymbal 2"),
}


def _extract_midi_expr_from_item(
    rpp_path: str | Path, byte_start: int, byte_end: int
) -> dict[str, Any]:
    """Read active-take non-note expressive MIDI events (pitch bend, non-zero CC, aftertouch, progchg)."""
    with open(rpp_path, "rb") as f:
        f.seek(byte_start)
        chunk = f.read(byte_end - byte_start).decode("latin-1", errors="ignore")
    takes: list[list[str]] = [[]]
    active_take = 0
    for ln in chunk.splitlines():
        s = ln.strip()
        if s == "TAKE" or s.startswith("TAKE "):
            takes.append([])
            if "SEL" in s.split():
                active_take = len(takes) - 1
        else:
            takes[-1].append(s)
    target = takes[active_take] if active_take < len(takes) else takes[0]
    in_midi = False
    pb_vals: list[int] = []
    cc_nonzero: Counter[int] = Counter()
    cc_zero_resets: Counter[int] = Counter()
    other_cnt = 0
    for s in target:
        if s.startswith("<SOURCE MIDI"):
            in_midi = True
            continue
        if not in_midi:
            continue
        if s == ">":
            break
        if s.startswith(("E ", "e ")):
            parts = s.split()
            if len(parts) < 5:
                continue
            try:
                st, b1, b2 = int(parts[2], 16), int(parts[3], 16), int(parts[4], 16)
            except ValueError:
                continue
            hi = st & 0xF0
            if hi == 0xE0:
                pb_vals.append(((b2 << 7) | b1) - 8192)
            elif hi == 0xB0 and b1 != 123:
                (cc_zero_resets if b2 == 0 else cc_nonzero)[b1] += 1
            elif hi in (0xA0, 0xC0, 0xD0):
                other_cnt += 1
    return {
        "pb": pb_vals,
        "cc_nonzero": cc_nonzero,
        "cc_zero_resets": cc_zero_resets,
        "other": other_cnt,
    }


def analyze_midi_cc(
    idx: RppIndex,
    song_query: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Audit expressive MIDI pitch bend (with optional codec range scaling) and non-zero CC."""
    tmap = idx.get_track_map()
    songs = idx.get_regions(songs_only=True)
    if song_query:
        song = idx.find_song(song_query)
        st, en, scope = song["start_s"], song["end_s"], f"Song: {song['name']}"
    else:
        st, en, scope = 0.0, 1e9, "Full Album"

    items = [
        it
        for it in idx.get_items_in_range(st, en, unmuted_only=True)
        if it["active_type"] == "MIDI" and not tmap[it["track_idx"]]["effective_muted"]
    ]
    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        fx_by_track[f["track_idx"]].append(f)

    def _song_for_pos(p: float) -> str:
        return next((s["name"] for s in songs if s["start_s"] <= p <= s["end_s"]), "(outside song)")

    by_track: dict[int, dict[str, Any]] = {}
    total_cc_nz: Counter[int] = Counter()
    total_cc_zero: Counter[int] = Counter()
    for it in items:
        tidx = it["track_idx"]
        ex = _extract_midi_expr_from_item(idx.rpp_path, it["byte_start"], it["byte_end"])
        total_cc_nz.update(ex["cc_nonzero"])
        total_cc_zero.update(ex["cc_zero_resets"])
        nz_pb = [v for v in ex["pb"] if v != 0]
        if nz_pb or ex["cc_nonzero"] or ex["other"]:
            rec = by_track.setdefault(
                tidx,
                {
                    "track_idx": tidx,
                    "track": tmap[tidx]["path"],
                    "pb_total": 0,
                    "pb_nonzero": 0,
                    "pb_min": 0,
                    "pb_max": 0,
                    "cc_nonzero": Counter(),
                    "songs": set(),
                },
            )
            rec["pb_total"] += len(ex["pb"])
            rec["pb_nonzero"] += len(nz_pb)
            if nz_pb:
                rec["pb_min"] = min(rec["pb_min"], min(nz_pb))
                rec["pb_max"] = max(rec["pb_max"], max(nz_pb))
            rec["cc_nonzero"].update(ex["cc_nonzero"])
            rec["songs"].add(_song_for_pos(it["pos_s"]))

    track_rows: list[dict[str, Any]] = []
    pb_by_song: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for tidx, rec in sorted(by_track.items()):
        pb_up = pb_dn = 2
        inst_lbl = ""
        if codecs is not None:
            for f in fx_by_track.get(tidx, []):
                dec = codecs.decode(idx.rpp_path, f)
                if isinstance(dec, dict) and "pb_up_st" in dec:
                    pb_up = int(dec.get("pb_up_st", 2))
                    pb_dn = int(dec.get("pb_down_st", pb_up))
                    inst_lbl = f"{f['name']} (PB=+{pb_up}/-{pb_dn}st)"
                    break
        st_min = round(rec["pb_min"] / 8192.0 * pb_dn, 2)
        st_max = round(rec["pb_max"] / 8192.0 * pb_up, 2)
        slist = sorted(rec["songs"])
        if rec["pb_nonzero"] > 0:
            for sn in slist:
                pb_by_song[sn].append((tidx, tmap[tidx]["name"], pb_up))
        track_rows.append(
            {
                "track_idx": tidx,
                "track": rec["track"],
                "instrument": inst_lbl or "(MIDI)",
                "songs": slist,
                "pb_nonzero": rec["pb_nonzero"],
                "pb_total": rec["pb_total"],
                "pb_st_range": f"{st_min:+.2f}..{st_max:+.2f} st",
                "pb_up_st": pb_up,
                "cc_nonzero": dict(rec["cc_nonzero"]),
            }
        )

    pb_mismatches = [
        {"song": sn, "tracks": [f"#{ti} {nm} (PB=±{r}st)" for ti, nm, r in entries]}
        for sn, entries in sorted(pb_by_song.items())
        if len({r for _, _, r in entries}) > 1
    ]
    return {
        "scope": scope,
        "midi_items_scanned": len(items),
        "nonzero_cc_totals": dict(total_cc_nz),
        "noop_zero_cc_resets": dict(total_cc_zero),
        "expressive_tracks": track_rows,
        "pb_range_mismatches": pb_mismatches,
    }


def _piece_group(piece: str) -> str:
    u = piece.upper()
    for tok, grp in (
        ("KICK", "Kick"),
        ("SNARE", "Snare"),
        ("TOM", "Tom"),
        ("HIHAT", "Hi-Hat"),
        ("HH", "Hi-Hat"),
        ("RIDE", "Ride"),
        ("CRASH", "Crash/Cym"),
        ("CHINA", "Crash/Cym"),
        ("SPLASH", "Crash/Cym"),
        ("BELL", "Bell/Perc"),
    ):
        if tok in u:
            return grp
    return piece.title()


def analyze_midi_drums(
    idx: RppIndex,
    song_query: str,
    *,
    drum_map: dict[int, tuple[str, str]] | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Decode MIDI drum note events, velocities (incl. volscale JSFX), and section density."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    active_set, items_by_track, _ = active_track_closure(idx, st, en)

    fx_all = idx.get_fx(active_only=True)
    drum_synth_tracks = {
        f["track_idx"]
        for f in fx_all
        if any(k in f["name"].lower() for k in ("drum", "sampler", "perc", "kit"))
    }
    midi_feeder_tracks = {
        s["src_idx"]
        for s in idx.get_sends()
        if not s["muted"] and s["dst_idx"] in drum_synth_tracks
    }

    drum_midi_tracks = []
    for tidx in sorted(active_set):
        t = tmap[tidx]
        its = [i for i in items_by_track.get(tidx, []) if i["active_type"] == "MIDI"]
        if not its:
            continue
        pl = t["path"].lower()
        if (
            any(k in pl for k in ("drum", "tom", "snare", "kick", "perc"))
            or tidx in drum_synth_tracks
            or tidx in midi_feeder_tracks
        ):
            drum_midi_tracks.append((tidx, t, its))

    meta = idx.get_meta()
    base_bpm = float(meta.get("tempo", "120 4 4").split()[0])
    tpts = [(tp["pos_s"], tp["bpm"]) for tp in idx.get_tempo_points()]

    all_notes: list[dict[str, Any]] = []
    track_summaries: list[dict[str, Any]] = []
    for tidx, t, its in drum_midi_tracks:
        t_cnt = 0
        for it in its:
            for n in extract_midi_notes_from_item(
                idx.rpp_path,
                it["byte_start"],
                it["byte_end"],
                it["pos_s"],
                it["len_s"],
                bpm_fallback=base_bpm,
                tempo_pts=tpts,
            ):
                if st - 0.1 <= n["time_s"] <= en + 0.1:
                    n["rel_s"] = n["time_s"] - st
                    n["track_idx"] = tidx
                    all_notes.append(n)
                    t_cnt += 1
        if t_cnt > 0:
            track_summaries.append({"idx": tidx, "path": t["path"], "note_count": t_cnt})

    drum_note_map: dict[int, tuple[str, str]] = dict(
        drum_map if drum_map is not None else GM_DRUM_MAP
    )
    drum_sampler_name = "Custom drum map" if drum_map is not None else "GM (default)"
    if codecs is not None:
        for f in fx_all:
            if f["track_idx"] in drum_synth_tracks:
                dec = codecs.decode(idx.rpp_path, f)
                if isinstance(dec, dict) and dec.get("keymap"):
                    drum_sampler_name = f"{f['name']} ({dec.get('articulation_count', len(dec['keymap']))} articulations)"
                    drum_note_map = {}
                    for note_num, info in dec.get("alt_keymap", {}).items():
                        drum_note_map[int(note_num)] = (
                            _piece_group(info["piece"]),
                            f"{info['piece']} {info['articulation']} (alt)",
                        )
                    for note_num, info in dec["keymap"].items():
                        drum_note_map[int(note_num)] = (
                            _piece_group(info["piece"]),
                            f"{info['piece']} {info['articulation']}",
                        )
                    break

    note_transposes: dict[int, int] = {}
    for f in fx_all:
        if (
            f["track_idx"] in drum_synth_tracks
            and f["plugin_type"] == "JS"
            and "midi_transpose" in (f["js_path"] or f["name"]).lower()
        ):
            js_p = decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"]).get("params", {})
            semi = js_p.get("Transpose Semitones", js_p.get("Transpose (semitones)"))
            lo, hi = (
                js_p.get("Lowest Key (MIDI Note #)", 0),
                js_p.get("Highest Key (MIDI Note #)", 127),
            )
            if (
                isinstance(semi, (int, float))
                and isinstance(lo, (int, float))
                and isinstance(hi, (int, float))
                and semi != 0
            ):
                for nn in range(int(lo), int(hi) + 1):
                    note_transposes[nn] = int(semi)

    volscale_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    volscale_fxs = [
        f
        for f in fx_all
        if f["plugin_type"] == "JS" and "volscale" in (f["js_path"] or f["name"]).lower()
    ]
    if volscale_fxs:
        vs_ids = {f["id"] for f in volscale_fxs}
        vs_envs = {
            (e["fx_id"], e["param_idx"]): read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )
            for e in idx.get_all_envelopes(active_only=True)
            if e["fx_id"] in vs_ids and e["param_idx"] in ("1", "2")
        }
        for f in volscale_fxs:
            js_p = decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"]).get("params", {})
            sc, off = js_p.get("Scale Factor", 1.0), js_p.get("Volume Offset", 0.0)
            volscale_by_track[f["track_idx"]].append(
                {
                    "track_idx": f["track_idx"],
                    "static_scale": float(sc) if isinstance(sc, (int, float)) else 1.0,
                    "static_offset": float(off) if isinstance(off, (int, float)) else 0.0,
                    "scale_pts": vs_envs.get((f["id"], "1"), []),
                    "offset_pts": vs_envs.get((f["id"], "2"), []),
                }
            )

    def _vs_chain(tidx: int) -> list[dict[str, Any]]:
        chain: list[dict[str, Any]] = []
        cur, seen = tidx, set()
        while cur > 0 and cur not in seen:
            seen.add(cur)
            chain.extend(volscale_by_track.get(cur, []))
            t = tmap.get(cur)
            if not t or not t["mainsend"] or t["parent_idx"] <= 0:
                break
            cur = t["parent_idx"]
        return chain

    by_piece: dict[str, list[int]] = defaultdict(list)
    by_piece_raw: dict[str, list[int]] = defaultdict(list)
    by_note: Counter[int] = Counter()
    vs_stats: dict[int, list[float]] = defaultdict(list)
    for n in all_notes:
        eff_note = n["note"] + note_transposes.get(n["note"], 0)
        by_note[eff_note] += 1
        piece, _ = drum_note_map.get(eff_note, (f"Note_{eff_note}", f"MIDI {eff_note}"))
        raw_vel = eff_vel = n["vel"]
        for vp in _vs_chain(n["track_idx"]):
            sc = (
                eval_env_simple(vp["scale_pts"], n["time_s"])
                if vp["scale_pts"]
                else vp["static_scale"]
            )
            off = (
                eval_env_simple(vp["offset_pts"], n["time_s"])
                if vp["offset_pts"]
                else vp["static_offset"]
            )
            eff_vel = max(1, min(127, math.floor(eff_vel * sc) + round(off)))
            vs_stats[vp["track_idx"]].append(sc)
        by_piece[piece].append(eff_vel)
        by_piece_raw[piece].append(raw_vel)

    piece_stats = []
    for piece, vels in sorted(by_piece.items(), key=lambda kv: -len(kv[1])):
        mean_v = sum(vels) / len(vels)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vels) / len(vels))
        raw_mean = sum(by_piece_raw[piece]) / len(by_piece_raw[piece])
        row: dict[str, Any] = {
            "piece": piece,
            "hits": len(vels),
            "vel_mean": round(mean_v, 1),
            "vel_std": round(std_v, 1),
            "vel_min": min(vels),
            "vel_max": max(vels),
            "unique_vels": len(set(vels)),
            "robotic_flag": len(vels) >= 30 and std_v < 4.0,
        }
        if abs(raw_mean - mean_v) >= 0.5:
            row["raw_vel_mean"] = round(raw_mean, 1)
        piece_stats.append(row)

    dur = song["duration_s"]
    nbuckets = max(1, math.ceil(dur / 10.0))
    density_10s = [0] * nbuckets
    sec_bins = [0] * max(1, math.ceil(dur) + 2)
    for n in all_notes:
        density_10s[min(nbuckets - 1, max(0, int(n["rel_s"] // 10.0)))] += 1
        sec_bins[min(len(sec_bins) - 1, max(0, int(n["rel_s"])))] += 1
    drops: list[dict[str, Any]] = []
    for s in range(4, len(sec_bins) - 2):
        if (
            sum(sec_bins[s - 4 : s]) <= 2
            and (b := sum(sec_bins[s : s + 2])) >= 6
            and (not drops or (s - drops[-1]["rel_s"]) >= 8)
        ):
            drops.append({"rel_s": s, "song_mmss": fmt_mmss(s), "hits_2s": b})

    return {
        "song": song["name"],
        "duration_mmss": fmt_mmss(dur),
        "drum_sampler": drum_sampler_name,
        "volscale_applied": [
            {
                "track_idx": ti,
                "track": tmap[ti]["path"] if ti in tmap else f"#{ti}",
                "hits_scaled": len(sc),
                "scale_mean": round(sum(sc) / len(sc), 3),
                "scale_min": round(min(sc), 3),
                "scale_max": round(max(sc), 3),
            }
            for ti, sc in sorted(vs_stats.items())
        ],
        "drum_midi_tracks": track_summaries,
        "total_drum_hits": len(all_notes),
        "piece_stats": piece_stats,
        "top_midi_notes": [
            {
                "midi": note,
                "label": drum_note_map.get(note, ("Other", f"MIDI {note}"))[1],
                "hits": cnt,
            }
            for note, cnt in by_note.most_common(14)
        ],
        "detected_drum_drops": drops,
        "density_10s_peak": max(density_10s) if density_10s else 0,
    }


__all__ = ["GM_DRUM_MAP", "analyze_midi_cc", "analyze_midi_drums"]
