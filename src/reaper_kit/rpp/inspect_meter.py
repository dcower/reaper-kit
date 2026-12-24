"""Pure-stdlib meter, tempo, and drum-grid groove roadmap analyzer."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..config import ChunkCodecRegistry
from .indexer import RppIndex
from .midi import extract_midi_notes_from_item
from .routing import active_track_closure, fmt_mmss


def _decode_metronome_grouping(pat: str) -> str:
    if not pat:
        return ""

    def _split_accents(p: str, triggers: tuple[str, ...]) -> list[int]:
        out, cur = [], 0
        for ch in p:
            if ch in triggers:
                if cur:
                    out.append(cur)
                cur = 1
            else:
                cur += 1
        if cur:
            out.append(cur)
        return out

    ag = _split_accents(pat, ("A",))
    if "." in pat:
        groups = _split_accents(pat, ("A", "B"))
        g_str, a_str = "+".join(map(str, groups)), "+".join(map(str, ag))
        return g_str + (f" [A:{a_str}]" if len(ag) > 1 and ag != groups else "")
    return f"straight ({len(pat)})" if len(ag) == 1 else "+".join(map(str, ag))


def _musical_meter_equiv(num: int, den: int, bpm: float) -> str:
    if den == 12:
        eq_bpm = round(bpm * 1.5, 1)
        note = f"{num}/8 @{eq_bpm:g}bpm"
        return note + (f" (or {num // 3}/4 trip @{bpm:g})" if num % 3 == 0 else "")
    if den == 8 and num == 8:
        return f"4/4 @{bpm:g}bpm"
    return f"{num}/{den} @{bpm:g}bpm"


def analyze_meter(
    idx: RppIndex,
    song_query: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Decode TEMPOENVEX meters, metronome groupings, bar counts, and drum groove alignment."""
    tmap = idx.get_track_map()
    all_tpts = [tp for tp in idx.get_tempo_points() if tp.get("is_ts_change")]
    songs = [idx.find_song(song_query)] if song_query else idx.get_regions(songs_only=True)

    kmap: dict[int, str] = {
        36: "KICK",
        35: "KICK",
        38: "SNARE",
        40: "SNARE",
        39: "SNARE",
        37: "SNARE",
    }
    if codecs is not None:
        for f in idx.get_fx(active_only=True):
            dec = codecs.decode(idx.rpp_path, f)
            if isinstance(dec, dict) and dec.get("keymap"):
                kmap = {int(k): v["piece"] for k, v in dec.get("alt_keymap", {}).items()}
                kmap.update({int(k): v["piece"] for k, v in dec["keymap"].items()})
                break

    song_reports = []
    for s in songs:
        st, en = s["start_s"], s["end_s"]
        prev = [p for p in all_tpts if p["pos_s"] <= st + 0.05]
        inside = [p for p in all_tpts if st + 0.05 < p["pos_s"] < en - 0.05]
        init = (
            prev[-1]
            if prev
            else {
                "pos_s": 0.0,
                "bpm": 120.0,
                "timesig_num": 4,
                "timesig_den": 4,
                "flags": 0,
                "metronome_pattern": "",
            }
        )
        boundaries = [(st, init)] + [(p["pos_s"], p) for p in inside]
        sections_raw = [
            (bs, boundaries[bi + 1][0] if bi + 1 < len(boundaries) else en, tp)
            for bi, (bs, tp) in enumerate(boundaries)
        ]

        _aset, items_by_t, _ = active_track_closure(idx, st, en)
        drum_notes: list[dict[str, Any]] = []
        for tidx, its in items_by_t.items():
            if "drum" in tmap[tidx]["path"].lower():
                for it in its:
                    if it["active_type"] == "MIDI":
                        drum_notes.extend(
                            n
                            for n in extract_midi_notes_from_item(
                                idx.rpp_path,
                                it["byte_start"],
                                it["byte_end"],
                                it["pos_s"],
                                it["len_s"],
                                120.0,
                            )
                            if st - 0.02 <= n["time_s"] <= en + 0.02
                        )

        item_lens = Counter(
            round(it["len_s"], 3) for its in items_by_t.values() for it in its if it["len_s"] >= 0.5
        )
        sec_out = []
        for bs, be, tp in sections_raw:
            num, den, bpm = (
                int(str(tp["timesig_num"])),
                int(str(tp["timesig_den"])),
                float(str(tp["bpm"])),
            )
            pat, flags, origin = (
                str(tp.get("metronome_pattern", "")),
                int(str(tp.get("flags", 0))),
                float(str(tp["pos_s"])),
            )
            bar_s = (num / max(den, 1)) * 4.0 * (60.0 / max(bpm, 1.0))
            sub_s = (1.0 / max(den, 1)) * 4.0 * (60.0 / max(bpm, 1.0))
            sec_notes = [n for n in drum_notes if bs - 0.01 <= n["time_s"] < be - 0.01]
            best_grid = ks_pattern = ""
            if len(sec_notes) >= 16:
                grid_fit = {
                    glbl: round(
                        100.0
                        * sum(
                            1
                            for n in sec_notes
                            if min(
                                (n["time_s"] - origin) % gstep,
                                gstep - ((n["time_s"] - origin) % gstep),
                            )
                            < 0.012
                        )
                        / len(sec_notes),
                        1,
                    )
                    for glbl, gstep in (
                        ("1/8", 0.25),
                        ("1/12", 1.0 / 6.0),
                        ("1/16", 0.125),
                        ("1/24", 1.0 / 12.0),
                        ("1/32", 0.0625),
                    )
                }
                k_sl: Counter[int] = Counter()
                s_sl: Counter[int] = Counter()
                for n in sec_notes:
                    sl = round(((n["time_s"] - origin) % bar_s) / sub_s) % max(num, 1)
                    pc = kmap.get(n["note"], "")
                    if "KICK" in pc:
                        k_sl[sl] += 1
                    elif "SNARE" in pc:
                        s_sl[sl] += 1
                mk, ms = max(k_sl.values()) if k_sl else 1, max(s_sl.values()) if s_sl else 1
                ks_pattern = "".join(
                    "X"
                    if (k_sl[sl] >= max(3, 0.35 * mk) and s_sl[sl] >= max(3, 0.35 * ms))
                    else (
                        "K"
                        if k_sl[sl] >= max(3, 0.35 * mk)
                        else ("S" if s_sl[sl] >= max(3, 0.35 * ms) else ".")
                    )
                    for sl in range(min(num, 32))
                )
                best_grid = next((f"{k}({v}%)" for k, v in grid_fit.items() if v >= 88.0), "")
                if not best_grid:
                    bk, bv = max(grid_fit.items(), key=lambda kv: kv[1])
                    best_grid = f"{bk}({bv}%)"

            sec_out.append(
                {
                    "start_mmss": fmt_mmss(bs - st),
                    "end_mmss": fmt_mmss(be - st),
                    "meter": f"{num}/{den}",
                    "musical_equiv": _musical_meter_equiv(num, den, bpm),
                    "bar_s": round(bar_s, 3),
                    "bars": round((be - bs) / max(bar_s, 1e-6), 2),
                    "partial_bar_before": bool(flags & 4),
                    "custom_metronome": bool(flags & 8),
                    "metronome_pattern": pat,
                    "grouping": _decode_metronome_grouping(pat),
                    "drum_hits": len(sec_notes),
                    "best_drum_grid": best_grid,
                    "kick_snare_groove": ks_pattern,
                }
            )

        song_reports.append(
            {
                "region_num": s["region_num"],
                "song": s["name"],
                "duration_mmss": fmt_mmss(s["duration_s"]),
                "meter_changes": len(sections_raw) - 1,
                "top_item_lengths": [f"{length}s({c})" for length, c in item_lens.most_common(3)],
                "sections": sec_out,
            }
        )

    return {
        "project_bpm_values": sorted({round(tp["bpm"], 2) for tp in idx.get_tempo_points()}),
        "total_ts_markers": len(all_tpts),
        "songs": song_reports,
    }


__all__ = ["analyze_meter"]
