"""Pure-stdlib MIDI note extraction, tick-accurate unrolling/slicing, and drum-safe transpose."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .tokens import new_guid

logger = logging.getLogger(__name__)

DEFAULT_BPM = 120.0

# Generic unpitched drum/percussion track tokens where MIDI transposition is forbidden.
DRUM_TRACK_KEYWORDS: tuple[str, ...] = (
    "drum",
    "kick",
    "snare",
    "hat",
    "cymbal",
    "tom",
    "tabla",
    "perc",
    "kit",
    "velocity drums",
)

_MIDI_EVENT_RE = re.compile(rb"^([Ee][mM]?)\s+(\d+)\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)$")
_TAIL_META_PREFIXES = (
    b"CHASE_CC_TAKEOFFS",
    b"IGNTEMPO",
    b"SRCCOLOR",
    b"EVTFILTER",
    b"VELLANE",
    b"CFGEDITVIEW",
    b"KEYSNAP",
    b"TRACKSEL",
    b"CFGEDIT",
)


def is_drum_track(track_path: str) -> bool:
    """Return True if a track name/path looks like unpitched drums or percussion."""
    low = (track_path or "").lower()
    return any(tok in low for tok in DRUM_TRACK_KEYWORDS)


def safe_midi_transpose(track_path: str, transpose_st: int) -> int:
    """Return effective semitone transpose, blocking pitch shifts on drum/percussion tracks."""
    st = int(transpose_st)
    if st == 0 or is_drum_track(track_path):
        return 0
    return st


def parse_stretch_marker_shift(raw_line: bytes, shift_s: float) -> bytes:
    """Shift every stretch marker's item-local position left by `shift_s` (REAPER Split semantics)."""
    s = raw_line.lstrip(b" \t")
    indent = raw_line[: len(raw_line) - len(s)]
    eol = b"\r\n" if raw_line.endswith(b"\r\n") else b"\n"
    body = s.decode("ascii", errors="ignore").strip()
    if not body.startswith("SM "):
        return raw_line
    groups = body[3:].split(" + ")
    new_groups: list[str] = []
    for g in groups:
        toks = g.strip().split()
        if len(toks) >= 2:
            try:
                toks[0] = f"{float(toks[0]) - shift_s:.10g}"
            except ValueError:
                logger.debug("Skipping non-numeric stretch marker position: %r", toks[0])
        new_groups.append(" ".join(toks))
    return indent + ("SM " + " + ".join(new_groups)).encode("ascii") + eol


def extract_midi_notes_from_item(
    rpp_path: str | Path,
    byte_start: int,
    byte_end: int,
    item_pos_s: float,
    item_len_s: float,
    bpm_fallback: float = DEFAULT_BPM,
    tempo_pts: Sequence[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Decode Note-On events from the active MIDI take of an `<ITEM>` block."""
    with open(rpp_path, "rb") as f:
        f.seek(int(byte_start))
        chunk = f.read(max(0, int(byte_end) - int(byte_start))).decode("utf-8", errors="replace")

    lines = chunk.splitlines()
    takes: list[list[str]] = [[]]
    active_take = 0
    for ln in lines:
        s = ln.strip()
        if s == "TAKE" or s.startswith("TAKE "):
            takes.append([])
            if "SEL" in s.split():
                active_take = len(takes) - 1
        else:
            takes[-1].append(s)

    target_lines = takes[active_take] if active_take < len(takes) else takes[0]
    in_midi = False
    ppq = 960.0
    soffs = 0.0
    playrate = 1.0
    loop_enabled = True
    for s in lines:
        st_l = s.strip()
        if st_l.startswith("LOOP "):
            parts = st_l.split()
            if len(parts) >= 2:
                loop_enabled = parts[1] != "0"
            break
    for s in target_lines:
        if s.startswith("SOFFS "):
            parts = s.split()
            if len(parts) >= 2:
                try:
                    soffs = float(parts[1])
                except ValueError:
                    soffs = 0.0
        elif s.startswith("PLAYRATE "):
            parts = s.split()
            if len(parts) >= 2:
                try:
                    playrate = float(parts[1]) or 1.0
                except ValueError:
                    playrate = 1.0

    bpm = float(bpm_fallback)
    if tempo_pts:
        for tp_s, tp_bpm in tempo_pts:
            if tp_s <= item_pos_s + 1e-6:
                bpm = float(tp_bpm)
            else:
                break

    sec_per_tick = (60.0 / max(bpm, 1.0)) / ppq / playrate
    tick_acc = 0
    raw_notes: list[tuple[int, int, int, int]] = []
    for s in target_lines:
        if s.startswith("<SOURCE MIDI"):
            in_midi = True
            tick_acc = 0
            continue
        if in_midi:
            if s == ">":
                break
            if s.startswith("HASDATA "):
                parts = s.split()
                if len(parts) >= 3:
                    try:
                        ppq = float(parts[2])
                        sec_per_tick = (60.0 / max(bpm, 1.0)) / ppq / playrate
                    except ValueError:
                        ppq = 960.0
            elif s.startswith(("E ", "e ", "Em ", "em ", "X ", "x ", "Xm ", "xm ")):
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        tick_acc += int(parts[1])
                    except ValueError:
                        continue
                # Only emit unmuted channel events (E / e), never muted (Em / em) or SysEx (X / Xm).
                if s.startswith(("E ", "e ")) and len(parts) >= 5:
                    try:
                        status = int(parts[2], 16)
                        note = int(parts[3], 16)
                        vel = int(parts[4], 16)
                    except ValueError:
                        continue
                    if (status & 0xF0) == 0x90 and vel > 0:
                        raw_notes.append((tick_acc, note, vel, (status & 0x0F) + 1))

    src_dur_s = tick_acc * sec_per_tick
    notes: list[dict[str, Any]] = []
    if loop_enabled and src_dur_s > 0.05 and (src_dur_s < item_len_s + soffs - 0.02):
        start_k = math.floor(soffs / src_dur_s)
        end_k = math.ceil((soffs + item_len_s) / src_dur_s)
        for k in range(start_k, end_k + 1):
            base_s = k * src_dur_s - soffs
            for tk, note, vel, ch in raw_notes:
                rel_s = base_s + tk * sec_per_tick
                if -0.005 <= rel_s < item_len_s - 0.001:
                    notes.append(
                        {
                            "time_s": item_pos_s + max(0.0, rel_s),
                            "note": note,
                            "vel": vel,
                            "channel": ch,
                        }
                    )
    else:
        for tk, note, vel, ch in raw_notes:
            rel_s = tk * sec_per_tick - soffs
            if -0.05 <= rel_s <= item_len_s + 0.05:
                notes.append(
                    {
                        "time_s": item_pos_s + max(0.0, rel_s),
                        "note": note,
                        "vel": vel,
                        "channel": ch,
                    }
                )
    return notes


def slice_midi_source_lines(
    src_lines: Sequence[bytes],
    *,
    soffs_sec: float = 0.0,
    soffs_qn: float | None = None,
    playrate: float = 1.0,
    loop_flag: bool = False,
    trim_left_s: float = 0.0,
    new_len_s: float = 0.0,
    transpose_st: int = 0,
    allow_transpose: bool = False,
    bpm: float = DEFAULT_BPM,
    eol: bytes = b"\r\n",
    humanize_pull_ticks: int = 40,
) -> list[bytes]:
    """Unroll, slice, optionally transpose, and re-emit a clean `<SOURCE MIDI ...>` block.

    Guarantees:
      - Zero timing drift at the given `bpm` (default 120 BPM, 960 PPQ = 1920 ticks/s)
      - Proper handling of LOOP 1, non-zero SOFFS, PLAYRATE, and muted Em/em events
      - Pulls humanized Beat-1 notes within `humanize_pull_ticks` before `win_start` to tick 0
      - Closes every sounding note before item end (zero hanging notes)
      - Emits fresh POOLEDEVTS and GUID identifiers
    """
    ppq = 960
    header_indent = b"        "
    ev_indent = b"          "
    tail_meta_lines: list[bytes] = []
    hasdata_line: bytes | None = None
    ccinterp_line: bytes | None = None

    raw_events: list[tuple[int, list[int]]] = []
    cur_tick = 0
    n = len(src_lines)
    if n > 0:
        header_indent = src_lines[0][: len(src_lines[0]) - len(src_lines[0].lstrip(b" \t"))]
        ev_indent = header_indent + b"  "

    in_x_block = False
    for i, ln in enumerate(src_lines):
        if i == 0 or i == n - 1:
            continue
        s = ln.strip()
        if in_x_block:
            if s == b">":
                in_x_block = False
            continue
        if s.startswith(b"<X "):
            parts = s.decode("ascii", errors="ignore").split()
            if len(parts) >= 2:
                try:
                    cur_tick += int(parts[1])
                except ValueError:
                    cur_tick += 0
            in_x_block = True
            continue
        if s.startswith(b"HASDATA "):
            hasdata_line = ln
            parts = s.decode("ascii", errors="ignore").split()
            if len(parts) >= 3:
                try:
                    ppq = int(parts[2])
                except ValueError:
                    ppq = 960
            continue
        if s.startswith(b"CCINTERP "):
            ccinterp_line = ln
            continue
        if s.startswith((b"POOLEDEVTS ", b"GUID ")):
            continue
        m = _MIDI_EVENT_RE.match(s)
        if m:
            tag = m.group(1).decode("ascii")
            cur_tick += int(m.group(2))
            if "m" not in tag.lower():
                raw_events.append((cur_tick, [int(h, 16) for h in m.group(3).split()]))
            continue
        if s.startswith(_TAIL_META_PREFIXES):
            tail_meta_lines.append(ln)

    src_total_ticks = cur_tick
    qn_per_sec = max(float(bpm), 1.0) / 60.0
    eff_rate = playrate if abs(playrate) > 1e-6 else 1.0
    ticks_per_sec = ppq * qn_per_sec * eff_rate
    out_ticks_per_sec = ppq * qn_per_sec

    eff_soffs_qn = soffs_qn if soffs_qn is not None else (soffs_sec * qn_per_sec)
    soffs_ticks = round(eff_soffs_qn * ppq)
    win_start_t = soffs_ticks + round(trim_left_s * ticks_per_sec)
    win_end_t = win_start_t + round(new_len_s * ticks_per_sec)
    out_total_ticks = max(1, round(new_len_s * out_ticks_per_sec))

    musical_events = [
        (tk, bv)
        for tk, bv in raw_events
        if not (len(bv) >= 3 and (bv[0] & 0xF0) == 0xB0 and bv[1] == 0x7B and bv[2] == 0x00)
    ]

    open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    cycle_notes: list[tuple[int, int, int, int, int]] = []
    cycle_other: list[tuple[int, list[int]]] = []
    for tk, bv in musical_events:
        if not bv:
            continue
        hi = bv[0] & 0xF0
        ch = bv[0] & 0x0F
        if hi == 0x90 and len(bv) >= 3 and bv[2] > 0:
            open_notes.setdefault((ch, bv[1]), []).append((tk, bv[2]))
        elif (hi == 0x80 and len(bv) >= 2) or (hi == 0x90 and len(bv) >= 3 and bv[2] == 0):
            stack = open_notes.get((ch, bv[1]))
            if stack:
                t_on, vel = stack.pop(0)
                cycle_notes.append((t_on, max(t_on + 1, tk), ch, bv[1], vel))
        else:
            cycle_other.append((tk, bv))

    end_fallback = max(src_total_ticks, (musical_events[-1][0] + 120) if musical_events else 120)
    for (ch, pitch), stack in open_notes.items():
        for t_on, vel in stack:
            cycle_notes.append((t_on, max(t_on + 1, end_fallback), ch, pitch, vel))

    if loop_flag and src_total_ticks > 0:
        k_min = max(0, math.floor((win_start_t - humanize_pull_ticks) / src_total_ticks))
        k_max = max(k_min, math.floor(win_end_t / src_total_ticks))
    else:
        k_min, k_max = 0, 0

    def _map_tick(src_t: int) -> int:
        return max(0, min(out_total_ticks, round((src_t - win_start_t) / eff_rate)))

    eff_transpose = int(transpose_st) if (allow_transpose and transpose_st != 0) else 0
    out_events: list[tuple[int, int, list[int]]] = []
    pre_cc: dict[tuple[int, int], int] = {}
    pre_pb: dict[int, tuple[int, int]] = {}
    sustain_held_channels: set[int] = set()

    for k in range(k_min, k_max + 1):
        off_t = k * src_total_ticks
        for t_on, t_off, ch, pitch, vel in cycle_notes:
            a_on = t_on + off_t
            a_off = t_off + off_t
            if (
                a_off <= win_start_t
                or a_on >= win_end_t
                or a_on < win_start_t - humanize_pull_ticks
            ):
                continue
            clipped_on = max(win_start_t, a_on)
            clipped_off = min(win_end_t - 1, a_off)
            if clipped_off <= clipped_on:
                clipped_off = min(win_end_t, clipped_on + 20)
            new_pitch = max(0, min(127, pitch + eff_transpose)) if eff_transpose else pitch
            out_on = _map_tick(clipped_on)
            out_off = min(out_total_ticks, max(out_on + 1, _map_tick(clipped_off)))
            if out_on >= out_total_ticks:
                continue
            out_events.append((out_on, 2, [0x90 | ch, new_pitch, vel]))
            out_events.append((out_off, 0, [0x80 | ch, new_pitch, 0x00]))

        for tk, bv in cycle_other:
            a_tk = tk + off_t
            hi = bv[0] & 0xF0
            ch = bv[0] & 0x0F
            if a_tk < win_start_t:
                if hi == 0xB0 and len(bv) >= 3:
                    pre_cc[(ch, bv[1])] = bv[2]
                elif hi == 0xE0 and len(bv) >= 3:
                    pre_pb[ch] = (bv[1], bv[2])
                continue
            if a_tk >= win_end_t:
                continue
            bv_out = list(bv)
            if eff_transpose and hi == 0xA0 and len(bv_out) >= 2:
                bv_out[1] = max(0, min(127, bv_out[1] + eff_transpose))
            if hi == 0xB0 and len(bv_out) >= 3 and bv_out[1] == 64:
                if bv_out[2] >= 64:
                    sustain_held_channels.add(ch)
                else:
                    sustain_held_channels.discard(ch)
            out_events.append((_map_tick(a_tk), 1, bv_out))

    for (ch, cc), val in sorted(pre_cc.items()):
        if cc == 64:
            if val >= 64:
                sustain_held_channels.add(ch)
                out_events.append((0, 1, [0xB0 | ch, 64, val]))
        else:
            out_events.append((0, 1, [0xB0 | ch, cc, val]))
    for ch, (lo, hi_b) in sorted(pre_pb.items()):
        out_events.append((0, 1, [0xE0 | ch, lo, hi_b]))
    out_events.extend(
        (out_total_ticks, 0, [0xB0 | ch, 64, 0]) for ch in sorted(sustain_held_channels)
    )

    out_events.sort(key=lambda x: (x[0], x[1]))

    res: list[bytes] = [header_indent + b"<SOURCE MIDI" + eol]
    res.append(
        hasdata_line if hasdata_line else (ev_indent + f"HASDATA 1 {ppq} QN".encode("ascii") + eol)
    )
    if ccinterp_line:
        res.append(ccinterp_line)
    res.append(ev_indent + f"POOLEDEVTS {new_guid()}".encode("ascii") + eol)

    prev_t = 0
    for tk, _prio, bv in out_events:
        dt = max(0, tk - prev_t)
        hex_str = " ".join(f"{b:02x}" for b in bv)
        res.append(ev_indent + f"E {dt} {hex_str}".encode("ascii") + eol)
        prev_t = tk

    rem_t = max(0, out_total_ticks - prev_t)
    res.append(ev_indent + f"E {rem_t} b0 7b 00".encode("ascii") + eol)
    res.append(ev_indent + f"GUID {new_guid()}".encode("ascii") + eol)
    res.extend(tail_meta_lines)
    res.append(header_indent + b">" + eol)
    return res


def _slice_midi_source_lines(
    src_lines: Sequence[bytes],
    soffs_sec: float,
    soffs_qn: float | None,
    playrate: float,
    loop_flag: bool,
    trim_left_s: float,
    new_len_s: float,
    transpose_st: int,
    allow_transpose: bool,
    eol: bytes,
    bpm: float = DEFAULT_BPM,
) -> list[bytes]:
    """Legacy positional wrapper around `slice_midi_source_lines`."""
    return slice_midi_source_lines(
        src_lines,
        soffs_sec=soffs_sec,
        soffs_qn=soffs_qn,
        playrate=playrate,
        loop_flag=loop_flag,
        trim_left_s=trim_left_s,
        new_len_s=new_len_s,
        transpose_st=transpose_st,
        allow_transpose=allow_transpose,
        bpm=bpm,
        eol=eol,
    )


_parse_sm_shift = parse_stretch_marker_shift

__all__ = [
    "DEFAULT_BPM",
    "DRUM_TRACK_KEYWORDS",
    "_parse_sm_shift",
    "_slice_midi_source_lines",
    "extract_midi_notes_from_item",
    "is_drum_track",
    "parse_stretch_marker_shift",
    "safe_midi_transpose",
    "slice_midi_source_lines",
]
