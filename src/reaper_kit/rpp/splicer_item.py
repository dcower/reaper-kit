"""Pure-stdlib <ITEM> block cloning, trimming, fade formatting, and take slicing."""

from __future__ import annotations

from .midi import parse_stretch_marker_shift, slice_midi_source_lines
from .tokens import new_guid

PROJECT_BPM = 120.0

_ITEM_HEADER_PREFIXES = (
    b"POSITION ",
    b"SNAPOFFS ",
    b"LENGTH ",
    b"LOOP ",
    b"ALLTAKES ",
    b"FADEIN ",
    b"FADEOUT ",
    b"MUTE ",
    b"SEL ",
    b"IGUID ",
    b"IID ",
    b"LOCK ",
    b"GROUP ",
    b"C_BEATATTACHMODE",
    b"NOTES",
    b"<NOTES",
    b"RESOURCEFN",
)


def _split_item_blocks(lines: list[bytes]) -> tuple[list[bytes], list[list[bytes]], int]:
    """Split <ITEM> inner lines into (header_lines, takes_list, active_take_idx)."""
    item_header: list[bytes] = []
    takes: list[list[bytes]] = []
    cur_take: list[bytes] = []
    active_take_idx, in_takes, depth = 0, False, 0
    for ln in lines[1:-1]:
        s = ln.strip()
        if depth == 0:
            if s == b"TAKE" or s.startswith(b"TAKE "):
                if in_takes:
                    takes.append(cur_take)
                in_takes, cur_take = True, []
                if b"SEL" in s.split():
                    active_take_idx = len(takes)
                continue
            if not in_takes and s.startswith(_ITEM_HEADER_PREFIXES):
                item_header.append(ln)
            else:
                if not in_takes:
                    in_takes, cur_take = True, [ln]
                else:
                    cur_take.append(ln)
            if s.startswith(b"<"):
                depth += 1
        else:
            (cur_take if in_takes else item_header).append(ln)
            depth = depth + 1 if s.startswith(b"<") else (max(0, depth - 1) if s == b">" else depth)
    if in_takes and cur_take:
        takes.append(cur_take)
    return item_header, takes, (0 if active_take_idx >= len(takes) else active_take_idx)


def _format_fade_line(
    raw_stripped: bytes, tag: str, min_fade: float, new_len: float, body_indent: bytes, eol: bytes
) -> bytes:
    parts = raw_stripped.decode("ascii", errors="ignore").strip().split()
    cur_f = float(parts[2]) if len(parts) >= 3 else 0.0
    new_f = min(max(cur_f, min_fade), new_len * 0.25)
    if len(parts) >= 3:
        parts[2] = f"{new_f:.6g}"
        return body_indent + (" ".join(parts)).encode("ascii") + eol
    return body_indent + f"{tag} 1 {new_f:.6g} 0 1 0 0 0".encode("ascii") + eol


def _rebuild_item_header(
    item_header: list[bytes],
    body_indent: bytes,
    eol: bytes,
    is_midi: bool,
    loop_flag: bool,
    new_pos: float,
    new_len: float,
    new_iid: int,
    trim_left: float,
    trim_right: float,
    fadein_s: float,
    fadeout_s: float,
) -> list[bytes]:
    out: list[bytes] = []
    seen: set[bytes] = set()
    for ln in item_header:
        s = ln.lstrip(b" \t")
        if s.startswith((b"GROUP ", b"LOCK ")):
            continue
        if s.startswith(b"POSITION "):
            out.append(body_indent + f"POSITION {new_pos:.12f}".encode("ascii") + eol)
            seen.add(b"POSITION")
        elif s.startswith(b"LENGTH "):
            out.append(body_indent + f"LENGTH {new_len:.12f}".encode("ascii") + eol)
            seen.add(b"LENGTH")
        elif s.startswith(b"LOOP "):
            out.append(
                body_indent
                + f"LOOP {0 if is_midi else (1 if loop_flag else 0)}".encode("ascii")
                + eol
            )
            seen.add(b"LOOP")
        elif s.startswith(b"ALLTAKES "):
            out.append(body_indent + b"ALLTAKES 0" + eol)
            seen.add(b"ALLTAKES")
        elif s.startswith(b"MUTE "):
            out.append(body_indent + b"MUTE 0 0" + eol)
            seen.add(b"MUTE")
        elif s.startswith(b"SEL "):
            out.append(body_indent + b"SEL 0" + eol)
            seen.add(b"SEL")
        elif s.startswith(b"IGUID "):
            out.append(body_indent + f"IGUID {new_guid()}".encode("ascii") + eol)
            seen.add(b"IGUID")
        elif s.startswith(b"IID "):
            out.append(body_indent + f"IID {new_iid}".encode("ascii") + eol)
            seen.add(b"IID")
        elif s.startswith(b"FADEIN "):
            out.append(
                body_indent + b"FADEIN 1 0 0 1 0 0 0" + eol
                if is_midi
                else _format_fade_line(
                    s, "FADEIN", fadein_s if trim_left > 1e-6 else 0.005, new_len, body_indent, eol
                )
            )
            seen.add(b"FADEIN")
        elif s.startswith(b"FADEOUT "):
            out.append(
                body_indent + b"FADEOUT 1 0 0 1 0 0 0" + eol
                if is_midi
                else _format_fade_line(
                    s,
                    "FADEOUT",
                    fadeout_s if trim_right > 1e-6 else 0.005,
                    new_len,
                    body_indent,
                    eol,
                )
            )
            seen.add(b"FADEOUT")
        else:
            out.append(ln)
    if b"IGUID" not in seen:
        out.append(body_indent + f"IGUID {new_guid()}".encode("ascii") + eol)
    if b"IID" not in seen:
        out.append(body_indent + f"IID {new_iid}".encode("ascii") + eol)
    return out


def _read_take_volpan(
    take0_lines: list[bytes], sel_lines: list[bytes], active_idx: int
) -> tuple[float, float, float, str]:
    item_vol, item_pan, take0_vol, pan_law = 1.0, 0.0, 1.0, "-1"
    for ln in take0_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"VOLPAN "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            if len(parts) >= 4:
                item_vol, item_pan, take0_vol = float(parts[1]), float(parts[2]), float(parts[3])
                pan_law = parts[4] if len(parts) >= 5 else pan_law
            break
    if active_idx == 0:
        return item_vol, item_pan, take0_vol, pan_law
    eff_take_vol, eff_pan = 1.0, item_pan
    for ln in sel_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"TAKEVOLPAN "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            if len(parts) >= 3:
                t_pan, eff_take_vol = float(parts[1]), float(parts[2])
                if abs(t_pan) > 1e-6:
                    eff_pan = t_pan
            break
    return item_vol, eff_pan, eff_take_vol, pan_law


def _consume_nested_block(lines: list[bytes], start_li: int) -> tuple[list[bytes], int]:
    blk, depth, li = [lines[start_li]], 1, start_li + 1
    while li < len(lines) and depth > 0:
        cln = lines[li]
        cs = cln.strip()
        blk.append(cln)
        depth += 1 if cs.startswith(b"<") else (-1 if cs == b">" else 0)
        li += 1
    return blk, li


def clone_and_slice_item(
    raw_item: bytes,
    orig_pos: float,
    orig_len: float,
    active_type: str,
    src_start: float,
    src_end: float,
    dst_start: float,
    new_iid: int,
    midi_transpose_st: int = 0,
    allow_midi_transpose: bool = False,
    fadein_s: float = 0.010,
    fadeout_s: float = 0.015,
    eol: bytes = b"\r\n",
    bpm: float = PROJECT_BPM,
) -> bytes | None:
    """Clone an <ITEM ...> block sliced cleanly to [src_start, src_end] -> dst_start."""
    orig_end = orig_pos + orig_len
    clip_start, clip_end = max(orig_pos, src_start), min(orig_end, src_end)
    new_len = clip_end - clip_start
    if new_len < 1e-3:
        return None
    trim_left, trim_right = max(0.0, clip_start - orig_pos), max(0.0, orig_end - clip_end)
    new_pos = dst_start + (clip_start - src_start)

    lines = raw_item.splitlines(keepends=True)
    if len(lines) < 3 or not lines[0].lstrip().startswith(b"<ITEM"):
        return None
    item_indent = lines[0][: len(lines[0]) - len(lines[0].lstrip(b" \t"))]
    body_indent = item_indent + b"  "
    item_header, takes, active_take_idx = _split_item_blocks(lines)
    if not takes:
        return None

    sel_lines = takes[active_take_idx]
    item_vol, eff_pan, eff_take_vol, pan_law = _read_take_volpan(
        takes[0], sel_lines, active_take_idx
    )
    is_midi = (active_type == "MIDI") or any(
        ln.lstrip(b" \t").startswith(b"<SOURCE MIDI") for ln in sel_lines
    )
    loop_flag = any(
        ln.strip().startswith(b"LOOP ")
        and len(ln.strip().split()) >= 2
        and ln.strip().split()[1] == b"1"
        for ln in item_header
    )

    soffs_sec, soffs_qn, playrate = 0.0, None, 1.0
    for ln in sel_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"SOFFS "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            soffs_sec = float(parts[1]) if len(parts) >= 2 else soffs_sec
            soffs_qn = float(parts[2]) if len(parts) >= 3 else soffs_qn
        elif s.startswith(b"PLAYRATE "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            playrate = float(parts[1]) if len(parts) >= 2 else playrate

    new_header = _rebuild_item_header(
        item_header,
        body_indent,
        eol,
        is_midi,
        loop_flag,
        new_pos,
        new_len,
        new_iid,
        trim_left,
        trim_right,
        fadein_s,
        fadeout_s,
    )
    new_take_lines: list[bytes] = []
    volpan_emitted = False
    volpan_line = (
        body_indent
        + f"VOLPAN {item_vol:.14g} {eff_pan:.6g} {eff_take_vol:.14g} {pan_law}".encode("ascii")
        + eol
    )

    li = 0
    while li < len(sel_lines):
        ln = sel_lines[li]
        s = ln.lstrip(b" \t")
        if s.startswith((b"VOLPAN ", b"TAKEVOLPAN ")):
            if not volpan_emitted:
                new_take_lines.append(volpan_line)
                volpan_emitted = True
        elif s.startswith(b"SOFFS "):
            if not volpan_emitted:
                new_take_lines.append(volpan_line)
                volpan_emitted = True
            new_take_lines.append(
                body_indent
                + (
                    b"SOFFS 0 0"
                    if is_midi
                    else f"SOFFS {soffs_sec + trim_left * playrate:.14g}".encode("ascii")
                )
                + eol
            )
        elif s.startswith(b"PLAYRATE "):
            new_take_lines.append(
                body_indent + b"PLAYRATE 1 1 0 -1 0 0.0025" + eol if is_midi else ln
            )
        elif s.startswith(b"GUID "):
            new_take_lines.append(body_indent + f"GUID {new_guid()}".encode("ascii") + eol)
        elif s.startswith(b"SM ") and not is_midi:
            new_take_lines.append(
                parse_stretch_marker_shift(ln, trim_left * playrate) if trim_left > 1e-7 else ln
            )
        elif s.startswith(b"<SOURCE "):
            src_blk, li = _consume_nested_block(sel_lines, li)
            if not volpan_emitted:
                new_take_lines.append(volpan_line)
                volpan_emitted = True
            if s.startswith(b"<SOURCE MIDI"):
                new_take_lines.extend(
                    slice_midi_source_lines(
                        src_blk,
                        soffs_sec=soffs_sec,
                        soffs_qn=soffs_qn,
                        playrate=playrate,
                        loop_flag=loop_flag,
                        trim_left_s=trim_left,
                        new_len_s=new_len,
                        transpose_st=midi_transpose_st,
                        allow_transpose=allow_midi_transpose,
                        bpm=bpm,
                        eol=eol,
                    )
                )
            else:
                new_take_lines.extend(src_blk)
            continue
        else:
            new_take_lines.append(ln)
        li += 1

    if not volpan_emitted:
        new_take_lines.insert(0, volpan_line)
    return b"".join([lines[0], *new_header, *new_take_lines, lines[-1]])


__all__ = ["PROJECT_BPM", "clone_and_slice_item"]
