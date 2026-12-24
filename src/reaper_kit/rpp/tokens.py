"""Pure-stdlib REAPER (.rpp) tokenization, balance validation, GUID/EOL, and base64 span IO."""

from __future__ import annotations

import base64
import binascii
import math
import re
import uuid
from collections.abc import Sequence
from pathlib import Path

_B64_LINE_RE = re.compile(r"^[A-Za-z0-9+/=]+$")
_B64_LINE_BYTES_RE = re.compile(rb"^[A-Za-z0-9+/=]+$")


def lin_to_db(val: float, floor_db: float = -150.0) -> float:
    """Convert a linear amplitude scalar to rounded decibels with a safe floor."""
    if val <= 1e-9:
        return floor_db
    return round(20.0 * math.log10(val), 2)


def new_guid() -> str:
    """Generate an uppercase brace-wrapped REAPER GUID."""
    return "{" + str(uuid.uuid4()).upper() + "}"


def detect_eol(rpp_path: str | Path) -> bytes:
    """Detect whether an .rpp file uses CRLF or LF line endings."""
    with open(rpp_path, "rb") as f:
        sample = f.read(4096)
    return b"\r\n" if b"\r\n" in sample else b"\n"


def split_rpp_tokens(line: str) -> list[str]:
    """Fast REAPER token splitter supporting double, single, and backtick quotes."""
    out: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch in ('"', "'", "`"):
            q = ch
            i += 1
            start = i
            while i < n and line[i] != q:
                i += 1
            out.append(line[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and line[i] not in " \t\r\n":
                i += 1
            out.append(line[start:i])
    return out


def validate_rpp_balance(rpp_path: str | Path) -> None:
    """Verify structural < / > block balance: depth must hit 0 ONLY at the final closing '>'."""
    depth = 0
    closed_at_line: int | None = None
    with open(rpp_path, "rb") as f:
        for lno, raw in enumerate(f, 1):
            s = raw.strip()
            if not s:
                continue
            if closed_at_line is not None:
                raise ValueError(
                    f"Corrupt .rpp {rpp_path}: project closed early at line {closed_at_line}, "
                    f"followed by content at line {lno}: {s[:60]!r}"
                )
            if s.startswith(b"<"):
                depth += 1
            elif s == b">":
                depth -= 1
                if depth < 0:
                    raise ValueError(f"Corrupt .rpp {rpp_path}: unmatched '>' at line {lno}")
                if depth == 0:
                    closed_at_line = lno
    if depth != 0:
        raise ValueError(f"Corrupt .rpp {rpp_path}: unbalanced '<' blocks at EOF (depth={depth})")


def b64_safe_decode(parts: Sequence[str] | Sequence[bytes]) -> bytes:
    """Decode base64 safely even when a truncated slice ends mid-quantum."""
    if not parts:
        return b""
    joined = (
        b"".join(parts).decode("ascii", errors="ignore")
        if isinstance(parts[0], bytes)
        else "".join(parts)
    )
    rem = len(joined) % 4
    if rem:
        joined = joined[:-rem]
    if not joined:
        return b""
    try:
        return base64.b64decode(joined)
    except (binascii.Error, ValueError):
        return b""


def read_fx_b64_blocks(
    rpp_path: str | Path,
    byte_start: int,
    byte_end: int,
    max_bytes: int | None = 262144,
) -> list[bytes]:
    """Read and base64-decode each contiguous payload block inside a <VST>/<VST3>/<AU> chunk.

    REAPER wraps independent binary blobs at 128 base64 chars/line; any line ending with '='
    or shorter than 128 chars terminates that blob.
    """
    span = max(0, int(byte_end) - int(byte_start))
    read_len = span if max_bytes is None else min(span, int(max_bytes))
    with open(rpp_path, "rb") as f:
        f.seek(int(byte_start))
        chunk = f.read(read_len).decode("latin-1", errors="ignore")
    blocks: list[bytes] = []
    cur: list[str] = []
    for ln in chunk.splitlines()[1:]:
        s = ln.strip()
        if s == ">":
            break
        if s and " " not in s and _B64_LINE_RE.match(s):
            cur.append(s)
            if s.endswith("=") or len(s) < 128:
                dec = b64_safe_decode(cur)
                if dec:
                    blocks.append(dec)
                cur = []
        elif cur:
            dec = b64_safe_decode(cur)
            if dec:
                blocks.append(dec)
            cur = []
    if cur:
        dec = b64_safe_decode(cur)
        if dec:
            blocks.append(dec)
    return blocks


def decode_fx_b64_concat(lines: Sequence[bytes]) -> bytes:
    """Decode all base64 sub-blocks inside an <AU>/<VST>/<VST3> chunk into contiguous raw bytes."""
    raw_chunks: list[bytes] = []
    cur: list[bytes] = []
    for ln in lines[1:]:
        s = ln.strip()
        if s == b">":
            break
        if s and b" " not in s and _B64_LINE_BYTES_RE.match(s):
            cur.append(s)
            if len(s) < 128 or s.endswith(b"="):
                raw_chunks.append(base64.b64decode(b"".join(cur)))
                cur = []
    if cur:
        raw_chunks.append(base64.b64decode(b"".join(cur)))
    return b"".join(raw_chunks)


def read_fx_b64_concat(
    rpp_path: str | Path,
    byte_start: int,
    byte_end: int,
    max_bytes: int | None = 262144,
) -> bytes:
    """Read and concatenate all decoded base64 sub-blocks from an FX chunk byte span."""
    return b"".join(read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=max_bytes))


def extract_b64_subblock_spans(lines: Sequence[bytes]) -> list[tuple[int, int, bytes]]:
    """Return `(start_line, end_line_excl, decoded_bytes)` for each base64 sub-block in FX lines."""
    spans: list[tuple[int, int, bytes]] = []
    cur_start: int | None = None
    cur: list[bytes] = []
    for i in range(1, len(lines)):
        s = lines[i].strip()
        if s == b">":
            break
        if s and b" " not in s and _B64_LINE_BYTES_RE.match(s):
            if cur_start is None:
                cur_start = i
            cur.append(s)
            if len(s) < 128 or s.endswith(b"="):
                spans.append((cur_start, i + 1, b64_safe_decode(cur)))
                cur_start = None
                cur = []
        elif cur_start is not None:
            spans.append((cur_start, i, b64_safe_decode(cur)))
            cur_start = None
            cur = []
    if cur_start is not None:
        spans.append((cur_start, len(lines), b64_safe_decode(cur)))
    return spans


def encode_b64_lines(
    payload: bytes,
    indent: bytes = b"  ",
    eol: bytes = b"\n",
    width: int = 128,
) -> list[bytes]:
    """Encode raw bytes into wrapped REAPER-style base64 lines."""
    if not payload:
        return []
    enc = base64.b64encode(payload)
    step = max(4, int(width) - (int(width) % 4))
    return [indent + enc[i : i + step] + eol for i in range(0, len(enc), step)]


def splice_binary_span(data: bytes, start: int, end: int, replacement: bytes) -> bytes:
    """Replace `data[start:end]` with `replacement` after bounds checking."""
    if start < 0 or end < start or end > len(data):
        raise ValueError(f"Invalid binary splice span [{start}, {end}) for length {len(data)}")
    return data[:start] + replacement + data[end:]


def splice_rpp_byte_spans(
    src_path: str | Path,
    dst_path: str | Path,
    edits: Sequence[tuple[int, int, bytes]],
    *,
    validate: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Stream-apply non-overlapping `(byte_start, byte_end, replacement)` edits into `dst_path`."""
    src = Path(src_path).expanduser().resolve()
    dst = Path(dst_path).expanduser().resolve()
    if dst == src:
        raise ValueError(f"Refusing to overwrite source .rpp in place: {dst}")
    sorted_edits = sorted(((int(s), int(e), r) for s, e, r in edits), key=lambda x: (x[0], x[1]))
    prev_end = 0
    for s, e, _r in sorted_edits:
        if s < prev_end or e < s:
            raise ValueError(f"Overlapping or invalid byte edit [{s}, {e}) after {prev_end}")
        prev_end = e

    dst.parent.mkdir(parents=True, exist_ok=True)
    pos = 0
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        for s, e, repl in sorted_edits:
            while pos < s:
                buf = fin.read(min(chunk_size, s - pos))
                if not buf:
                    raise EOFError(f"Unexpected EOF in {src} before byte offset {s}")
                fout.write(buf)
                pos += len(buf)
            if repl:
                fout.write(repl)
            if e > s:
                fin.seek(e)
                pos = e
        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            fout.write(buf)
    if validate:
        validate_rpp_balance(dst)
    return dst


def find_block_close_offset(data: bytes, open_offset: int = 0) -> int:
    """Return exclusive byte offset just after the closing '>' matching block at `open_offset`."""
    depth = 0
    pos = open_offset
    n = len(data)
    while pos < n:
        nl = data.find(b"\n", pos)
        end = n if nl == -1 else nl + 1
        s = data[pos:end].strip()
        if s.startswith(b"<"):
            depth += 1
        elif s == b">":
            depth -= 1
            if depth == 0:
                return end
        pos = end
    raise ValueError(f"Unclosed block starting at byte offset {open_offset}")


# Backwards-compatible underscore aliases
_split_rpp_tokens = split_rpp_tokens
_new_guid = new_guid
_detect_eol = detect_eol
_decode_fx_b64_concat = decode_fx_b64_concat

__all__ = [
    "_decode_fx_b64_concat",
    "_detect_eol",
    "_new_guid",
    "_split_rpp_tokens",
    "b64_safe_decode",
    "decode_fx_b64_concat",
    "detect_eol",
    "encode_b64_lines",
    "extract_b64_subblock_spans",
    "find_block_close_offset",
    "lin_to_db",
    "new_guid",
    "read_fx_b64_blocks",
    "read_fx_b64_concat",
    "splice_binary_span",
    "splice_rpp_byte_spans",
    "split_rpp_tokens",
    "validate_rpp_balance",
]
