"""Byte-span helpers and envelope/send editing mixin for RppPatcher (pure stdlib)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .blocks import build_parmenv_block


def _line_offsets(lines: list[bytes]) -> list[int]:
    """Compute cumulative byte start offsets for a sequence of raw lines."""
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    return offs


def _eol_of(raw: bytes) -> bytes:
    """Return CRLF or LF line ending matching `raw`."""
    return b"\r\n" if raw.endswith(b"\r\n") else b"\n"


def _indent_of(raw: bytes) -> bytes:
    """Return leading spaces/tabs indentation bytes of `raw`."""
    return raw[: len(raw) - len(raw.lstrip(b" \t"))]


def _db_to_lin_str(db: float) -> str:
    """Format a decibel value as a REAPER linear amplitude token."""
    return f"{0.0 if db <= -145.0 else 10.0 ** (db / 20.0):.14g}"


class _RppPatcherEnvMixin:
    """Envelope insertion and AUXRECV send editing helpers for RppPatcher."""

    if TYPE_CHECKING:
        src_path: Path
        eol: str
        eol_bytes: bytes
        _edits: list[tuple[int, int, bytes]]
        _nchan_bumped: set[int]

        def insert_at(self, byte_offset: int, payload: bytes) -> None: ...
        def replace_span(self, byte_start: int, byte_end: int, replacement: bytes) -> None: ...
        def _read_span(self, byte_start: int, byte_end: int) -> bytes: ...
        def _line_start_of_closing_gt(self, offset: int) -> int: ...

    def insert_track_envelope(
        self, track_byte_start: int, track_byte_end: int, env_bytes: bytes
    ) -> None:
        self.insert_at(self._line_start_of_closing_gt(track_byte_end), env_bytes)

    def insert_parmenv(
        self,
        fx_byte_end: int,
        param_idx_str: str,
        points: Sequence[tuple[float, float, int]],
        *,
        label: str = "",
        min_v: float = 0.0,
        max_v: float = 1.0,
        mid_v: float = 0.5,
        indent: str = "    ",
        existing_env: dict[str, Any] | None = None,
    ) -> None:
        block = build_parmenv_block(
            param_idx_str,
            points,
            label=label,
            min_v=min_v,
            max_v=max_v,
            mid_v=mid_v,
            indent=indent,
            eol=self.eol,
        )
        if existing_env is not None:
            self.replace_span(int(existing_env["byte_start"]), int(existing_env["byte_end"]), block)
            return
        post = self._read_span(fx_byte_end, min(self.src_path.stat().st_size, fx_byte_end + 1024))
        stop_m = re.search(rb"(?:^|(?<=\n))[ \t]*(?:BYPASS\s|>)", post)
        m_fxid = re.search(rb"FXID\s+\{[^}]+\}\r?\n", post[: stop_m.start()] if stop_m else post)
        self.insert_at(fx_byte_end + (m_fxid.end() if m_fxid else 0), block)

    def append_parmenv_to_edit(
        self, edit_idx: int, parmenv_bytes: bytes, *, inside_wrapped_fxchain: bool = False
    ) -> None:
        start, end, repl = self._edits[edit_idx]
        closing = f"    >{self.eol}".encode()
        if inside_wrapped_fxchain and repl.endswith(closing):
            repl = repl[: -len(closing)] + parmenv_bytes + closing
        else:
            repl = repl + parmenv_bytes
        self._edits[edit_idx] = (start, end, repl)

    def edit_send(
        self,
        dst_track_byte_start: int,
        dst_track_byte_end: int,
        src_idx: int,
        vol_db: float | None = None,
        muted: bool | None = None,
        mode: int | None = None,
    ) -> dict[str, Any]:
        buf, target_src0, pos = (
            self._read_span(
                dst_track_byte_start, min(dst_track_byte_end, dst_track_byte_start + 16384)
            ),
            str(src_idx - 1),
            0,
        )
        for ln in buf.splitlines(keepends=True):
            s = ln.lstrip(b" \t")
            if s.startswith(b"AUXRECV "):
                parts = s.decode("utf-8", errors="replace").strip().split()
                if len(parts) >= 6 and parts[1] == target_src0:
                    if mode is not None:
                        parts[2] = str(int(mode))
                    if vol_db is not None:
                        parts[3] = _db_to_lin_str(vol_db)
                    if muted is not None:
                        parts[5] = "1" if muted else "0"
                    self.replace_span(
                        dst_track_byte_start + pos,
                        dst_track_byte_start + pos + len(ln),
                        _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln),
                    )
                    return {
                        "src_idx": src_idx,
                        "mode": int(parts[2]),
                        "muted": parts[5] == "1",
                        "vol_lin": float(parts[3]),
                    }
            pos += len(ln)
        raise ValueError(
            f"No AUXRECV from track #{src_idx} found in {dst_track_byte_start}..{dst_track_byte_end}"
        )

    def add_send(
        self,
        dst_track_idx: int,
        dst_track_byte_start: int,
        dst_track_byte_end: int,
        src_idx: int,
        vol_db: float = 0.0,
        mode: int = 0,
        src_chan: int = 0,
        dst_chan: int = 0,
        muted: bool = False,
    ) -> dict[str, Any]:
        buf = self._read_span(
            dst_track_byte_start, min(dst_track_byte_end, dst_track_byte_start + 16384)
        )
        req_ch = max(2, int(dst_chan) + 2) + (max(2, int(dst_chan) + 2) % 2)
        nchan_end = fx_start = None
        indent, pos = b"    ", 0
        for ln in buf.splitlines(keepends=True):
            s = ln.lstrip(b" \t")
            if s.startswith(b"NCHAN "):
                indent = _indent_of(ln)
                parts = s.decode("ascii", errors="ignore").strip().split()
                if (
                    int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 2
                ) < req_ch and dst_track_idx not in self._nchan_bumped:
                    self.replace_span(
                        dst_track_byte_start + pos,
                        dst_track_byte_start + pos + len(ln),
                        indent + f"NCHAN {req_ch}".encode("ascii") + self.eol_bytes,
                    )
                    self._nchan_bumped.add(dst_track_idx)
                nchan_end = dst_track_byte_start + pos + len(ln)
            elif s.startswith(b"<FXCHAIN"):
                fx_start = dst_track_byte_start + pos
                break
            pos += len(ln)
        ins_off = (
            nchan_end
            if nchan_end is not None
            else (fx_start if fx_start is not None else dst_track_byte_start + pos)
        )
        self.insert_at(
            ins_off,
            indent
            + f"AUXRECV {int(src_idx) - 1} {int(mode)} {_db_to_lin_str(vol_db)} 0 {int(muted)} 0 0 {int(src_chan)} {int(dst_chan)} -1:U 0 -1 ''".encode(
                "ascii"
            )
            + self.eol_bytes,
        )
        return {
            "src_idx": int(src_idx),
            "dst_idx": int(dst_track_idx),
            "vol_db": round(float(vol_db), 2),
            "mode": int(mode),
            "src_chan": int(src_chan),
            "dst_chan": int(dst_chan),
        }


__all__ = ["_RppPatcherEnvMixin", "_db_to_lin_str", "_eol_of", "_indent_of", "_line_offsets"]
