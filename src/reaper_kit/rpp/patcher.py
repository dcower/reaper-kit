"""Lossless byte-splice editor for REAPER .rpp files (pure stdlib)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import ChunkCodecRegistry, JsfxSearchPath, ProtectionPolicy
from .blocks import (
    detect_eol,
    patch_reacomp_bytes,
    patch_reaeq_band_bytes,
    wrap_fxchain_block,
)
from .patcher_env import _db_to_lin_str, _eol_of, _indent_of, _line_offsets, _RppPatcherEnvMixin
from .patcher_ops import _RppPatcherOpsMixin
from .tokens import splice_rpp_byte_spans, split_rpp_tokens, validate_rpp_balance

if TYPE_CHECKING:
    from .indexer import RppIndex


class BlastRadiusError(RuntimeError):
    """Raised when an un-scoped global edit targets a shared ALBUM-WIDE / MULTI-SONG bus."""


class RppPatcher(_RppPatcherEnvMixin, _RppPatcherOpsMixin):
    """Lossless byte-splice editor for REAPER ``.rpp`` files."""

    def __init__(
        self,
        rpp_path: str | Path,
        *,
        policy: ProtectionPolicy | None = None,
        codecs: ChunkCodecRegistry | None = None,
        search_path: JsfxSearchPath | None = None,
    ) -> None:
        self.src_path = Path(rpp_path).expanduser().resolve()
        if not self.src_path.exists():
            raise FileNotFoundError(self.src_path)
        self.policy = policy if policy is not None else ProtectionPolicy()
        self.codecs = codecs if codecs is not None else ChunkCodecRegistry()
        self.search_path = search_path
        self.eol_bytes: bytes = detect_eol(self.src_path)
        self.eol: str = self.eol_bytes.decode("ascii")
        self._edits: list[tuple[int, int, bytes]] = []
        self._nchan_bumped: set[int] = set()

    def replace_span(self, byte_start: int, byte_end: int, replacement: bytes) -> None:
        if byte_start < 0 or byte_end < byte_start:
            raise ValueError(f"Invalid byte span: {byte_start}..{byte_end}")
        self._edits.append((byte_start, byte_end, replacement))

    def insert_at(self, byte_offset: int, payload: bytes) -> None:
        self.replace_span(byte_offset, byte_offset, payload)

    def _read_span(self, byte_start: int, byte_end: int) -> bytes:
        with open(self.src_path, "rb") as f:
            f.seek(byte_start)
            return f.read(byte_end - byte_start)

    def _find_line_in_span(
        self, byte_start: int, byte_end: int, key: bytes
    ) -> tuple[int, int, bytes] | None:
        pos = 0
        for ln in self._read_span(byte_start, byte_end).splitlines(keepends=True):
            if ln.lstrip(b" \t").startswith(key):
                return (byte_start + pos, byte_start + pos + len(ln), ln)
            pos += len(ln)
        return None

    def _line_start_of_closing_gt(self, offset: int) -> int:
        if (
            self._read_span(offset, min(self.src_path.stat().st_size, offset + 24))
            .lstrip(b" \t")
            .startswith(b">")
        ):
            return offset
        win_start = max(0, offset - 32)
        tail = self._read_span(win_start, offset)
        nl = tail.rfind(b"\n", 0, max(0, len(tail) - 2))
        return win_start + nl + 1 if nl >= 0 else win_start

    def _set_header_flag(self, t_start: int, t_end: int, key: bytes, value: bytes) -> None:
        found = self._find_line_in_span(t_start, min(t_end, t_start + 4096), key)
        if found:
            ls, le, raw_ln = found
            if key == b"SEL " and raw_ln.strip().split()[-1] == value:
                return
            self.replace_span(ls, le, _indent_of(raw_ln) + key + value + _eol_of(raw_ln))
        else:
            nl = self._read_span(t_start, min(t_end, t_start + 256)).find(b"\n")
            if nl >= 0:
                self.insert_at(t_start + nl + 1, b"    " + key + value + self.eol_bytes)

    def set_fx_bypass(
        self, fx_byte_start: int, bypassed: bool = True, offline: bool = False
    ) -> None:
        win_start = max(0, fx_byte_start - 160)
        prefix = self._read_span(win_start, fx_byte_start)
        idx = prefix.rfind(b"BYPASS ")
        if idx < 0:
            raise ValueError(f"No BYPASS line found immediately before offset {fx_byte_start}")
        nl = prefix.find(b"\n", idx)
        eol = b"\r\n" if (nl > 0 and prefix[nl - 1 : nl] == b"\r") else b"\n"
        self.replace_span(
            win_start + idx,
            (win_start + nl + 1) if nl >= 0 else fx_byte_start,
            f"BYPASS {int(bypassed)} {int(offline)} 0".encode("ascii") + eol,
        )

    def set_track_vol(
        self,
        track_byte_start: int,
        track_byte_end: int,
        vol_db: float | None = None,
        pan: float | None = None,
    ) -> None:
        found = self._find_line_in_span(
            track_byte_start, min(track_byte_end, track_byte_start + 4096), b"VOLPAN "
        )
        if not found:
            raise ValueError(
                f"No VOLPAN line found in track span {track_byte_start}..{track_byte_end}"
            )
        ls, le, raw_ln = found
        parts = raw_ln.decode("utf-8", errors="replace").strip().split()
        if len(parts) < 3:
            raise ValueError(f"Malformed VOLPAN line: {raw_ln!r}")
        if vol_db is not None:
            parts[1] = _db_to_lin_str(vol_db)
        if pan is not None:
            parts[2] = f"{max(-1.0, min(1.0, float(pan))):.6g}"
        self.replace_span(
            ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln)
        )

    def set_track_mute_solo(
        self,
        track_byte_start: int,
        track_byte_end: int,
        muted: bool | None = None,
        solo: int | None = None,
    ) -> None:
        found = self._find_line_in_span(
            track_byte_start, min(track_byte_end, track_byte_start + 4096), b"MUTESOLO "
        )
        if not found:
            raise ValueError(
                f"No MUTESOLO line found in track span {track_byte_start}..{track_byte_end}"
            )
        ls, le, raw_ln = found
        parts = raw_ln.decode("ascii", errors="ignore").strip().split()
        while len(parts) < 4:
            parts.append("0")
        if muted is not None:
            parts[1] = "1" if muted else "0"
        if solo is not None:
            parts[2] = str(int(solo))
        self.replace_span(
            ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln)
        )

    def set_master_vol(self, vol_db: float) -> None:
        found = self._find_line_in_span(0, 65536, b"MASTER_VOLUME ")
        if not found:
            raise ValueError("No MASTER_VOLUME line found in project header.")
        ls, le, raw_ln = found
        parts = raw_ln.decode("utf-8", errors="replace").strip().split()
        parts[1] = _db_to_lin_str(vol_db)
        self.replace_span(
            ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln)
        )

    def set_track_selection(
        self, track_byte_start: int, track_byte_end: int, selected: bool
    ) -> None:
        self._set_header_flag(track_byte_start, track_byte_end, b"SEL ", b"1" if selected else b"0")

    def set_track_phase(
        self, track_byte_start: int, track_byte_end: int, inverted: bool = True
    ) -> None:
        self._set_header_flag(
            track_byte_start, track_byte_end, b"IPHASE ", b"1" if inverted else b"0"
        )

    def set_jsfx_slider(
        self, fx_byte_start: int, fx_byte_end: int, slider_num: int, value: float | int | str
    ) -> None:
        if not 1 <= slider_num <= 64:
            raise ValueError(f"JSFX slider_num must be 1..64, got {slider_num}")
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        if len(lines) < 3 or not lines[0].lstrip().startswith(b"<JS "):
            raise ValueError(f"Span {fx_byte_start}..{fx_byte_end} is not a <JS ...> block")
        s_off, e_off = fx_byte_start + len(lines[0]), fx_byte_start + len(lines[0]) + len(lines[1])
        prev_idx = next(
            (i for i, (es, ee, _) in enumerate(self._edits) if es == s_off and ee == e_off), None
        )
        raw_ln = self._edits[prev_idx][2] if prev_idx is not None else lines[1]
        tokens = split_rpp_tokens(raw_ln.decode("utf-8", errors="replace").strip())
        while len(tokens) < slider_num:
            tokens.append("-")
        tokens[slider_num - 1] = f"{value:g}" if isinstance(value, float) else str(value)
        new_ln = (
            _indent_of(raw_ln)
            + " ".join(f'"{t}"' if (" " in t or t == "") else t for t in tokens).encode("utf-8")
            + _eol_of(raw_ln)
        )
        if prev_idx is not None:
            self._edits[prev_idx] = (s_off, e_off, new_ln)
        else:
            self.replace_span(s_off, e_off, new_ln)

    def insert_fx_on_track(self, idx: RppIndex, track_idx: int, fx_bytes: bytes) -> None:
        if track_idx == 0:
            m_end = int(idx.get_meta().get("master_fx_byte_end", "0") or 0)
            if m_end <= 0:
                raise ValueError("Could not locate <MASTERFXLIST> closing '>' in project.")
            self.insert_at(self._line_start_of_closing_gt(m_end), fx_bytes)
            return
        t = idx.get_track_map()[track_idx]
        fx_end = int(t.get("fxchain_byte_end") or 0)
        if fx_end > 0:
            self.insert_at(self._line_start_of_closing_gt(fx_end), fx_bytes)
        else:
            self.insert_at(
                self._line_start_of_closing_gt(int(t["byte_end"])),
                wrap_fxchain_block(fx_bytes, eol=self.eol),
            )

    def edit_reaeq_band(
        self,
        fx_byte_start: int,
        fx_byte_end: int,
        band_num: int,
        freq_hz: float | None = None,
        gain_db: float | None = None,
        bw_oct: float | None = None,
        enabled: bool | None = None,
        band_type: int | str | None = None,
    ) -> dict[str, Any]:
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        s_li, e_li, repl, info = patch_reaeq_band_bytes(
            lines,
            band_num,
            freq_hz=freq_hz,
            gain_db=gain_db,
            bw_oct=bw_oct,
            enabled=enabled,
            band_type=band_type,
        )
        offs = _line_offsets(lines)
        self.replace_span(fx_byte_start + offs[s_li], fx_byte_start + offs[e_li], repl)
        return info

    def edit_reacomp(
        self,
        fx_byte_start: int,
        fx_byte_end: int,
        thresh_db: float | None = None,
        ratio: float | None = None,
        attack_ms: float | None = None,
        release_ms: float | None = None,
        wet_db: float | None = None,
        dry_db: float | None = None,
        detector_input: int | str | None = None,
    ) -> dict[str, Any]:
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        s_li, e_li, repl, info = patch_reacomp_bytes(
            lines,
            thresh_db=thresh_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            wet_db=wet_db,
            dry_db=dry_db,
            detector_input=detector_input,
        )
        offs = _line_offsets(lines)
        self.replace_span(fx_byte_start + offs[s_li], fx_byte_start + offs[e_li], repl)
        return info

    def set_item_fades(
        self,
        item_byte_start: int,
        item_byte_end: int,
        fadein_s: float | None = None,
        fadeout_s: float | None = None,
    ) -> None:
        pos = 0
        for ln in self._read_span(
            item_byte_start, min(item_byte_end, item_byte_start + 4096)
        ).splitlines(keepends=True):
            s = ln.lstrip(b" \t")
            for val, tag in ((fadein_s, b"FADEIN "), (fadeout_s, b"FADEOUT ")):
                if val is not None and s.startswith(tag):
                    parts = s.decode("ascii", errors="ignore").strip().split()
                    if len(parts) >= 3:
                        parts[2] = f"{max(0.0, float(val)):.6g}"
                        self.replace_span(
                            item_byte_start + pos,
                            item_byte_start + pos + len(ln),
                            _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln),
                        )
            pos += len(ln)

    def set_item_take_vol(
        self,
        item_byte_start: int,
        item_byte_end: int,
        take_vol_db: float | None = None,
        take_pan: float | None = None,
    ) -> None:
        lines = self._read_span(item_byte_start, item_byte_end).splitlines(keepends=True)
        take_starts, active = [0], 0
        for li, ln in enumerate(lines):
            s = ln.strip()
            if s == b"TAKE" or s.startswith(b"TAKE "):
                take_starts.append(li)
                active = len(take_starts) - 1 if b"SEL" in s.split() else active
        sec_s, sec_e, offs = (
            take_starts[active],
            take_starts[active + 1] if active + 1 < len(take_starts) else len(lines),
            _line_offsets(lines),
        )
        for li in range(sec_s, sec_e):
            ln, s = lines[li], lines[li].lstrip(b" \t")
            if s.startswith(b"TAKEVOLPAN "):
                parts = s.decode("ascii", errors="ignore").strip().split()
                if len(parts) >= 3:
                    parts[1] = (
                        f"{max(-1.0, min(1.0, float(take_pan))):.6g}"
                        if take_pan is not None
                        else parts[1]
                    )
                    parts[2] = _db_to_lin_str(take_vol_db) if take_vol_db is not None else parts[2]
                    self.replace_span(
                        item_byte_start + offs[li],
                        item_byte_start + offs[li + 1],
                        _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln),
                    )
                    return
        pan_v, vol_s = (
            (0.0 if take_pan is None else max(-1.0, min(1.0, float(take_pan)))),
            ("1" if take_vol_db is None else _db_to_lin_str(take_vol_db)),
        )
        for li in range(sec_s, sec_e):
            if lines[li].lstrip(b" \t").startswith(b"<SOURCE "):
                self.insert_at(
                    item_byte_start + offs[li],
                    _indent_of(lines[li])
                    + f"TAKEVOLPAN {pan_v:.6g} {vol_s} -1".encode("ascii")
                    + _eol_of(lines[li]),
                )
                return
        raise ValueError(
            f"Could not find TAKEVOLPAN or <SOURCE in item {item_byte_start}..{item_byte_end}"
        )

    def save_copy(self, dst_path: str | Path) -> Path:
        dst = Path(dst_path).expanduser().resolve()
        if self.policy.no_overwrite_source and dst == self.src_path:
            raise ValueError(
                "Refusing to overwrite original .rpp in place — specify a new output path."
            )
        if self.policy.is_path_protected(dst):
            raise ValueError(f"Refusing to write to protected path: {dst}")
        return splice_rpp_byte_spans(self.src_path, dst, self._edits, validate=True)


__all__ = ["BlastRadiusError", "RppPatcher", "validate_rpp_balance"]
