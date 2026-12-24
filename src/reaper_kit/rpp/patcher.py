"""Lossless byte-splice editor for REAPER .rpp files (pure stdlib)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, JsfxSearchPath, ProtectionPolicy
from .blocks import (
    RENDER_CFG_WAV24,
    RENDER_CFG_WAV32,
    RENDER_STEMS_MODES,
    build_gate_fade_pts,
    build_parmenv_block,
    build_volenv_block,
    detect_eol,
    patch_reacomp_bytes,
    patch_reaeq_band_bytes,
    wrap_fxchain_block,
)
from .decoders_cockos import decode_reaeq_chunk
from .decoders_jsfx import parse_jsfx_slider_defs
from .indexer import RppIndex
from .routing import eval_env_simple
from .tokens import splice_rpp_byte_spans, split_rpp_tokens, validate_rpp_balance


class BlastRadiusError(RuntimeError):
    """Raised when an un-scoped global edit targets a shared ALBUM-WIDE / MULTI-SONG bus."""


def _line_offsets(lines: list[bytes]) -> list[int]:
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    return offs


def _eol_of(raw: bytes) -> bytes:
    return b"\r\n" if raw.endswith(b"\r\n") else b"\n"


def _indent_of(raw: bytes) -> bytes:
    return raw[: len(raw) - len(raw.lstrip(b" \t"))]


def _db_to_lin_str(db: float) -> str:
    return f"{0.0 if db <= -145.0 else 10.0 ** (db / 20.0):.14g}"


class RppPatcher:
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

    def _find_line_in_span(self, byte_start: int, byte_end: int, key: bytes) -> tuple[int, int, bytes] | None:
        pos = 0
        for ln in self._read_span(byte_start, byte_end).splitlines(keepends=True):
            if ln.lstrip(b" \t").startswith(key):
                return (byte_start + pos, byte_start + pos + len(ln), ln)
            pos += len(ln)
        return None

    def _line_start_of_closing_gt(self, offset: int) -> int:
        if self._read_span(offset, min(self.src_path.stat().st_size, offset + 24)).lstrip(b" \t").startswith(b">"):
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

    def set_fx_bypass(self, fx_byte_start: int, bypassed: bool = True, offline: bool = False) -> None:
        win_start = max(0, fx_byte_start - 160)
        prefix = self._read_span(win_start, fx_byte_start)
        idx = prefix.rfind(b"BYPASS ")
        if idx < 0:
            raise ValueError(f"No BYPASS line found immediately before offset {fx_byte_start}")
        nl = prefix.find(b"\n", idx)
        eol = b"\r\n" if (nl > 0 and prefix[nl - 1 : nl] == b"\r") else b"\n"
        self.replace_span(win_start + idx, (win_start + nl + 1) if nl >= 0 else fx_byte_start, f"BYPASS {int(bypassed)} {int(offline)} 0".encode("ascii") + eol)

    def set_track_vol(self, track_byte_start: int, track_byte_end: int, vol_db: float | None = None, pan: float | None = None) -> None:
        found = self._find_line_in_span(track_byte_start, min(track_byte_end, track_byte_start + 4096), b"VOLPAN ")
        if not found:
            raise ValueError(f"No VOLPAN line found in track span {track_byte_start}..{track_byte_end}")
        ls, le, raw_ln = found
        parts = raw_ln.decode("utf-8", errors="replace").strip().split()
        if len(parts) < 3:
            raise ValueError(f"Malformed VOLPAN line: {raw_ln!r}")
        if vol_db is not None:
            parts[1] = _db_to_lin_str(vol_db)
        if pan is not None:
            parts[2] = f"{max(-1.0, min(1.0, float(pan))):.6g}"
        self.replace_span(ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln))

    def set_track_mute_solo(self, track_byte_start: int, track_byte_end: int, muted: bool | None = None, solo: int | None = None) -> None:
        found = self._find_line_in_span(track_byte_start, min(track_byte_end, track_byte_start + 4096), b"MUTESOLO ")
        if not found:
            raise ValueError(f"No MUTESOLO line found in track span {track_byte_start}..{track_byte_end}")
        ls, le, raw_ln = found
        parts = raw_ln.decode("ascii", errors="ignore").strip().split()
        while len(parts) < 4:
            parts.append("0")
        if muted is not None:
            parts[1] = "1" if muted else "0"
        if solo is not None:
            parts[2] = str(int(solo))
        self.replace_span(ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln))

    def set_master_vol(self, vol_db: float) -> None:
        found = self._find_line_in_span(0, 65536, b"MASTER_VOLUME ")
        if not found:
            raise ValueError("No MASTER_VOLUME line found in project header.")
        ls, le, raw_ln = found
        parts = raw_ln.decode("utf-8", errors="replace").strip().split()
        parts[1] = _db_to_lin_str(vol_db)
        self.replace_span(ls, le, _indent_of(raw_ln) + " ".join(parts).encode("ascii") + _eol_of(raw_ln))

    def set_track_selection(self, track_byte_start: int, track_byte_end: int, selected: bool) -> None:
        self._set_header_flag(track_byte_start, track_byte_end, b"SEL ", b"1" if selected else b"0")

    def set_track_phase(self, track_byte_start: int, track_byte_end: int, inverted: bool = True) -> None:
        self._set_header_flag(track_byte_start, track_byte_end, b"IPHASE ", b"1" if inverted else b"0")

    def set_jsfx_slider(self, fx_byte_start: int, fx_byte_end: int, slider_num: int, value: float | int | str) -> None:
        if not 1 <= slider_num <= 64:
            raise ValueError(f"JSFX slider_num must be 1..64, got {slider_num}")
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        if len(lines) < 3 or not lines[0].lstrip().startswith(b"<JS "):
            raise ValueError(f"Span {fx_byte_start}..{fx_byte_end} is not a <JS ...> block")
        s_off, e_off = fx_byte_start + len(lines[0]), fx_byte_start + len(lines[0]) + len(lines[1])
        prev_idx = next((i for i, (es, ee, _) in enumerate(self._edits) if es == s_off and ee == e_off), None)
        raw_ln = self._edits[prev_idx][2] if prev_idx is not None else lines[1]
        tokens = split_rpp_tokens(raw_ln.decode("utf-8", errors="replace").strip())
        while len(tokens) < slider_num:
            tokens.append("-")
        tokens[slider_num - 1] = f"{value:g}" if isinstance(value, float) else str(value)
        new_ln = _indent_of(raw_ln) + " ".join(f'"{t}"' if (" " in t or t == "") else t for t in tokens).encode("utf-8") + _eol_of(raw_ln)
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
            self.insert_at(self._line_start_of_closing_gt(int(t["byte_end"])), wrap_fxchain_block(fx_bytes, eol=self.eol))

    def insert_track_envelope(self, track_byte_start: int, track_byte_end: int, env_bytes: bytes) -> None:
        self.insert_at(self._line_start_of_closing_gt(track_byte_end), env_bytes)

    def insert_parmenv(
        self, fx_byte_end: int, param_idx_str: str, points: Sequence[tuple[float, float, int]],
        *, label: str = "", min_v: float = 0.0, max_v: float = 1.0, mid_v: float = 0.5,
        indent: str = "    ", existing_env: dict[str, Any] | None = None,
    ) -> None:
        block = build_parmenv_block(param_idx_str, points, label=label, min_v=min_v, max_v=max_v, mid_v=mid_v, indent=indent, eol=self.eol)
        if existing_env is not None:
            self.replace_span(int(existing_env["byte_start"]), int(existing_env["byte_end"]), block)
            return
        post = self._read_span(fx_byte_end, min(self.src_path.stat().st_size, fx_byte_end + 1024))
        stop_m = re.search(rb"(?:^|(?<=\n))[ \t]*(?:BYPASS\s|>)", post)
        m_fxid = re.search(rb"FXID\s+\{[^}]+\}\r?\n", post[: stop_m.start()] if stop_m else post)
        self.insert_at(fx_byte_end + (m_fxid.end() if m_fxid else 0), block)

    def append_parmenv_to_edit(self, edit_idx: int, parmenv_bytes: bytes, *, inside_wrapped_fxchain: bool = False) -> None:
        start, end, repl = self._edits[edit_idx]
        closing = f"    >{self.eol}".encode("utf-8")
        if inside_wrapped_fxchain and repl.endswith(closing):
            repl = repl[: -len(closing)] + parmenv_bytes + closing
        else:
            repl = repl + parmenv_bytes
        self._edits[edit_idx] = (start, end, repl)

    def edit_envelope_region(
        self, env_byte_start: int, env_byte_end: int, start_s: float, end_s: float,
        mode: str = "scale_db", value: float = 0.0, ramp_s: float = 0.05, preserve_silence: bool | None = None,
    ) -> dict[str, Any]:
        lines = self._read_span(env_byte_start, env_byte_end).splitlines(keepends=True)
        if len(lines) < 2:
            raise ValueError(f"Invalid envelope chunk {env_byte_start}..{env_byte_end}")
        eol = _eol_of(lines[0])
        if preserve_silence is None:
            hdr = lines[0].lstrip(b" \t").decode("ascii", errors="ignore")
            preserve_silence = any(k in hdr for k in ("VOLENV", "AUXVOLENV", "MASTERVOLENV"))
        pt_indent, header_lines, pts = b"      ", [], []
        for ln in lines[:-1]:
            s = ln.lstrip(b" \t")
            if s.startswith(b"PT "):
                pt_indent = _indent_of(ln)
                parts = s.decode("ascii", errors="ignore").strip().split()
                if len(parts) >= 3:
                    ex = " " + " ".join(parts[4:]) if len(parts) > 4 else ""
                    pts.append((float(parts[1]), float(parts[2]), int(parts[3]) if len(parts) >= 4 else 0, ex))
            else:
                header_lines.append(ln)
        pts.sort(key=lambda p: p[0])
        pts3 = [(p[0], p[1], p[2]) for p in pts]

        def _xform(v: float) -> float:
            if preserve_silence and v <= 1e-5:
                return 0.0
            if mode == "scale_db":
                return max(0.0, v * (10.0 ** (value / 20.0)))
            if mode == "set_db":
                return 0.0 if value <= -145.0 else (10.0 ** (value / 20.0))
            if mode == "set_val":
                return float(value)
            if mode == "offset_val":
                return v + float(value)
            raise ValueError(f"Unknown edit_envelope_region mode: {mode!r}")

        st = max(0.0, float(start_s))
        en = max(st + 0.01, float(end_s))
        r = max(0.005, float(ramp_s))
        prev_b = [p[0] for p in pts if p[0] < st - 1e-4]
        next_a = [p[0] for p in pts if p[0] > en + 1e-4]
        t_pre = max(0.0, st - max(0.002, min(r, 0.5 * (st - max(prev_b))) if prev_b else r))
        t_post = en + max(0.002, min(r, 0.5 * (min(next_a) - en)) if next_a else r)
        at_st = [p for p in pts if abs(p[0] - st) <= 1e-4]
        at_en = [p for p in pts if abs(p[0] - en) <= 1e-4]

        new_pts = [p for p in pts if p[0] < st - 1e-4 and (p[0] < t_pre - 1e-6 or at_st)]
        if len(at_st) >= 2:
            new_pts += [*at_st[:-1], (at_st[-1][0], _xform(at_st[-1][1]), at_st[-1][2], at_st[-1][3])]
        elif at_st:
            if st > 1e-4:
                new_pts.append((t_pre, eval_env_simple(pts3, t_pre, side="left"), 0, ""))
            new_pts.append((at_st[0][0], _xform(at_st[0][1]), at_st[0][2], at_st[0][3]))
        else:
            if st > 1e-4:
                new_pts.append((t_pre, eval_env_simple(pts3, t_pre, side="left"), 0, ""))
            new_pts.append((st, _xform(eval_env_simple(pts3, st, side="right")), 0, ""))

        inner = zeros = 0
        for p in pts:
            if st + 1e-4 < p[0] < en - 1e-4:
                zeros += int(bool(preserve_silence and p[1] <= 1e-5))
                new_pts.append((p[0], _xform(p[1]), p[2], p[3]))
                inner += 1
        if len(at_en) >= 2:
            new_pts += [(at_en[0][0], _xform(at_en[0][1]), at_en[0][2], at_en[0][3]), *at_en[1:]]
        elif at_en:
            new_pts += [(at_en[0][0], _xform(at_en[0][1]), at_en[0][2], at_en[0][3]), (t_post, eval_env_simple(pts3, t_post, side="right"), 0, "")]
        else:
            new_pts += [(en, _xform(eval_env_simple(pts3, en, side="left")), 0, ""), (t_post, eval_env_simple(pts3, t_post, side="right"), 0, "")]
        new_pts.extend(p for p in pts if p[0] > en + 1e-4 and (p[0] > t_post + 1e-6 or at_en))

        body = [pt_indent + f"PT {t:.6f} {v:.8f} {sh}{ex}".encode("ascii") + eol for t, v, sh, ex in new_pts]
        self.replace_span(env_byte_start, env_byte_end, b"".join([*header_lines, *body, lines[-1]]))
        return {"orig_points": len(pts), "new_points": len(new_pts), "transformed_inner_points": inner, "preserved_silence_points": zeros, "preserve_silence": preserve_silence, "range": [round(st, 3), round(en, 3)], "mode": mode, "value": value}

    def set_mute_with_fade(self, idx: RppIndex, track_idx: int, active_windows: Sequence[tuple[float, float]], fade_ms: float = 40.0, mute_pad_ms: float = 10.0, level_db: float = 0.0) -> dict[str, Any]:
        if track_idx <= 0:
            raise ValueError("set_mute_with_fade applies to non-Master tracks (track_idx > 0).")
        wins = sorted((max(0.0, float(a)), max(0.0, float(b))) for a, b in active_windows if float(b) > float(a))
        if not wins:
            raise ValueError("active_windows must contain at least one valid [start_s, end_s] pair.")
        fade_s, pad_s = max(0.005, float(fade_ms) / 1000.0), max(0.005, float(mute_pad_ms) / 1000.0)
        mute_pts, vol_pts = build_gate_fade_pts(wins, fade_s, pad_s, 10.0 ** (float(level_db) / 20.0), 0.0, 1.0)
        t = idx.get_track_map()[track_idx]
        envs = idx.get_envelopes_for_tracks([track_idx], active_only=False)
        ex_m = next((e for e in envs if e["env_type"] == "MUTEENV"), None)
        ex_v = next((e for e in envs if e["env_type"] in ("VOLENV2", "VOLENV")), None)
        for ex, blk in ((ex_m, build_volenv_block(mute_pts, "MUTEENV", eol=self.eol)), (ex_v, build_volenv_block(vol_pts, "VOLENV2", eol=self.eol))):
            self.replace_span(ex["byte_start"], ex["byte_end"], blk) if ex else self.insert_track_envelope(t["byte_start"], t["byte_end"], blk)
        return {"track_idx": track_idx, "windows": [[round(a, 3), round(b, 3)] for a, b in wins], "fade_ms": round(fade_s * 1000.0, 1), "mute_pad_ms": round(pad_s * 1000.0, 1), "level_db": level_db, "replaced_existing_mute": bool(ex_m), "replaced_existing_vol": bool(ex_v)}

    def set_bypass_with_fade(self, idx: RppIndex, fx: dict[str, Any], active_windows: Sequence[tuple[float, float]], fade_ms: float = 40.0, bypass_pad_ms: float = 10.0, bypass_param_idx: str | None = None, wet_param_idx: str | None = None) -> dict[str, Any]:
        wins = sorted((max(0.0, float(a)), max(0.0, float(b))) for a, b in active_windows if float(b) > float(a))
        if not wins:
            raise ValueError("active_windows must contain at least one valid [start_s, end_s] pair.")
        byp_idx, wet_idx = bypass_param_idx, wet_param_idx
        if byp_idx is None or wet_idx is None:
            if "reaeq" in fx["name"].lower():
                nb = len(decode_reaeq_chunk(self.src_path, fx["byte_start"], fx["byte_end"]))
                byp_idx, wet_idx = (byp_idx or f"{3 * nb + 1}:bypass", wet_idx or f"{3 * nb + 2}:wet") if nb > 0 else (byp_idx, wet_idx)
            elif fx["plugin_type"] == "JS":
                defs = parse_jsfx_slider_defs(fx["js_path"] or fx["name"], search_path=self.search_path)
                k = len(defs) if defs else len([x for x in (fx["js_sliders"] or "").split() if x != "-"])
                byp_idx, wet_idx = byp_idx or f"{k}:bypass", wet_idx or f"{k + 1}:wet"
            else:
                for e in idx.get_all_envelopes(active_only=False):
                    if e["fx_id"] == fx["id"] and e["param_idx"]:
                        byp_idx = e["param_idx"] if (e["param_idx"].endswith(":bypass") and not byp_idx) else byp_idx
                        wet_idx = e["param_idx"] if (e["param_idx"].endswith(":wet") and not wet_idx) else wet_idx
        if not byp_idx or not wet_idx:
            raise ValueError(f"Cannot infer :bypass/:wet param indices for {fx['name']!r}.")
        fade_s, pad_s = max(0.005, float(fade_ms) / 1000.0), max(0.005, float(bypass_pad_ms) / 1000.0)
        byp_pts, wet_pts = build_gate_fade_pts(wins, fade_s, pad_s, 1.0, 1.0, 0.0)
        indent = "    " if fx["track_idx"] == 0 else "      "
        fx_envs = [e for e in idx.get_all_envelopes(active_only=False) if e["fx_id"] == fx["id"]]
        self.insert_parmenv(fx["byte_end"], byp_idx, byp_pts, label=f"Bypass / {fx['name']}", indent=indent, existing_env=next((e for e in fx_envs if (e["param_idx"] or "").endswith(":bypass")), None))
        self.insert_parmenv(fx["byte_end"], wet_idx, wet_pts, label=f"Wet / {fx['name']}", indent=indent, existing_env=next((e for e in fx_envs if (e["param_idx"] or "").endswith(":wet")), None))
        return {"fx": f"#{fx['slot_idx'] + 1} {fx['name']}", "bypass_param": byp_idx, "wet_param": wet_idx, "windows": [[round(a, 3), round(b, 3)] for a, b in wins], "fade_ms": round(fade_s * 1000.0, 1)}

    def edit_reaeq_band(self, fx_byte_start: int, fx_byte_end: int, band_num: int, freq_hz: float | None = None, gain_db: float | None = None, bw_oct: float | None = None, enabled: bool | None = None, band_type: int | str | None = None) -> dict[str, Any]:
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        s_li, e_li, repl, info = patch_reaeq_band_bytes(lines, band_num, freq_hz=freq_hz, gain_db=gain_db, bw_oct=bw_oct, enabled=enabled, band_type=band_type)
        offs = _line_offsets(lines)
        self.replace_span(fx_byte_start + offs[s_li], fx_byte_start + offs[e_li], repl)
        return info

    def edit_reacomp(self, fx_byte_start: int, fx_byte_end: int, thresh_db: float | None = None, ratio: float | None = None, attack_ms: float | None = None, release_ms: float | None = None, wet_db: float | None = None, dry_db: float | None = None, detector_input: int | str | None = None) -> dict[str, Any]:
        lines = self._read_span(fx_byte_start, fx_byte_end).splitlines(keepends=True)
        s_li, e_li, repl, info = patch_reacomp_bytes(lines, thresh_db=thresh_db, ratio=ratio, attack_ms=attack_ms, release_ms=release_ms, wet_db=wet_db, dry_db=dry_db, detector_input=detector_input)
        offs = _line_offsets(lines)
        self.replace_span(fx_byte_start + offs[s_li], fx_byte_start + offs[e_li], repl)
        return info

    def edit_send(self, dst_track_byte_start: int, dst_track_byte_end: int, src_idx: int, vol_db: float | None = None, muted: bool | None = None, mode: int | None = None) -> dict[str, Any]:
        buf, target_src0, pos = self._read_span(dst_track_byte_start, min(dst_track_byte_end, dst_track_byte_start + 16384)), str(src_idx - 1), 0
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
                    self.replace_span(dst_track_byte_start + pos, dst_track_byte_start + pos + len(ln), _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln))
                    return {"src_idx": src_idx, "mode": int(parts[2]), "muted": parts[5] == "1", "vol_lin": float(parts[3])}
            pos += len(ln)
        raise ValueError(f"No AUXRECV from track #{src_idx} found in {dst_track_byte_start}..{dst_track_byte_end}")

    def add_send(self, dst_track_idx: int, dst_track_byte_start: int, dst_track_byte_end: int, src_idx: int, vol_db: float = 0.0, mode: int = 0, src_chan: int = 0, dst_chan: int = 0, muted: bool = False) -> dict[str, Any]:
        buf = self._read_span(dst_track_byte_start, min(dst_track_byte_end, dst_track_byte_start + 16384))
        req_ch = max(2, int(dst_chan) + 2) + (max(2, int(dst_chan) + 2) % 2)
        nchan_end = fx_start = None
        indent, pos = b"    ", 0
        for ln in buf.splitlines(keepends=True):
            s = ln.lstrip(b" \t")
            if s.startswith(b"NCHAN "):
                indent = _indent_of(ln)
                parts = s.decode("ascii", errors="ignore").strip().split()
                if (int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 2) < req_ch and dst_track_idx not in self._nchan_bumped:
                    self.replace_span(dst_track_byte_start + pos, dst_track_byte_start + pos + len(ln), indent + f"NCHAN {req_ch}".encode("ascii") + self.eol_bytes)
                    self._nchan_bumped.add(dst_track_idx)
                nchan_end = dst_track_byte_start + pos + len(ln)
            elif s.startswith(b"<FXCHAIN"):
                fx_start = dst_track_byte_start + pos
                break
            pos += len(ln)
        ins_off = nchan_end if nchan_end is not None else (fx_start if fx_start is not None else dst_track_byte_start + pos)
        self.insert_at(ins_off, indent + f"AUXRECV {int(src_idx) - 1} {int(mode)} {_db_to_lin_str(vol_db)} 0 {int(muted)} 0 0 {int(src_chan)} {int(dst_chan)} -1:U 0 -1 ''".encode("ascii") + self.eol_bytes)
        return {"src_idx": int(src_idx), "dst_idx": int(dst_track_idx), "vol_db": round(float(vol_db), 2), "mode": int(mode), "src_chan": int(src_chan), "dst_chan": int(dst_chan)}

    def set_item_fades(self, item_byte_start: int, item_byte_end: int, fadein_s: float | None = None, fadeout_s: float | None = None) -> None:
        pos = 0
        for ln in self._read_span(item_byte_start, min(item_byte_end, item_byte_start + 4096)).splitlines(keepends=True):
            s = ln.lstrip(b" \t")
            for val, tag in ((fadein_s, b"FADEIN "), (fadeout_s, b"FADEOUT ")):
                if val is not None and s.startswith(tag):
                    parts = s.decode("ascii", errors="ignore").strip().split()
                    if len(parts) >= 3:
                        parts[2] = f"{max(0.0, float(val)):.6g}"
                        self.replace_span(item_byte_start + pos, item_byte_start + pos + len(ln), _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln))
            pos += len(ln)

    def set_item_take_vol(self, item_byte_start: int, item_byte_end: int, take_vol_db: float | None = None, take_pan: float | None = None) -> None:
        lines = self._read_span(item_byte_start, item_byte_end).splitlines(keepends=True)
        take_starts, active = [0], 0
        for li, ln in enumerate(lines):
            s = ln.strip()
            if s == b"TAKE" or s.startswith(b"TAKE "):
                take_starts.append(li)
                active = len(take_starts) - 1 if b"SEL" in s.split() else active
        sec_s, sec_e, offs = take_starts[active], take_starts[active + 1] if active + 1 < len(take_starts) else len(lines), _line_offsets(lines)
        for li in range(sec_s, sec_e):
            ln, s = lines[li], lines[li].lstrip(b" \t")
            if s.startswith(b"TAKEVOLPAN "):
                parts = s.decode("ascii", errors="ignore").strip().split()
                if len(parts) >= 3:
                    parts[1] = f"{max(-1.0, min(1.0, float(take_pan))):.6g}" if take_pan is not None else parts[1]
                    parts[2] = _db_to_lin_str(take_vol_db) if take_vol_db is not None else parts[2]
                    self.replace_span(item_byte_start + offs[li], item_byte_start + offs[li + 1], _indent_of(ln) + " ".join(parts).encode("ascii") + _eol_of(ln))
                    return
        pan_v, vol_s = (0.0 if take_pan is None else max(-1.0, min(1.0, float(take_pan)))), ("1" if take_vol_db is None else _db_to_lin_str(take_vol_db))
        for li in range(sec_s, sec_e):
            if lines[li].lstrip(b" \t").startswith(b"<SOURCE "):
                self.insert_at(item_byte_start + offs[li], _indent_of(lines[li]) + f"TAKEVOLPAN {pan_v:.6g} {vol_s} -1".encode("ascii") + _eol_of(lines[li]))
                return
        raise ValueError(f"Could not find TAKEVOLPAN or <SOURCE in item {item_byte_start}..{item_byte_end}")

    def configure_render(self, idx: RppIndex, out_dir: str, pattern: str, start_s: float, end_s: float, mode: str = "master", tail_ms: int = 2000, fmt: str = "wav24", selected_track_idxs: Sequence[int] | None = None) -> dict[str, Any]:
        if mode not in RENDER_STEMS_MODES:
            raise ValueError(f"Invalid render mode {mode!r}; must be one of {sorted(RENDER_STEMS_MODES)}")
        stems_val = RENDER_STEMS_MODES[mode]
        if stems_val != 0 and not selected_track_idxs:
            raise ValueError(f"Render mode {mode!r} requires at least one selected track.")
        if end_s <= start_s:
            raise ValueError(f"Invalid render range: start_s={start_s} >= end_s={end_s}")
        cfg_b64 = RENDER_CFG_WAV32 if fmt.lower() in ("wav32", "32", "float32") else RENDER_CFG_WAV24
        q = lambda s: f'"{s}"' if (" " in s or s == "" or '"' in s) else s  # noqa: E731
        updates = {
            b"RENDER_FILE ": f"RENDER_FILE {q(out_dir)}".encode("utf-8"), b"RENDER_PATTERN ": f"RENDER_PATTERN {q(pattern)}".encode("utf-8"),
            b"RENDER_FMT ": b"RENDER_FMT 0 2 0", b"RENDER_1X ": b"RENDER_1X 0",
            b"RENDER_RANGE ": f"RENDER_RANGE 0 {start_s:.6f} {end_s:.6f} 0 {int(tail_ms)}".encode("ascii"), b"RENDER_STEMS ": f"RENDER_STEMS {stems_val}".encode("ascii"),
        }
        lines = self._read_span(0, min(self.src_path.stat().st_size, 65536)).splitlines(keepends=True)
        pos, li, seen, cfg_done = 0, 0, set(), False
        while li < len(lines):
            ln, st = lines[li], lines[li].lstrip(b" \t")
            ind, eol = _indent_of(ln), _eol_of(ln)
            hit = next(((k, v) for k, v in updates.items() if st.startswith(k)), None)
            if hit:
                self.replace_span(pos, pos + len(ln), ind + hit[1] + eol)
                seen.add(hit[0])
            elif st.startswith(b"<RENDER_CFG"):
                bs, be = pos, pos + len(ln)
                li += 1
                while li < len(lines):
                    be += len(lines[li])
                    if lines[li].strip() == b">":
                        break
                    li += 1
                self.replace_span(bs, be, ind + b"<RENDER_CFG" + eol + ind + b"  " + cfg_b64.encode("ascii") + eol + ind + b">" + eol)
                cfg_done, pos, li = True, be, li + 1
                continue
            pos, li = pos + len(ln), li + 1
        missing = [b"  " + v + self.eol_bytes for k, v in updates.items() if k not in seen]
        if not cfg_done:
            missing.append(b"  <RENDER_CFG" + self.eol_bytes + b"    " + cfg_b64.encode("ascii") + self.eol_bytes + b"  >" + self.eol_bytes)
        if missing and lines:
            self.insert_at(len(lines[0]), b"".join(missing))
        sel_set = set(selected_track_idxs or [])
        if selected_track_idxs is not None or stems_val != 0:
            for t in idx.get_tracks():
                self.set_track_selection(t["byte_start"], t["byte_end"], t["idx"] in sel_set)
        return {"mode": mode, "render_stems": stems_val, "out_dir": out_dir, "pattern": pattern, "start_s": round(start_s, 3), "end_s": round(end_s, 3), "tail_ms": int(tail_ms), "fmt": "wav32" if cfg_b64 == RENDER_CFG_WAV32 else "wav24", "render_cfg_b64": cfg_b64, "selected_tracks": sorted(sel_set)}

    def remap_media_paths(self, prefix_map: dict[str, str] | None = None, relative_media_root: str | None = None) -> dict[str, int]:
        if not prefix_map and not relative_media_root:
            return {"remapped_absolute": 0, "absolutized_relative": 0}
        remapped_abs = absolutized_rel = 0
        pairs, rel_root = [(k, v) for k, v in (prefix_map or {}).items() if k], (relative_media_root.rstrip("/\\") if relative_media_root else None)
        with open(self.src_path, "rb") as f:
            off = 0
            for raw_ln in f:
                st = raw_ln.lstrip(b" \t")
                if st.startswith(b"FILE "):
                    toks = split_rpp_tokens(st.decode("utf-8", errors="replace").strip())
                    if len(toks) >= 2 and toks[1]:
                        fp, is_abs = toks[1], (toks[1].startswith("/") or (len(toks[1]) >= 2 and toks[1][1] == ":"))
                        new_fp = fp
                        if not is_abs and rel_root:
                            new_fp, absolutized_rel = f"{rel_root}/{fp.lstrip('./')}", absolutized_rel + 1
                        elif is_abs and pairs:
                            for old_p, new_p in pairs:
                                new_fp = new_fp.replace(old_p, new_p)
                            remapped_abs += int(new_fp != fp)
                        if new_fp != fp:
                            rest = (" " + " ".join(toks[2:])) if len(toks) > 2 else ""
                            q_fp = f'"{new_fp}"' if (" " in new_fp or '"' in new_fp or new_fp != fp) else new_fp
                            self.replace_span(off, off + len(raw_ln), _indent_of(raw_ln) + f"FILE {q_fp}{rest}".encode("utf-8") + _eol_of(raw_ln))
                off += len(raw_ln)
        return {"remapped_absolute": remapped_abs, "absolutized_relative": absolutized_rel}

    def save_copy(self, dst_path: str | Path) -> Path:
        dst = Path(dst_path).expanduser().resolve()
        if self.policy.no_overwrite_source and dst == self.src_path:
            raise ValueError("Refusing to overwrite original .rpp in place — specify a new output path.")
        if self.policy.is_path_protected(dst):
            raise ValueError(f"Refusing to write to protected path: {dst}")
        return splice_rpp_byte_spans(self.src_path, dst, self._edits, validate=True)


__all__ = ["BlastRadiusError", "RppPatcher", "validate_rpp_balance"]
