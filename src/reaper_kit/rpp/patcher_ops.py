"""Envelope-region, click-free fade, render-config, and media-remap mixin for RppPatcher."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import JsfxSearchPath
from .blocks import (
    RENDER_CFG_WAV24,
    RENDER_CFG_WAV32,
    RENDER_STEMS_MODES,
    build_gate_fade_pts,
    build_volenv_block,
)
from .decoders_cockos import decode_reaeq_chunk
from .decoders_jsfx import parse_jsfx_slider_defs
from .routing import eval_env_simple
from .tokens import split_rpp_tokens

if TYPE_CHECKING:
    from .indexer import RppIndex


def _eol_of(raw: bytes) -> bytes:
    return b"\r\n" if raw.endswith(b"\r\n") else b"\n"


def _indent_of(raw: bytes) -> bytes:
    return raw[: len(raw) - len(raw.lstrip(b" \t"))]


class _RppPatcherOpsMixin:
    """High-level envelope, fade, render-setup, and media-remap edits for RppPatcher."""

    if TYPE_CHECKING:
        src_path: Path
        eol: str
        eol_bytes: bytes
        search_path: JsfxSearchPath | None

        def insert_at(self, byte_offset: int, payload: bytes) -> None: ...
        def replace_span(self, byte_start: int, byte_end: int, replacement: bytes) -> None: ...
        def _read_span(self, byte_start: int, byte_end: int) -> bytes: ...
        def insert_track_envelope(
            self, track_byte_start: int, track_byte_end: int, env_bytes: bytes
        ) -> None: ...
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
        ) -> None: ...
        def set_track_selection(
            self, track_byte_start: int, track_byte_end: int, selected: bool
        ) -> None: ...

    def edit_envelope_region(
        self,
        env_byte_start: int,
        env_byte_end: int,
        start_s: float,
        end_s: float,
        mode: str = "scale_db",
        value: float = 0.0,
        ramp_s: float = 0.05,
        preserve_silence: bool | None = None,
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
                    pts.append(
                        (
                            float(parts[1]),
                            float(parts[2]),
                            int(parts[3]) if len(parts) >= 4 else 0,
                            ex,
                        )
                    )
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
            new_pts += [
                *at_st[:-1],
                (at_st[-1][0], _xform(at_st[-1][1]), at_st[-1][2], at_st[-1][3]),
            ]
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
            new_pts += [
                (at_en[0][0], _xform(at_en[0][1]), at_en[0][2], at_en[0][3]),
                (t_post, eval_env_simple(pts3, t_post, side="right"), 0, ""),
            ]
        else:
            new_pts += [
                (en, _xform(eval_env_simple(pts3, en, side="left")), 0, ""),
                (t_post, eval_env_simple(pts3, t_post, side="right"), 0, ""),
            ]
        new_pts.extend(p for p in pts if p[0] > en + 1e-4 and (p[0] > t_post + 1e-6 or at_en))

        body = [
            pt_indent + f"PT {t:.6f} {v:.8f} {sh}{ex}".encode("ascii") + eol
            for t, v, sh, ex in new_pts
        ]
        self.replace_span(env_byte_start, env_byte_end, b"".join([*header_lines, *body, lines[-1]]))
        return {
            "orig_points": len(pts),
            "new_points": len(new_pts),
            "transformed_inner_points": inner,
            "preserved_silence_points": zeros,
            "preserve_silence": preserve_silence,
            "range": [round(st, 3), round(en, 3)],
            "mode": mode,
            "value": value,
        }

    def set_mute_with_fade(
        self,
        idx: RppIndex,
        track_idx: int,
        active_windows: Sequence[tuple[float, float]],
        fade_ms: float = 40.0,
        mute_pad_ms: float = 10.0,
        level_db: float = 0.0,
    ) -> dict[str, Any]:
        if track_idx <= 0:
            raise ValueError("set_mute_with_fade applies to non-Master tracks (track_idx > 0).")
        wins = sorted(
            (max(0.0, float(a)), max(0.0, float(b)))
            for a, b in active_windows
            if float(b) > float(a)
        )
        if not wins:
            raise ValueError(
                "active_windows must contain at least one valid [start_s, end_s] pair."
            )
        fade_s, pad_s = max(0.005, float(fade_ms) / 1000.0), max(0.005, float(mute_pad_ms) / 1000.0)
        mute_pts, vol_pts = build_gate_fade_pts(
            wins, fade_s, pad_s, 10.0 ** (float(level_db) / 20.0), 0.0, 1.0
        )
        t = idx.get_track_map()[track_idx]
        envs = idx.get_envelopes_for_tracks([track_idx], active_only=False)
        ex_m = next((e for e in envs if e["env_type"] == "MUTEENV"), None)
        ex_v = next((e for e in envs if e["env_type"] in ("VOLENV2", "VOLENV")), None)
        for ex, blk in (
            (ex_m, build_volenv_block(mute_pts, "MUTEENV", eol=self.eol)),
            (ex_v, build_volenv_block(vol_pts, "VOLENV2", eol=self.eol)),
        ):
            self.replace_span(
                ex["byte_start"], ex["byte_end"], blk
            ) if ex else self.insert_track_envelope(t["byte_start"], t["byte_end"], blk)
        return {
            "track_idx": track_idx,
            "windows": [[round(a, 3), round(b, 3)] for a, b in wins],
            "fade_ms": round(fade_s * 1000.0, 1),
            "mute_pad_ms": round(pad_s * 1000.0, 1),
            "level_db": level_db,
            "replaced_existing_mute": bool(ex_m),
            "replaced_existing_vol": bool(ex_v),
        }

    def set_bypass_with_fade(
        self,
        idx: RppIndex,
        fx: dict[str, Any],
        active_windows: Sequence[tuple[float, float]],
        fade_ms: float = 40.0,
        bypass_pad_ms: float = 10.0,
        bypass_param_idx: str | None = None,
        wet_param_idx: str | None = None,
    ) -> dict[str, Any]:
        wins = sorted(
            (max(0.0, float(a)), max(0.0, float(b)))
            for a, b in active_windows
            if float(b) > float(a)
        )
        if not wins:
            raise ValueError(
                "active_windows must contain at least one valid [start_s, end_s] pair."
            )
        byp_idx, wet_idx = bypass_param_idx, wet_param_idx
        if byp_idx is None or wet_idx is None:
            if "reaeq" in fx["name"].lower():
                nb = len(decode_reaeq_chunk(self.src_path, fx["byte_start"], fx["byte_end"]))
                byp_idx, wet_idx = (
                    (byp_idx or f"{3 * nb + 1}:bypass", wet_idx or f"{3 * nb + 2}:wet")
                    if nb > 0
                    else (byp_idx, wet_idx)
                )
            elif fx["plugin_type"] == "JS":
                defs = parse_jsfx_slider_defs(
                    fx["js_path"] or fx["name"], search_path=self.search_path
                )
                k = (
                    len(defs)
                    if defs
                    else len([x for x in (fx["js_sliders"] or "").split() if x != "-"])
                )
                byp_idx, wet_idx = byp_idx or f"{k}:bypass", wet_idx or f"{k + 1}:wet"
            else:
                for e in idx.get_all_envelopes(active_only=False):
                    if e["fx_id"] == fx["id"] and e["param_idx"]:
                        byp_idx = (
                            e["param_idx"]
                            if (e["param_idx"].endswith(":bypass") and not byp_idx)
                            else byp_idx
                        )
                        wet_idx = (
                            e["param_idx"]
                            if (e["param_idx"].endswith(":wet") and not wet_idx)
                            else wet_idx
                        )
        if not byp_idx or not wet_idx:
            raise ValueError(f"Cannot infer :bypass/:wet param indices for {fx['name']!r}.")
        fade_s, pad_s = (
            max(0.005, float(fade_ms) / 1000.0),
            max(0.005, float(bypass_pad_ms) / 1000.0),
        )
        byp_pts, wet_pts = build_gate_fade_pts(wins, fade_s, pad_s, 1.0, 1.0, 0.0)
        indent = "    " if fx["track_idx"] == 0 else "      "
        fx_envs = [e for e in idx.get_all_envelopes(active_only=False) if e["fx_id"] == fx["id"]]
        self.insert_parmenv(
            fx["byte_end"],
            byp_idx,
            byp_pts,
            label=f"Bypass / {fx['name']}",
            indent=indent,
            existing_env=dict(ex)
            if (
                ex := next((e for e in fx_envs if (e["param_idx"] or "").endswith(":bypass")), None)
            )
            is not None
            else None,
        )
        self.insert_parmenv(
            fx["byte_end"],
            wet_idx,
            wet_pts,
            label=f"Wet / {fx['name']}",
            indent=indent,
            existing_env=dict(ex_w)
            if (ex_w := next((e for e in fx_envs if (e["param_idx"] or "").endswith(":wet")), None))
            is not None
            else None,
        )
        return {
            "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
            "bypass_param": byp_idx,
            "wet_param": wet_idx,
            "windows": [[round(a, 3), round(b, 3)] for a, b in wins],
            "fade_ms": round(fade_s * 1000.0, 1),
        }

    def configure_render(
        self,
        idx: RppIndex,
        out_dir: str,
        pattern: str,
        start_s: float,
        end_s: float,
        mode: str = "master",
        tail_ms: int = 2000,
        fmt: str = "wav24",
        selected_track_idxs: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        if mode not in RENDER_STEMS_MODES:
            raise ValueError(
                f"Invalid render mode {mode!r}; must be one of {sorted(RENDER_STEMS_MODES)}"
            )
        stems_val = RENDER_STEMS_MODES[mode]
        if stems_val != 0 and not selected_track_idxs:
            raise ValueError(f"Render mode {mode!r} requires at least one selected track.")
        if end_s <= start_s:
            raise ValueError(f"Invalid render range: start_s={start_s} >= end_s={end_s}")
        cfg_b64 = (
            RENDER_CFG_WAV32 if fmt.lower() in ("wav32", "32", "float32") else RENDER_CFG_WAV24
        )

        def _quote(s: str) -> str:
            return f'"{s}"' if (" " in s or s == "" or '"' in s) else s

        updates = {
            b"RENDER_FILE ": f"RENDER_FILE {_quote(out_dir)}".encode(),
            b"RENDER_PATTERN ": f"RENDER_PATTERN {_quote(pattern)}".encode(),
            b"RENDER_FMT ": b"RENDER_FMT 0 2 0",
            b"RENDER_1X ": b"RENDER_1X 0",
            b"RENDER_RANGE ": f"RENDER_RANGE 0 {start_s:.6f} {end_s:.6f} 0 {int(tail_ms)}".encode(
                "ascii"
            ),
            b"RENDER_STEMS ": f"RENDER_STEMS {stems_val}".encode("ascii"),
        }
        lines = self._read_span(0, min(self.src_path.stat().st_size, 65536)).splitlines(
            keepends=True
        )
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
                self.replace_span(
                    bs,
                    be,
                    ind
                    + b"<RENDER_CFG"
                    + eol
                    + ind
                    + b"  "
                    + cfg_b64.encode("ascii")
                    + eol
                    + ind
                    + b">"
                    + eol,
                )
                cfg_done, pos, li = True, be, li + 1
                continue
            pos, li = pos + len(ln), li + 1
        missing = [b"  " + v + self.eol_bytes for k, v in updates.items() if k not in seen]
        if not cfg_done:
            missing.append(
                b"  <RENDER_CFG"
                + self.eol_bytes
                + b"    "
                + cfg_b64.encode("ascii")
                + self.eol_bytes
                + b"  >"
                + self.eol_bytes
            )
        if missing and lines:
            self.insert_at(len(lines[0]), b"".join(missing))
        sel_set = set(selected_track_idxs or [])
        if selected_track_idxs is not None or stems_val != 0:
            for t in idx.get_tracks():
                self.set_track_selection(t["byte_start"], t["byte_end"], t["idx"] in sel_set)
        return {
            "mode": mode,
            "render_stems": stems_val,
            "out_dir": out_dir,
            "pattern": pattern,
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "tail_ms": int(tail_ms),
            "fmt": "wav32" if cfg_b64 == RENDER_CFG_WAV32 else "wav24",
            "render_cfg_b64": cfg_b64,
            "selected_tracks": sorted(sel_set),
        }

    def remap_media_paths(
        self, prefix_map: dict[str, str] | None = None, relative_media_root: str | None = None
    ) -> dict[str, int]:
        if not prefix_map and not relative_media_root:
            return {"remapped_absolute": 0, "absolutized_relative": 0}
        remapped_abs = absolutized_rel = 0
        pairs, rel_root = (
            [(k, v) for k, v in (prefix_map or {}).items() if k],
            (relative_media_root.rstrip("/\\") if relative_media_root else None),
        )
        with open(self.src_path, "rb") as f:
            off = 0
            for raw_ln in f:
                st = raw_ln.lstrip(b" \t")
                if st.startswith(b"FILE "):
                    toks = split_rpp_tokens(st.decode("utf-8", errors="replace").strip())
                    if len(toks) >= 2 and toks[1]:
                        fp, is_abs = (
                            toks[1],
                            (toks[1].startswith("/") or (len(toks[1]) >= 2 and toks[1][1] == ":")),
                        )
                        new_fp = fp
                        if not is_abs and rel_root:
                            new_fp, absolutized_rel = (
                                f"{rel_root}/{fp.lstrip('./')}",
                                absolutized_rel + 1,
                            )
                        elif is_abs and pairs:
                            for old_p, new_p in pairs:
                                new_fp = new_fp.replace(old_p, new_p)
                            remapped_abs += int(new_fp != fp)
                        if new_fp != fp:
                            rest = (" " + " ".join(toks[2:])) if len(toks) > 2 else ""
                            q_fp = (
                                f'"{new_fp}"'
                                if (" " in new_fp or '"' in new_fp or new_fp != fp)
                                else new_fp
                            )
                            self.replace_span(
                                off,
                                off + len(raw_ln),
                                _indent_of(raw_ln)
                                + f"FILE {q_fp}{rest}".encode()
                                + _eol_of(raw_ln),
                            )
                off += len(raw_ln)
        return {"remapped_absolute": remapped_abs, "absolutized_relative": absolutized_rel}


__all__ = ["_RppPatcherOpsMixin"]
