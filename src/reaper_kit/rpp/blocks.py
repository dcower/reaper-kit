"""Lossless REAPER .rpp block builders and render configuration constants (pure stdlib)."""

from __future__ import annotations

import base64
import math
import struct
from collections.abc import Sequence
from typing import Any

from ..config import JsfxSearchPath
from .decoders_jsfx import parse_jsfx_slider_defs
from .tokens import detect_eol, encode_b64_lines, extract_b64_subblock_spans, new_guid

# Empirically verified REAPER 7.x <RENDER_CFG> WAV base64 tokens.
RENDER_CFG_WAV24 = "ZXZhdxgAAA=="
RENDER_CFG_WAV32 = "ZXZhdyAAAA=="

# Verified valid RENDER_STEMS values (avoid 2 or 131, which trigger empty-render errors).
RENDER_STEMS_MODES: dict[str, int] = {
    "master": 0,  # Master mix only
    "master+stems": 1,  # Master mix + selected track stems (pre-master)
    "stems": 3,  # Selected track stems ONLY (pre-master, bypasses master FX)
    "via-master": 128,  # Selected track stems ONLY routed through Master FX
}

REAEQ_TYPE_MAP: dict[str, int] = {
    "ls": 0,
    "lowshelf": 0,
    "low_shelf": 0,
    "hs": 1,
    "highshelf": 1,
    "high_shelf": 1,
    "lpf": 3,
    "lowpass": 3,
    "hpf": 4,
    "highpass": 4,
    "allpass": 5,
    "notch": 6,
    "bandpass": 7,
    "band": 8,
    "bell": 8,
    "peak": 8,
}

# Re-export EOL/GUID helpers for convenience.
__all__ = [
    "REAEQ_TYPE_MAP",
    "RENDER_CFG_WAV24",
    "RENDER_CFG_WAV32",
    "RENDER_STEMS_MODES",
    "build_gate_fade_pts",
    "build_jsfx_block",
    "build_parmenv_block",
    "build_reaeq_block",
    "build_volenv_block",
    "detect_eol",
    "make_muted_track_stub",
    "new_guid",
    "patch_reacomp_bytes",
    "patch_reaeq_band_bytes",
    "wet_range_points",
    "wrap_fxchain_block",
]


def wet_range_points(
    start_s: float,
    end_s: float,
    ramp_s: float = 0.05,
    inward: bool = True,
) -> list[tuple[float, float, int]]:
    """Build monotonic WET automation points that are 0.0 outside [start_s, end_s] and 1.0 inside.

    When ``inward=True`` (default), ramps stay strictly inside ``[start_s, end_s]`` and clamp to
    ``0.45 * (end_s - start_s)`` on short windows so timestamps never collide or bleed outside.
    """
    st = max(0.0, float(start_s))
    en = max(st + 0.01, float(end_s))
    r = max(0.0, float(ramp_s))
    dur = en - st
    pts: list[tuple[float, float, int]] = []

    if inward:
        r_eff = r if dur > 2.0 * r else 0.45 * dur
        r_eff = max(min(r_eff, 0.45 * dur), min(0.005, 0.25 * dur))
        if st > 0.0:
            pts.append((0.0, 0.0, 0))
            pts.append((st, 0.0, 0))
            pts.append((st + r_eff, 1.0, 0))
        else:
            pts.append((0.0, 1.0, 0))
        pts.append((en - r_eff, 1.0, 0))
        pts.append((en, 0.0, 0))
        return pts

    if st > 0.0:
        pts.append((0.0, 0.0, 0))
        pre = max(0.0, st - r)
        if pre > 1e-4:
            pts.append((pre, 0.0, 0))
    pts.append((st, 1.0, 0))
    pts.append((en, 1.0, 0))
    pts.append((en + max(r, 0.005), 0.0, 0))
    return pts


def build_parmenv_block(
    param_idx_str: str,
    points: Sequence[tuple[float, float, int]],
    label: str = "",
    min_v: float = 0.0,
    max_v: float = 1.0,
    mid_v: float = 0.5,
    indent: str = "    ",
    eol: str = "\n",
) -> bytes:
    """Build a valid REAPER FX parameter automation envelope (``<PARMENV ...>``)."""
    lbl_part = f' "{label}"' if label else ""
    lines = [
        f"{indent}<PARMENV {param_idx_str} {min_v:g} {max_v:g} {mid_v:g}{lbl_part}",
        f"{indent}  EGUID {new_guid()}",
        f"{indent}  ACT 1 -1",
        f"{indent}  VIS 1 1 1",
        f"{indent}  LANEHEIGHT 0 0",
        f"{indent}  ARM 0",
        f"{indent}  DEFSHAPE 0 -1 -1",
    ]
    for t, v, sh in points:
        lines.append(f"{indent}  PT {t:.6f} {v:.8f} {sh}")
    lines.append(f"{indent}>")
    return (eol.join(lines) + eol).encode("utf-8")


def build_volenv_block(
    points: Sequence[tuple[float, float, int]],
    env_tag: str = "VOLENV2",
    indent: str = "    ",
    eol: str = "\n",
) -> bytes:
    """Build a valid REAPER track automation envelope (``<VOLENV2``, ``<PANENV2``, ``<MUTEENV``)."""
    lines = [
        f"{indent}<{env_tag}",
        f"{indent}  EGUID {new_guid()}",
        f"{indent}  ACT 1 -1",
        f"{indent}  VIS 1 1 1",
        f"{indent}  LANEHEIGHT 0 0",
        f"{indent}  ARM 0",
        f"{indent}  DEFSHAPE 0 -1 -1",
    ]
    for t, v, sh in points:
        lines.append(f"{indent}  PT {t:.6f} {v:.8f} {sh}")
    lines.append(f"{indent}>")
    return (eol.join(lines) + eol).encode("utf-8")


def _resolve_jsfx_slider_count(
    js_path: str,
    sliders: Sequence[float | str],
    num_sliders: int | None,
    search_path: JsfxSearchPath | None,
) -> int:
    if num_sliders is not None:
        return int(num_sliders)
    defs = parse_jsfx_slider_defs(js_path, search_path=search_path)
    return len(defs) if defs else len(sliders)


def build_jsfx_block(
    js_path: str,
    sliders: Sequence[float | str],
    custom_name: str = "",
    bypassed: bool = False,
    wet: float = 1.0,
    wet_range: tuple[float, float] | None = None,
    wet_ramp_s: float = 0.05,
    num_sliders: int | None = None,
    indent: str = "    ",
    eol: str = "\n",
    *,
    search_path: JsfxSearchPath | None = None,
) -> bytes:
    """Build a valid REAPER FXCHAIN ``<JS ...>`` entry with optional region-scoped WET PARMENV."""
    padded: list[str] = [str(s) for s in sliders]
    while len(padded) < 64:
        padded.append("-")
    slider_str = " ".join(padded)
    byp = 1 if bypassed else 0
    lines = [
        f"{indent}BYPASS {byp} 0 0",
        f'{indent}<JS {js_path} "{custom_name}"',
        f"{indent}  {slider_str}",
        f"{indent}>",
    ]
    if wet_range is not None:
        lines.append(f"{indent}WET 0 0")
    elif abs(wet - 1.0) > 1e-4:
        lines.append(f"{indent}WET {wet:.6f}")
    lines.append(f"{indent}FLOATPOS 0 0 0 0")
    lines.append(f"{indent}FXID {new_guid()}")
    out = (eol.join(lines) + eol).encode("utf-8")

    if wet_range is not None:
        k = _resolve_jsfx_slider_count(js_path, sliders, num_sliders, search_path)
        wet_param = f"{k + 1}:wet"
        lbl = f"Wet / {custom_name or js_path}"
        pts = wet_range_points(wet_range[0], wet_range[1], ramp_s=wet_ramp_s)
        out += build_parmenv_block(wet_param, pts, label=lbl, indent=indent, eol=eol)
    return out


def build_reaeq_block(
    bands: Sequence[dict[str, Any]],
    custom_name: str = "Alchemist EQ",
    bypassed: bool = False,
    wet: float = 1.0,
    wet_range: tuple[float, float] | None = None,
    wet_ramp_s: float = 0.05,
    indent: str = "    ",
    eol: str = "\n",
) -> bytes:
    """Build a valid native REAPER ReaEQ VST2 chunk with optional region-scoped WET PARMENV.

    Each band dict accepts ``type`` (int or name like ``bell``/``hpf``/``hs``), ``freq_hz``,
    ``gain_db``, ``bw_oct``, and ``enabled``.
    """
    state = bytearray(struct.pack("<2i", 33, len(bands)))
    for b in bands:
        raw_t = b.get("type", 8)
        btype = REAEQ_TYPE_MAP.get(str(raw_t).lower(), 8) if isinstance(raw_t, str) else int(raw_t)
        enabled = 1 if b.get("enabled", True) else 0
        freq = float(b["freq_hz"])
        gain_lin = 10.0 ** (float(b.get("gain_db", 0.0)) / 20.0)
        bw = float(b.get("bw_oct", 1.0))
        state += struct.pack("<2i3dB", btype, enabled, freq, gain_lin, bw, 1)
    # Native tail: int 1, int 1, double global gain (1.0), int 0, UI ints (596, 368, 2).
    state += struct.pack("<2i", 1, 1) + struct.pack("<d", 1.0) + struct.pack("<4i", 0, 596, 368, 2)
    header = struct.pack(
        "<15i", 1919247729, -17998098, 2, 1, 0, 2, 0, 2, 1, 0, 2, 0, len(state), 1, 1048576
    )
    trailer = b"\x00Program 1\x00\x10\x00\x00\x00"
    st_b64 = base64.b64encode(bytes(state)).decode("ascii")
    wrapped = [base64.b64encode(header).decode("ascii")]
    wrapped += [st_b64[i : i + 128] for i in range(0, len(st_b64), 128)]
    wrapped.append(base64.b64encode(trailer).decode("ascii"))
    byp = 1 if bypassed else 0
    lines = [
        f"{indent}BYPASS {byp} 0 0",
        f'{indent}<VST "VST: ReaEQ (Cockos)" reaeq.vst.dylib 0 "{custom_name}" 1919247729<56535472656571726561657100000000> ""',
    ]
    lines.extend(f"{indent}  {w}" for w in wrapped)
    lines.append(f"{indent}>")
    if wet_range is not None:
        lines.append(f"{indent}WET 0 0")
    elif abs(wet - 1.0) > 1e-4:
        lines.append(f"{indent}WET {wet:.6f}")
    lines.extend(
        [
            f"{indent}FLOATPOS 0 0 0 0",
            f"{indent}FXID {new_guid()}",
        ]
    )
    out = (eol.join(lines) + eol).encode("utf-8")

    if wet_range is not None:
        wet_param = f"{3 * len(bands) + 2}:wet"
        pts = wet_range_points(wet_range[0], wet_range[1], ramp_s=wet_ramp_s)
        out += build_parmenv_block(
            wet_param, pts, label=f"Wet / {custom_name}", indent=indent, eol=eol
        )
    return out


def wrap_fxchain_block(fx_bytes: bytes, eol: str = "\n") -> bytes:
    """Wrap one or more FX block payloads in a minimal ``<FXCHAIN> ... >`` container."""
    header = (
        f"    <FXCHAIN{eol}"
        f"      WNDRECT 0 0 0 0{eol}"
        f"      SHOW 0{eol}"
        f"      LASTSEL 0{eol}"
        f"      DOCKED 0{eol}"
        f"      BYPASS 0 0 0{eol}"
    ).encode()
    return header + fx_bytes + f"    >{eol}".encode()


def make_muted_track_stub(raw_track: bytes, eol: bytes) -> bytes:
    """Replace an unused track's items/FX with a minimal muted stub preserving NAME, ISBUS, TRACKID."""
    lines = raw_track.splitlines(keepends=True)
    header = lines[0] if lines else (b"  <TRACK" + eol)
    closing = lines[-1] if lines else (b"  >" + eol)
    keep: list[bytes] = [header]
    has_isbus = False
    has_trackid = False
    for ln in lines[1:80]:
        s = ln.lstrip(b" \t")
        if s.startswith(b"NAME "):
            keep.append(ln)
        elif s.startswith(b"ISBUS "):
            keep.append(ln)
            has_isbus = True
        elif s.startswith(b"TRACKID "):
            keep.append(ln)
            has_trackid = True
        elif s.startswith((b"<FXCHAIN", b"<ITEM", b"<VOLENV")):
            break
    keep.append(b"    VOLPAN 1 0 -1 -1 1" + eol)
    keep.append(b"    MUTESOLO 1 0 0" + eol)
    keep.append(b"    SEL 0" + eol)
    if not has_isbus:
        keep.append(b"    ISBUS 0 0" + eol)
    keep.append(b"    MAINSEND 0 0" + eol)
    if not has_trackid:
        keep.append(b"    TRACKID " + new_guid().encode("ascii") + eol)
    keep.append(closing)
    return b"".join(keep)


_DET_NAME_MAP: dict[str, int] = {
    "main": 0,
    "main l+r": 0,
    "main l": 1,
    "aux": 2,
    "aux l+r": 2,
    "sidechain": 2,
    "main r": 3,
    "aux l": 4,
    "aux r": 5,
}


def build_gate_fade_pts(
    wins: Sequence[tuple[float, float]],
    fade_s: float,
    pad_s: float,
    on_val: float,
    off_gate: float,
    on_gate: float,
) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, int]]]:
    """Build paired step-gate and linear-fade envelope point lists for active windows."""
    gate: list[tuple[float, float, int]] = [(0.0, off_gate, 1)] if wins[0][0] > pad_s + 1e-4 else []
    fade: list[tuple[float, float, int]] = [(0.0, 0.0, 0)] if wins[0][0] > pad_s + 1e-4 else []
    for a, b in wins:
        tu, tfi = max(0.0, a - pad_s), min(b, a + fade_s)
        tfo, tm = max(tfi, b - fade_s), b + pad_s
        gate.extend([(tu, on_gate, 1), (tm, off_gate, 1)])
        fade.append((tu, 0.0, 0))
        if a > tu + 1e-5:
            fade.append((a, 0.0, 0))
        fade.append((tfi, on_val, 0))
        if tfo > tfi + 1e-5:
            fade.append((tfo, on_val, 0))
        fade.extend([(b, 0.0, 0), (tm, 0.0, 0)])
    return gate, fade


def patch_reaeq_band_bytes(
    lines: list[bytes],
    band_num: int,
    *,
    freq_hz: float | None = None,
    gain_db: float | None = None,
    bw_oct: float | None = None,
    enabled: bool | None = None,
    band_type: int | str | None = None,
) -> tuple[int, int, bytes, dict[str, Any]]:
    """Patch one 1-indexed Cockos ReaEQ band in-place; return ``(s_li, e_li, replacement, info)``."""
    if len(lines) < 3:
        raise ValueError("Invalid ReaEQ FX chunk")
    eol = b"\r\n" if lines[0].endswith(b"\r\n") else b"\n"
    body_indent = lines[1][: len(lines[1]) - len(lines[1].lstrip(b" \t"))]
    blocks = extract_b64_subblock_spans(lines)
    if not blocks:
        raise ValueError("No base64 payload in ReaEQ chunk")
    raw = bytearray(b"".join(b[2] for b in blocks))
    found_off, nb = -1, 0
    for off in range(0, min(96, len(raw) - 8), 4):
        ver, n_cand = struct.unpack_from("<2i", raw, off)
        if ver == 33 and 1 <= n_cand <= 24 and off + 8 + n_cand * 33 <= len(raw) + 64:
            found_off, nb = off, n_cand
            break
    if found_off < 0 or not 1 <= band_num <= nb:
        raise ValueError(f"ReaEQ band_num {band_num} invalid (found_off={found_off}, nb={nb})")
    pos = found_off + 8 + (band_num - 1) * 33
    ct, ce, cf, cg, cbw, clog = struct.unpack_from("<2i3dB", raw, pos)
    nt = (
        (
            REAEQ_TYPE_MAP.get(str(band_type).lower(), ct)
            if isinstance(band_type, str)
            else int(band_type)
        )
        if band_type is not None
        else ct
    )
    ne = (1 if enabled else 0) if enabled is not None else ce
    nf = float(freq_hz) if freq_hz is not None else cf
    ng = (10.0 ** (float(gain_db) / 20.0)) if gain_db is not None else cg
    nbw = float(bw_oct) if bw_oct is not None else cbw
    struct.pack_into("<2i3dB", raw, pos, nt, ne, nf, ng, nbw, clog)
    info = {
        "band": band_num,
        "freq_hz": round(nf, 1),
        "gain_db": round(20.0 * math.log10(max(ng, 1e-9)), 2),
        "bw_oct": round(nbw, 3),
        "enabled": bool(ne),
    }
    # Preserve multi-block VST2 layout (header / state / trailer) by re-encoding only
    # the sub-block(s) overlapped by the patched 33-byte band record.
    patch_end = pos + 33
    touched: list[tuple[int, int, int, int]] = []
    cur_off = 0
    for b_sli, b_eli, blk in blocks:
        b_end = cur_off + len(blk)
        if cur_off < patch_end and b_end > pos:
            touched.append((b_sli, b_eli, cur_off, b_end))
        cur_off = b_end
    s_li, e_li = touched[0][0], touched[-1][1]
    repl_parts: list[bytes] = []
    for _b_sli, _b_eli, c_start, c_end in touched:
        repl_parts.extend(encode_b64_lines(bytes(raw[c_start:c_end]), body_indent, eol))
    return s_li, e_li, b"".join(repl_parts), info


def patch_reacomp_bytes(
    lines: list[bytes],
    *,
    thresh_db: float | None = None,
    ratio: float | None = None,
    attack_ms: float | None = None,
    release_ms: float | None = None,
    wet_db: float | None = None,
    dry_db: float | None = None,
    detector_input: int | str | None = None,
) -> tuple[int, int, bytes, dict[str, Any]]:
    """Patch a Cockos ReaComp parameter float array in-place; return ``(s_li, e_li, replacement, info)``."""
    if len(lines) < 3:
        raise ValueError("Invalid ReaComp FX chunk")
    eol = b"\r\n" if lines[0].endswith(b"\r\n") else b"\n"
    body_indent = lines[1][: len(lines[1]) - len(lines[1].lstrip(b" \t"))]
    for s_li, e_li, blk in extract_b64_subblock_spans(lines):
        raw = bytearray(blk)
        if len(raw) >= 68 and raw[:4] == b"\xef\xbe\xad\xde":
            nf = (len(raw) - 8) // 4
            vals = list(struct.unpack_from(f"<{nf}f", raw, 8))
            if thresh_db is not None:
                vals[0] = 0.0 if thresh_db <= -120.0 else float(10.0 ** (thresh_db / 20.0))
            if ratio is not None:
                rf = max(1.0, float(ratio))
                vals[1] = (rf - 1.0) / 99.0 if vals[1] <= 1.0 else rf
            if attack_ms is not None:
                vals[2] = max(0.0, float(attack_ms) / 500.0)
            if release_ms is not None:
                vals[3] = max(0.0, float(release_ms) / 5000.0)
            if detector_input is not None:
                det_id = (
                    _DET_NAME_MAP.get(str(detector_input).lower(), 0)
                    if isinstance(detector_input, str)
                    else int(detector_input)
                )
                vals[8] = float(det_id) / 1024.0
            if dry_db is not None:
                vals[10] = 0.0 if dry_db <= -120.0 else float(10.0 ** (dry_db / 20.0))
            if wet_db is not None:
                vals[11] = 0.0 if wet_db <= -120.0 else float(10.0 ** (wet_db / 20.0))
            struct.pack_into(f"<{nf}f", raw, 8, *vals)
            info = {
                "thresh_db": round(20.0 * math.log10(max(vals[0], 1e-6)), 2),
                "ratio": round(1.0 + vals[1] * 99.0, 2) if vals[1] <= 1.0 else round(vals[1], 2),
                "attack_ms": round(vals[2] * 500.0, 2),
                "release_ms": round(vals[3] * 5000.0, 1),
                "detector_id": round(vals[8] * 1024),
            }
            return s_li, e_li, b"".join(encode_b64_lines(bytes(raw), body_indent, eol)), info
    raise ValueError("Could not find ReaComp marker block in FX chunk")
