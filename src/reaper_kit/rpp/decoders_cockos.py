"""Pure-stdlib Cockos native FX chunk decoders and digital biquad Bode response math.

Supports ReaEQ (+ RBJ biquad magnitude curve), ReaComp, ReaXcomp, ReaGate, ReaFir, and ReaTune
using Python standard library modules (`math`, `struct`) only.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .tokens import lin_to_db, read_fx_b64_blocks

REAEQ_BAND_TYPES: dict[int, str] = {
    0: "LowShelf",
    1: "HighShelf",
    2: "Band(Legacy)",
    3: "LPF",
    4: "HPF",
    5: "AllPass",
    6: "Notch",
    7: "BandPass",
    8: "Band",
    9: "Band(Alt)",
    10: "ParallelBand",
}

REAFIR_MODES: dict[int, str] = {
    0: "EQ",
    1: "Gate",
    2: "Compressor",
    3: "Convolve",
    4: "Subtract (Noise Profile)",
}

REATUNE_NOTES: tuple[str, ...] = ("A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#")
REATUNE_OVERLAPS: dict[int, str] = {0: "1x", 1: "2x", 2: "4x", 3: "8x"}
REATUNE_TABS: dict[int, str] = {0: "Tuner", 1: "AutoCorrect", 2: "ManualCorrect"}

_DETECTOR_INPUTS: dict[int, str] = {
    0: "Main L+R",
    1: "Main L",
    2: "Aux L+R (Sidechain)",
    3: "Main R",
    4: "Aux L (Sidechain)",
    5: "Aux R (Sidechain)",
}

BODE_FREQS_HZ: tuple[float, ...] = (
    30.0,
    50.0,
    80.0,
    120.0,
    200.0,
    300.0,
    500.0,
    800.0,
    1200.0,
    2000.0,
    3000.0,
    5000.0,
    7000.0,
    10000.0,
    14000.0,
    18000.0,
)


def reaeq_norm_to_hz(v: float) -> float:
    """Cockos ReaEQ normalized frequency law (0..1 -> 20..24000 Hz)."""
    v_c = max(0.0, min(1.0, float(v)))
    return round(20.0 + 23980.0 * (401.0**v_c - 1.0) / 400.0, 1)


def reaeq_norm_to_bw(v: float) -> float:
    """Cockos ReaEQ normalized bandwidth (0..1 -> 0.01..4.0 octaves; 0.5 -> 2.0 oct)."""
    v_c = max(0.0, min(1.0, float(v)))
    return round(0.01 + 3.99 * v_c, 2)


def reaeq_norm_to_db(v: float) -> float:
    """Cockos ReaEQ normalized band gain (0.25 -> 0.0 dB unity, 1.0 -> +12.0 dB, 0 -> -inf)."""
    if v <= 1e-6:
        return -120.0
    return round(20.0 * math.log10(v * 4.0), 2)


def reapitch_norm_to_st(v: float) -> float:
    """Cockos ReaPitch full-range shift (0.5 -> 0.0 st, range -24..+24 st)."""
    return round((float(v) - 0.5) * 48.0, 2)


def decode_reaeq_chunk(
    rpp_path: str | Path, byte_start: int, byte_end: int
) -> list[dict[str, Any]]:
    """Decode all bands from a ReaEQ VST2 binary chunk using its exact byte span."""
    blocks = read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=32768)
    raw = b"".join(blocks)
    for off in range(0, min(96, len(raw) - 8), 4):
        ver, nb = struct.unpack_from("<2i", raw, off)
        if ver == 33 and 1 <= nb <= 24 and off + 8 + nb * 33 <= len(raw) + 64:
            bands: list[dict[str, Any]] = []
            pos = off + 8
            for b in range(nb):
                if pos + 33 > len(raw):
                    break
                btype, enabled, freq, gain, bw, _logsc = struct.unpack_from("<2i3dB", raw, pos)
                pos += 33
                if not (5.0 <= freq <= 40000.0):
                    bands = []
                    break
                bands.append(
                    {
                        "band": b + 1,
                        "type_id": btype,
                        "type": REAEQ_BAND_TYPES.get(btype, f"Type{btype}"),
                        "enabled": bool(enabled),
                        "freq_hz": round(freq, 1),
                        "gain_db": lin_to_db(gain, floor_db=-120.0),
                        "bw_oct": round(bw, 3),
                    }
                )
            if bands:
                return bands
    return []


def eval_reaeq_band_db(
    band: dict[str, Any],
    freqs_hz: Sequence[float],
    sr: float = 44100.0,
) -> list[float]:
    """Compute digital biquad magnitude response (dB) of one ReaEQ band (RBJ cookbook)."""
    if not band.get("enabled", True):
        return [0.0] * len(freqs_hz)
    btype = str(band["type"])
    raw_f0 = float(band["freq_hz"])
    f0 = max(5.0, min(sr * 0.49, raw_f0))
    gdb = float(band.get("gain_db", 0.0))
    bw = max(0.05, float(band.get("bw_oct", 1.0)))

    if btype == "LPF" and raw_f0 >= sr * 0.47:
        return [0.0] * len(freqs_hz)
    if (
        btype in ("Band", "Band(Legacy)", "Band(Alt)", "ParallelBand", "LowShelf", "HighShelf")
        and abs(gdb) < 1e-4
    ):
        return [0.0] * len(freqs_hz)

    w0 = 2.0 * math.pi * f0 / sr
    cw = math.cos(w0)
    sw = math.sin(w0)
    amp = 10.0 ** (gdb / 40.0)
    warp = min(2.0, w0 / max(sw, 1e-6))
    alpha_bw = sw * math.sinh(min(3.5, math.log(2.0) / 2.0 * bw * warp))
    q_filt = max(0.35, min(12.0, 1.414 / max(bw, 0.1)))
    alpha_filt = sw / (2.0 * q_filt)
    slope = max(0.15, min(2.0, 2.0 / max(bw, 0.25)))
    alpha_sh = (sw / 2.0) * math.sqrt(max(1e-6, (amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0))

    if btype in ("Band", "Band(Legacy)", "Band(Alt)", "ParallelBand"):
        b0, b1, b2 = 1.0 + alpha_bw * amp, -2.0 * cw, 1.0 - alpha_bw * amp
        a0, a1, a2 = 1.0 + alpha_bw / amp, -2.0 * cw, 1.0 - alpha_bw / amp
    elif btype == "LowShelf":
        sq = 2.0 * math.sqrt(amp) * alpha_sh
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cw + sq)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cw)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cw - sq)
        a0 = (amp + 1.0) + (amp - 1.0) * cw + sq
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cw)
        a2 = (amp + 1.0) + (amp - 1.0) * cw - sq
    elif btype == "HighShelf":
        sq = 2.0 * math.sqrt(amp) * alpha_sh
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cw + sq)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cw)
        b2 = amp * ((amp + 1.0) + (amp - 1.0) * cw - sq)
        a0 = (amp + 1.0) - (amp - 1.0) * cw + sq
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cw)
        a2 = (amp + 1.0) - (amp - 1.0) * cw - sq
    elif btype == "HPF":
        b0, b1, b2 = (1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0
        a0, a1, a2 = 1.0 + alpha_filt, -2.0 * cw, 1.0 - alpha_filt
    elif btype == "LPF":
        b0, b1, b2 = (1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0
        a0, a1, a2 = 1.0 + alpha_filt, -2.0 * cw, 1.0 - alpha_filt
    elif btype == "Notch":
        b0, b1, b2 = 1.0, -2.0 * cw, 1.0
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    elif btype == "BandPass":
        b0, b1, b2 = alpha_bw, 0.0, -alpha_bw
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    else:
        return [0.0] * len(freqs_hz)

    b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
    a1, a2 = a1 / a0, a2 / a0

    out: list[float] = []
    for f in freqs_hz:
        w = 2.0 * math.pi * f / sr
        c1, s1 = math.cos(w), math.sin(w)
        c2, s2 = math.cos(2.0 * w), math.sin(2.0 * w)
        nr, ni = b0 + b1 * c1 + b2 * c2, -(b1 * s1 + b2 * s2)
        dr, di = 1.0 + a1 * c1 + a2 * c2, -(a1 * s1 + a2 * s2)
        mag2 = (nr * nr + ni * ni) / max(dr * dr + di * di, 1e-18)
        out.append(max(-48.0, min(36.0, 10.0 * math.log10(max(mag2, 1e-12)))))
    return out


def eval_reaeq_response_db(
    bands: Sequence[dict[str, Any]],
    freqs_hz: Sequence[float] = BODE_FREQS_HZ,
    sr: float = 44100.0,
) -> list[float]:
    """Sum digital biquad magnitude responses (dB) across all bands of a ReaEQ instance."""
    total = [0.0] * len(freqs_hz)
    for band in bands:
        resp = eval_reaeq_band_db(band, freqs_hz, sr=sr)
        for i, db in enumerate(resp):
            total[i] += db
    return total


def decode_reacomp_chunk(rpp_path: str | Path, byte_start: int, byte_end: int) -> dict[str, Any]:
    """Decode ReaComp VST2 parameter float array from its exact byte span."""
    blocks = read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=16384)
    for blk in blocks:
        if len(blk) >= 68 and blk[:4] == b"\xef\xbe\xad\xde":
            nf = (len(blk) - 8) // 4
            if nf >= 15:
                v = struct.unpack_from(f"<{nf}f", blk, 8)
                if all(-1e3 < x < 1e4 and not math.isnan(x) for x in v[:15]):
                    det_id = round(v[8] * 1024)
                    return {
                        "thresh_db": lin_to_db(v[0], floor_db=-120.0) if v[0] > 1e-6 else -120.0,
                        "ratio": round(1.0 + v[1] * 99.0, 2) if v[1] <= 1.0 else round(v[1], 2),
                        "attack_ms": round(v[2] * 500.0, 2),
                        "release_ms": round(v[3] * 5000.0, 1),
                        "lpf_hz": round(v[6] * 20000.0, 0),
                        "hpf_hz": round(v[7] * 20000.0, 0),
                        "detector_input": _DETECTOR_INPUTS.get(det_id, f"Input#{det_id}"),
                        "is_sidechain": det_id in (2, 4, 5),
                        "dry_db": lin_to_db(v[10], floor_db=-120.0) if v[10] > 1e-6 else -120.0,
                        "wet_db": lin_to_db(v[11], floor_db=-120.0) if v[11] > 1e-6 else -120.0,
                        "rms_ms": round(v[13] * 100.0, 1),
                        "knee_db": round(v[14] * 24.0, 1),
                        "auto_makeup": bool(v[15] >= 0.5) if nf > 15 else False,
                        "auto_release": bool(v[16] >= 0.5) if nf > 16 else False,
                    }
    return {}


def decode_reaxcomp_chunk(rpp_path: str | Path, byte_start: int, byte_end: int) -> dict[str, Any]:
    """Decode ReaXcomp multiband compressor (version=56, 56-byte band structs)."""
    raw = b"".join(read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=32768))
    for off in range(0, min(96, len(raw) - 8), 4):
        ver, nb = struct.unpack_from("<2i", raw, off)
        if ver == 56 and 1 <= nb <= 12 and off + 8 + nb * 56 <= len(raw) + 16:
            bands: list[dict[str, Any]] = []
            pos = off + 8
            for b in range(nb):
                if pos + 56 > len(raw):
                    break
                top_hz, gain_lin, thresh_lin, ratio, _att, _rel, _knee = struct.unpack_from(
                    "<7d", raw, pos
                )
                pos += 56
                bands.append(
                    {
                        "band": b + 1,
                        "top_hz": round(top_hz, 1) if top_hz < 22000 else 22000.0,
                        "gain_db": lin_to_db(gain_lin, floor_db=-120.0),
                        "thresh_db": lin_to_db(thresh_lin, floor_db=-120.0),
                        "ratio": round(ratio, 2),
                    }
                )
            if bands:
                return {"num_bands": len(bands), "bands": bands}
    return {}


def decode_reagate_chunk(rpp_path: str | Path, byte_start: int, byte_end: int) -> dict[str, Any]:
    """Decode ReaGate VST2 parameter float array from its exact byte span."""
    blocks = read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=16384)
    for blk in blocks:
        if len(blk) >= 68 and blk[:4] == b"\xef\xbe\xad\xde":
            nf = (len(blk) - 8) // 4
            if nf >= 15:
                v = struct.unpack_from(f"<{nf}f", blk, 8)
                if 0.0 <= v[0] <= 2.0 and not math.isnan(v[0]):
                    det_id = round(v[7] * 1024)
                    return {
                        "thresh_db": lin_to_db(v[0], floor_db=-120.0) if v[0] > 1e-6 else -120.0,
                        "attack_ms": round(v[1] * 500.0, 2),
                        "release_ms": round(v[2] * 5000.0, 1),
                        "hold_ms": round(v[4] * 1000.0, 1),
                        "lpf_hz": round(v[5] * 20000.0, 0),
                        "hpf_hz": round(v[6] * 20000.0, 0),
                        "detector_input": _DETECTOR_INPUTS.get(det_id, f"Input#{det_id}"),
                        "is_sidechain": det_id in (2, 4, 5),
                        "dry_db": lin_to_db(v[9], floor_db=-120.0) if v[9] > 1e-6 else -120.0,
                        "wet_db": lin_to_db(v[10], floor_db=-120.0) if v[10] > 1e-6 else -120.0,
                        "hysteresis_db": lin_to_db(v[12], floor_db=-120.0)
                        if v[12] > 1e-6
                        else -120.0,
                        "invert_wet": bool(v[18] >= 0.5) if nf > 18 else False,
                    }
    return {}


def decode_reafir_chunk(rpp_path: str | Path, byte_start: int, byte_end: int) -> dict[str, Any]:
    """Decode ReaFir FFT size, mode (EQ / Gate / Comp / Convolve / Subtract), and estimated PDC."""
    raw = b"".join(read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=32768))
    if len(raw) < 96:
        return {}
    ints = struct.unpack_from("<10i", raw, 60)
    fft_size = next(
        (x for x in ints if x in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)), None
    )
    mode_id = (
        ints[6]
        if len(ints) > 6 and 0 <= ints[6] <= 4
        else (ints[7] if len(ints) > 7 and 0 <= ints[7] <= 4 else None)
    )
    out: dict[str, Any] = {}
    if fft_size:
        out["fft_size"] = fft_size
        out["pdc_ms"] = round(fft_size / 44.1, 1)
    if mode_id is not None:
        out["mode"] = REAFIR_MODES.get(mode_id, f"Mode{mode_id}")
    return out


def decode_reatune_chunk(rpp_path: str | Path, byte_start: int, byte_end: int) -> dict[str, Any]:
    """Decode Cockos ReaTune binary chunk from its exact byte span."""
    blocks = read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=262144)
    if len(blocks) < 2 or len(blocks[1]) < 44:
        return {}
    b = blocks[1]
    tab, send_midi, win_ms, ref_hz, cflags, smask, att_ms, _u1, _u2, _u3, n_seg = (
        struct.unpack_from("<11i", b, 0)
    )
    auto_corr = bool(cflags & 1)
    man_corr = bool(cflags & 2)
    mode = "Manual" if man_corr else ("AutoCorrect" if auto_corr else "TunerOnly")
    pos = 44 + 16 * max(0, n_seg)
    out: dict[str, Any] = {
        "mode": mode,
        "active_tab": REATUNE_TABS.get(tab, str(tab)),
        "auto_correct": auto_corr,
        "manual_correct": man_corr,
        "send_midi": bool(send_midi),
        "window_ms": win_ms,
        "ref_hz": ref_hz,
        "attack_ms": att_ms,
        "scale_notes": "Chromatic"
        if (smask & 0xFFF) == 0xFFF
        else [REATUNE_NOTES[i] for i in range(12) if (smask >> i) & 1],
        "manual_segments": n_seg,
    }
    if pos + 60 <= len(b):
        track_pitch = struct.unpack_from("<i", b, pos)[0]
        _a, _b, _pmode, stereo_corr, ovl_idx, _c, _non_live, _d, _e, packed = struct.unpack_from(
            "<9iI", b, pos + 20
        )
        key_root = ((packed >> 4) & 0xF) - 1
        out.update(
            {
                "track_pitch": bool(track_pitch),
                "overlap": REATUNE_OVERLAPS.get(ovl_idx, str(ovl_idx)),
                "stereo_correction": bool(stereo_corr),
                "key_root": REATUNE_NOTES[key_root] if 0 <= key_root < 12 else None,
            }
        )
    return out


def decode_cockos_plugin(rpp_path: str | Path, fx: dict[str, Any]) -> dict[str, Any]:
    """Decode any supported Cockos native FX row; returns `{}` for non-Cockos plugins."""
    low = str(fx.get("name", "")).lower()
    bs, be = int(fx["byte_start"]), int(fx["byte_end"])
    if "reaeq" in low:
        bands = decode_reaeq_chunk(rpp_path, bs, be)
        active = [
            b
            for b in bands
            if b["enabled"]
            and (abs(b["gain_db"]) >= 0.05 or b["type"] in ("HPF", "LPF", "Notch", "BandPass"))
        ]
        return {"decoder": "ReaEQ", "active_bands": active, "total_bands": len(bands)}
    if "reaxcomp" in low:
        d = decode_reaxcomp_chunk(rpp_path, bs, be)
        return {"decoder": "ReaXcomp", **d} if d else {}
    if "reacomp" in low:
        d = decode_reacomp_chunk(rpp_path, bs, be)
        return {"decoder": "ReaComp", **d} if d else {}
    if "reagate" in low:
        d = decode_reagate_chunk(rpp_path, bs, be)
        return {"decoder": "ReaGate", **d} if d else {}
    if "reafir" in low:
        d = decode_reafir_chunk(rpp_path, bs, be)
        return {"decoder": "ReaFir", **d} if d else {}
    if "reatune" in low:
        d = decode_reatune_chunk(rpp_path, bs, be)
        return {"decoder": "ReaTune", **d} if d else {}
    return {}


# Backwards-compatible aliases
decode_reaeq_bands = decode_reaeq_chunk
decode_reacomp = decode_reacomp_chunk
decode_reaxcomp = decode_reaxcomp_chunk
decode_reagate = decode_reagate_chunk
decode_reafir = decode_reafir_chunk
decode_reatune = decode_reatune_chunk

__all__ = [
    "BODE_FREQS_HZ",
    "REAEQ_BAND_TYPES",
    "REAFIR_MODES",
    "REATUNE_NOTES",
    "REATUNE_OVERLAPS",
    "REATUNE_TABS",
    "decode_cockos_plugin",
    "decode_reacomp",
    "decode_reacomp_chunk",
    "decode_reaeq_bands",
    "decode_reaeq_chunk",
    "decode_reafir",
    "decode_reafir_chunk",
    "decode_reagate",
    "decode_reagate_chunk",
    "decode_reatune",
    "decode_reatune_chunk",
    "decode_reaxcomp",
    "decode_reaxcomp_chunk",
    "eval_reaeq_band_db",
    "eval_reaeq_response_db",
    "reaeq_norm_to_bw",
    "reaeq_norm_to_db",
    "reaeq_norm_to_hz",
    "reapitch_norm_to_st",
]
