"""Pure-NumPy/SciPy DSP primitives: RBJ biquads, ReaEQ SOS cascade, ReaComp, and REAPER envelopes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    njit = None  # type: ignore[assignment]

REACOMP_DET_MODE = 4
REACOMP_MAKEUP_SCALE = 0.5


def peaking_sos(freq_hz: float, gain_db: float, q: float, sr: float = 44100.0) -> np.ndarray:
    """RBJ peaking EQ second-order section with shape (1, 6)."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cw, 1.0 - alpha * amp
    a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cw, 1.0 - alpha / amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def low_shelf_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sr: float = 44100.0
) -> np.ndarray:
    """RBJ low-shelf second-order section with shape (1, 6)."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    t_sa = 2.0 * math.sqrt(amp) * alpha
    b0 = amp * ((amp + 1.0) - (amp - 1.0) * cw + t_sa)
    b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cw)
    b2 = amp * ((amp + 1.0) - (amp - 1.0) * cw - t_sa)
    a0 = (amp + 1.0) + (amp - 1.0) * cw + t_sa
    a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cw)
    a2 = (amp + 1.0) + (amp - 1.0) * cw - t_sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def high_shelf_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sr: float = 44100.0
) -> np.ndarray:
    """RBJ high-shelf second-order section with shape (1, 6)."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    t_sa = 2.0 * math.sqrt(amp) * alpha
    b0 = amp * ((amp + 1.0) + (amp - 1.0) * cw + t_sa)
    b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cw)
    b2 = amp * ((amp + 1.0) + (amp - 1.0) * cw - t_sa)
    a0 = (amp + 1.0) - (amp - 1.0) * cw + t_sa
    a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cw)
    a2 = (amp + 1.0) - (amp - 1.0) * cw - t_sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def reaeq_band_sos(band: dict[str, Any], sr: float) -> np.ndarray | None:
    """Convert one decoded ReaEQ band dict to a normalized biquad [b0, b1, b2, 1, a1, a2]."""
    if not band.get("enabled", True):
        return None
    btype = band["type"]
    f_raw = float(band["freq_hz"])
    f0 = max(5.0, min(sr * 0.49, f_raw))
    gdb = float(band["gain_db"])
    bw = max(0.05, float(band.get("bw_oct", 1.0)))
    if btype == "LPF" and f_raw >= sr * 0.47:
        return None
    if (
        btype in ("Band", "Band(Legacy)", "Band(Alt)", "ParallelBand", "LowShelf", "HighShelf")
        and abs(gdb) < 1e-4
    ):
        return None
    gdb = max(-60.0, min(36.0, gdb))
    w0 = 2.0 * math.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    amp = 10.0 ** (gdb / 40.0)
    warp = min(1.65, w0 / max(sw, 1e-6))
    alpha_bw = sw * math.sinh(min(3.5, math.log(2.0) / 2.0 * bw * warp))
    slope = max(0.10, min(2.0, 0.5 / max(bw, 0.25)))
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
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    elif btype == "LPF":
        b0, b1, b2 = (1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    elif btype == "Notch":
        b0, b1, b2 = 1.0, -2.0 * cw, 1.0
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    elif btype == "BandPass":
        b0, b1, b2 = alpha_bw, 0.0, -alpha_bw
        a0, a1, a2 = 1.0 + alpha_bw, -2.0 * cw, 1.0 - alpha_bw
    else:
        raise NotImplementedError(f"Unsupported ReaEQ band type {btype!r}")
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def apply_reaeq(
    x: np.ndarray, bands: list[dict[str, Any]], sr: float, eq_gain: float = 1.0
) -> np.ndarray:
    """Apply a cascade of ReaEQ biquad bands plus optional global linear gain."""
    sos = [s for s in (reaeq_band_sos(b, sr) for b in bands) if s is not None]
    y = signal.sosfilt(np.vstack(sos), x, axis=0) if sos else x
    if abs(eq_gain - 1.0) > 1e-6:
        y = y * eq_gain
    return y


def apply_reaeq_with_envs(
    buf: np.ndarray,
    bands: list[dict[str, Any]],
    sr: float,
    eq_gain: float,
    band_envs: dict[int, dict[int, np.ndarray]],
    norm_to_hz: Any,
    norm_to_bw: Any,
) -> np.ndarray:
    """Apply ReaEQ with optional per-band frequency/bandwidth envelopes (128-sample blocks)."""
    y_main = np.ascontiguousarray(buf[:, :2], dtype=np.float64)
    static_bands: list[dict[str, Any]] = []
    dyn_bands: list[tuple[dict[str, Any], dict[int, np.ndarray]]] = []
    for b_i, raw_b in enumerate(bands):
        b = dict(raw_b)
        b_envs = band_envs.get(b_i)
        if not b_envs:
            static_bands.append(b)
            continue
        dyn: dict[int, np.ndarray] = {}
        for what, ev in b_envs.items():
            if np.ptp(ev) < 1e-6:
                if what == 0:
                    b["freq_hz"] = norm_to_hz(float(ev[0]))
                elif what == 2:
                    b["bw_oct"] = norm_to_bw(float(ev[0]))
            else:
                dyn[what] = ev
        if dyn:
            dyn_bands.append((b, dyn))
        else:
            static_bands.append(b)
    y_main = apply_reaeq(y_main, static_bands, sr, eq_gain=eq_gain)
    for b, dyn in dyn_bands:
        zi = np.zeros((1, 2, 2), dtype=np.float64)
        yout = np.empty_like(y_main)
        for s0 in range(0, len(y_main), 128):
            s1 = min(len(y_main), s0 + 128)
            bb = dict(b)
            if 0 in dyn:
                bb["freq_hz"] = norm_to_hz(float(dyn[0][s0]))
            if 2 in dyn:
                bb["bw_oct"] = norm_to_bw(float(dyn[2][s0]))
            sos = reaeq_band_sos(bb, sr)
            if sos is None:
                yout[s0:s1] = y_main[s0:s1]
            else:
                yout[s0:s1], zi = signal.sosfilt(sos[None, :], y_main[s0:s1], axis=0, zi=zi)
        y_main = yout
    y = buf.copy()
    y[:, :2] = y_main
    return y


def _reacomp_core_impl(
    x: np.ndarray,
    det: np.ndarray,
    thr_db: float,
    ratio: float,
    att_c: float,
    rel_c: float,
    knee_db: float,
    rms_box_n: int,
    makeup: float,
    wet: float,
    dry: float,
    det_mode: int,
) -> np.ndarray:
    n = x.shape[0]
    out = np.empty_like(x)
    gr_env = 0.0
    slope = 1.0 / ratio - 1.0
    half_knee = 0.5 * knee_db
    use_box = rms_box_n > 1
    buf_n = rms_box_n if use_box else 1
    ring = np.zeros(buf_n, dtype=np.float64)
    rpos = 0
    rsum = 0.0
    inv_box = 1.0 / float(buf_n)
    for i in range(n):
        l_v, r_v = det[i, 0], det[i, 1]
        if det_mode == 1:
            d = abs(l_v) + abs(r_v)
            d2 = d * d
        elif det_mode == 2:
            d = abs(l_v + r_v)
            d2 = d * d
        elif det_mode == 3:
            d = 0.5 * (abs(l_v) + abs(r_v))
            d2 = d * d
        elif det_mode == 4:
            d2 = 0.5 * (l_v * l_v + r_v * r_v)
            d = math.sqrt(d2)
        else:
            d = max(abs(l_v), abs(r_v))
            d2 = d * d
        if use_box:
            rsum += d2 - ring[rpos]
            ring[rpos] = d2
            rpos = rpos + 1 if rpos + 1 < buf_n else 0
            rsum = max(rsum, 0.0)
            d = math.sqrt(rsum * inv_box)
        lvl = 20.0 * math.log10(d + 1e-12)
        over = lvl - thr_db
        if knee_db > 0.0 and over > -half_knee and over < half_knee:
            t = over + half_knee
            target_gr = slope * t * t / (2.0 * knee_db)
        elif over > 0.0:
            target_gr = slope * over
        else:
            target_gr = 0.0
        if target_gr < gr_env:
            gr_env = att_c * gr_env + (1.0 - att_c) * target_gr
        else:
            gr_env = rel_c * gr_env + (1.0 - rel_c) * target_gr
        g = math.pow(10.0, gr_env / 20.0) * makeup
        out[i, 0] = dry * x[i, 0] + wet * g * x[i, 0]
        out[i, 1] = dry * x[i, 1] + wet * g * x[i, 1]
    return out


_reacomp_core = (
    njit(cache=True, nogil=True)(_reacomp_core_impl) if HAS_NUMBA else _reacomp_core_impl
)


def apply_reacomp(buf: np.ndarray, comp: dict[str, Any], sr: float) -> np.ndarray:
    """Approximate feed-forward ReaComp emulation on channels 1/2 (main or aux 3/4 detector)."""
    x = np.ascontiguousarray(buf[:, :2], dtype=np.float64)
    if comp.get("is_sidechain"):
        if buf.shape[1] < 4:
            raise ValueError("ReaComp aux-sidechain detector on a 2-channel track")
        det = np.ascontiguousarray(buf[:, 2:4], dtype=np.float64)
    else:
        det = x
    lpf = float(comp.get("lpf_hz", 20000.0))
    hpf = float(comp.get("hpf_hz", 0.0))
    if hpf > 5.0:
        det = signal.sosfilt(signal.butter(2, hpf, btype="high", fs=sr, output="sos"), det, axis=0)
    if lpf < 19000.0:
        det = signal.sosfilt(signal.butter(2, lpf, btype="low", fs=sr, output="sos"), det, axis=0)
    det = np.ascontiguousarray(det)
    thr = float(comp["thresh_db"])
    ratio = max(1.0, float(comp["ratio"]))
    att_ms = float(comp["attack_ms"])
    rel_ms = float(comp["release_ms"])
    att_c = math.exp(-1.0 / (sr * att_ms * 0.001)) if att_ms > 1e-3 else 0.0
    rel_c = math.exp(-1.0 / (sr * max(rel_ms, 0.05) * 0.001))
    rms_ms = float(comp.get("rms_ms", 0.0))
    rms_box_n = max(1, round(sr * rms_ms * 0.001)) if rms_ms > 1e-3 else 0
    mk_scale = float(comp.get("makeup_scale", REACOMP_MAKEUP_SCALE))
    makeup_db = -thr * (1.0 - 1.0 / ratio) * mk_scale if comp.get("auto_makeup") else 0.0
    slope_scale = float(comp.get("slope_scale", 1.0))
    if slope_scale != 1.0:
        ratio = 1.0 / max(1e-6, 1.0 - (1.0 - 1.0 / ratio) * slope_scale)
    wet_db = float(comp.get("wet_db", 0.0))
    dry_db = float(comp.get("dry_db", -120.0))
    wet = 10.0 ** (wet_db / 20.0) if wet_db > -119.0 else 0.0
    dry = 10.0 ** (dry_db / 20.0) if dry_db > -119.0 else 0.0
    y = _reacomp_core(
        x,
        det,
        thr,
        ratio,
        att_c,
        rel_c,
        float(comp.get("knee_db", 0.0)),
        rms_box_n,
        10.0 ** (makeup_db / 20.0),
        wet,
        dry,
        int(comp.get("det_mode", REACOMP_DET_MODE)),
    )
    out = buf.copy()
    out[:, :2] = y
    return out


def _fader_to_amp(v: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        db = 6.0 * np.log2(np.maximum(v, 1e-12))
    return np.where(v <= 0.0, 0.0, 10.0 ** (db / 20.0))


def eval_envelope(
    pts: list[tuple[float, float, int]], t: np.ndarray, voltype: int = 0
) -> np.ndarray:
    """Evaluate REAPER envelope points at project times `t` (linear, square, sine, slow/fast + VOLTYPE 1)."""
    if not pts:
        raise ValueError("empty envelope")
    tp = np.array([p[0] for p in pts], dtype=np.float64)
    vp = np.array([p[1] for p in pts], dtype=np.float64)
    sh = np.array([p[2] for p in pts], dtype=np.int64)
    if len(tp) == 1:
        out = np.full(t.shape, vp[0], dtype=np.float64)
    else:
        idx = np.searchsorted(tp, t, side="right") - 1
        out = np.empty(t.shape, dtype=np.float64)
        bef = idx < 0
        aft = idx >= len(tp) - 1
        out[bef] = vp[0]
        out[aft] = vp[-1]
        mid = ~(bef | aft)
        if np.any(mid):
            i = idx[mid]
            t0, t1 = tp[i], tp[i + 1]
            v0, v1 = vp[i], vp[i + 1]
            f = np.clip((t[mid] - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)
            s = sh[i]
            g = f.copy()
            g[s == 1] = 0.0
            m2 = s == 2
            g[m2] = 0.5 - 0.5 * np.cos(math.pi * f[m2])
            m3 = s == 3
            g[m3] = 1.0 - (1.0 - f[m3]) ** 2
            m4 = s == 4
            g[m4] = f[m4] ** 2
            out[mid] = v0 + (v1 - v0) * g
    return _fader_to_amp(out) if voltype == 1 else out


# Backwards-compatible underscore aliases
_peaking_sos = peaking_sos
_low_shelf_sos = low_shelf_sos
_high_shelf_sos = high_shelf_sos
_reaeq_band_sos = reaeq_band_sos

__all__ = [
    "HAS_NUMBA",
    "REACOMP_DET_MODE",
    "REACOMP_MAKEUP_SCALE",
    "_fader_to_amp",
    "apply_reacomp",
    "apply_reaeq",
    "apply_reaeq_with_envs",
    "eval_envelope",
    "high_shelf_sos",
    "low_shelf_sos",
    "peaking_sos",
    "reaeq_band_sos",
]
