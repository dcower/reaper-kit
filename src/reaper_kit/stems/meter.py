"""Generic multi-bus stem LUFS, stereo M/S, sub-mono, transient punch, and kick-pump meter."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

DEFAULT_SR = 44100
_SOS_150_CACHE: dict[int, np.ndarray] = {}


def _sos_150(sr: int) -> np.ndarray:
    sos = _SOS_150_CACHE.get(sr)
    if sos is None:
        cutoff = min(150.0, 0.45 * float(sr))
        sos = signal.butter(4, cutoff, btype="low", fs=float(sr), output="sos")
        _SOS_150_CACHE[sr] = sos
    return sos


def _ensure_stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def _safe_lufs(meter: pyln.Meter, x: np.ndarray, sr: int) -> float:
    if len(x) < max(1, sr):
        return -70.0
    v = float(meter.integrated_loudness(x))
    return round(v, 2) if np.isfinite(v) else -70.0


def compute_mix_metrics(
    x: np.ndarray,
    sr: int = DEFAULT_SR,
    meter: pyln.Meter | None = None,
) -> dict[str, Any]:
    """Compute core loudness, headroom, stereo width, sub-mono correlation, and transient punch."""
    arr = _ensure_stereo(x)
    m = meter or pyln.Meter(sr)
    lufs = _safe_lufs(m, arr, sr)
    left, right = arr[:, 0], arr[:, 1]
    pk = float(np.max(np.abs(arr))) if arr.size else 0.0
    tp_db = round(20.0 * math.log10(max(pk, 1e-12)), 2)
    clips = int(np.sum(np.abs(arr) >= 0.9999)) if arr.size else 0

    denom = math.sqrt(max(float(np.sum(left * left) * np.sum(right * right)), 1e-18))
    corr_full = round(float(np.sum(left * right) / denom), 3)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    rms_m = math.sqrt(max(float(np.mean(mid * mid)), 1e-18))
    rms_s = math.sqrt(max(float(np.mean(side * side)), 1e-18))
    ms_ratio_db = round(20.0 * math.log10(rms_s / rms_m), 2)

    sos = _sos_150(int(sr))
    l_lo = signal.sosfilt(sos, left)
    r_lo = signal.sosfilt(sos, right)
    d_lo = math.sqrt(max(float(np.sum(l_lo * l_lo) * np.sum(r_lo * r_lo)), 1e-18))
    corr_sub = round(float(np.sum(l_lo * r_lo) / d_lo), 3)

    hop = max(1, int(0.005 * sr))
    n_blk = len(mid) // hop
    if n_blk > 40:
        sq = np.mean(mid[: n_blk * hop].reshape(n_blk, hop) ** 2, axis=1)
        fast_db = 10.0 * np.log10(np.maximum(sq, 1e-12))
        k_slow = 30
        slow_sq = np.convolve(sq, np.ones(k_slow) / k_slow, mode="valid")
        slow_db = 10.0 * np.log10(np.maximum(slow_sq, 1e-12))
        active = fast_db > -55.0
        punch_db = (
            round(float(np.percentile(fast_db[active], 95) - np.median(slow_db)), 2)
            if np.any(active)
            else 0.0
        )
    else:
        punch_db = 0.0

    return {
        "lufs": lufs,
        "tp_db": tp_db,
        "clips": clips,
        "ms_ratio_db": ms_ratio_db,
        "corr_sub_150hz": corr_sub,
        "corr_full": corr_full,
        "transient_punch_db": punch_db,
    }


def compute_kick_pump_db(kick: np.ndarray, target: np.ndarray, sr: int = DEFAULT_SR) -> float:
    """Measure average envelope dip (dB) on `target` 10-70 ms after each kick transient."""
    k_st = _ensure_stereo(kick)
    t_st = _ensure_stereo(target)
    n = min(len(k_st), len(t_st))
    if n < max(1, int(0.2 * sr)):
        return 0.0
    k_mono = np.abs(0.5 * (k_st[:n, 0] + k_st[:n, 1]))
    t_sq = (0.5 * (t_st[:n, 0] + t_st[:n, 1])) ** 2
    if float(np.max(k_mono)) < 1e-3:
        return 0.0
    step = max(1, int(0.005 * sr))
    n_blk = n // step
    if n_blk < 24:
        return 0.0
    k_env = np.max(k_mono[: n_blk * step].reshape(n_blk, step), axis=1)
    t_env = np.sqrt(np.maximum(np.mean(t_sq[: n_blk * step].reshape(n_blk, step), axis=1), 1e-12))
    thr = max(float(np.percentile(k_env, 92)) * 0.65, 1e-3)
    peaks, _ = signal.find_peaks(k_env, height=thr, distance=max(1, int(0.14 / 0.005)))
    if len(peaks) < 3:
        return 0.0
    dips: list[float] = []
    for p in peaks:
        if p < 6 or p + 16 >= len(t_env):
            continue
        pre = float(np.mean(t_env[p - 6 : p - 1]))
        post = float(np.min(t_env[p + 2 : p + 14]))
        if pre > 1e-4:
            dip_db = 20.0 * math.log10(max(post / pre, 1e-4))
            if dip_db < 0.0:
                dips.append(-dip_db)
    return round(float(np.mean(dips)), 2) if dips else 0.0


def _sum_group(stems: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray | None:
    present = [_ensure_stereo(stems[k]) for k in keys if k in stems]
    if not present:
        return None
    n = min(len(a) for a in present)
    acc = np.zeros((n, 2), dtype=np.float32)
    for a in present:
        acc += a[:n]
    return acc


def _resolve_key(
    stems: Mapping[str, np.ndarray], explicit: str | None, fallback_tokens: Sequence[str]
) -> str | None:
    if explicit and explicit in stems:
        return explicit
    for k in stems:
        kl = k.lower()
        if any(tok in kl for tok in fallback_tokens):
            return k
    return None


def meter_section(
    stems: Mapping[str, np.ndarray],
    mix_wav: np.ndarray,
    *,
    bus_groups: Mapping[str, Sequence[str]] | None = None,
    base_stems: Mapping[str, np.ndarray] | None = None,
    base_mix: np.ndarray | None = None,
    kick_key: str | None = None,
    rhythm_key: str | None = None,
    solo_key: str | None = None,
    sr: int = DEFAULT_SR,
    meter: pyln.Meter | None = None,
) -> dict[str, Any]:
    """Compute per-bus LUFS, relative baseline drifts, solo margin, and kick-pump index."""
    m = meter or pyln.Meter(sr)
    mix_m = compute_mix_metrics(mix_wav, sr=sr, meter=m)
    mix_lufs = mix_m["lufs"]

    bus_lufs: dict[str, float] = {k: _safe_lufs(m, _ensure_stereo(v), sr) for k, v in stems.items()}
    groups = dict(bus_groups or {})
    for gname, members in groups.items():
        gsum = _sum_group(stems, members)
        if gsum is not None:
            bus_lufs[gname] = _safe_lufs(m, gsum, sr)

    eff_kick = _resolve_key(stems, kick_key, ("kick",))
    eff_rhythm = _resolve_key(stems, rhythm_key, ("rhythm", "gtr"))
    eff_solo = _resolve_key(stems, solo_key, ("solo", "lead"))

    solo_vs_rhythm: float | None = None
    if (
        eff_solo
        and eff_rhythm
        and bus_lufs.get(eff_solo, -70.0) > -65.0
        and bus_lufs.get(eff_rhythm, -70.0) > -65.0
    ):
        solo_vs_rhythm = round(bus_lufs[eff_solo] - bus_lufs[eff_rhythm], 2)

    kick_pump_rhythm = (
        compute_kick_pump_db(stems[eff_kick], stems[eff_rhythm], sr=sr)
        if (eff_kick and eff_rhythm)
        else 0.0
    )
    kick_pump_mix = compute_kick_pump_db(stems[eff_kick], mix_wav, sr=sr) if eff_kick else 0.0

    drifts: dict[str, float | None] = {}
    if base_stems is not None and base_mix is not None:
        base_mix_lufs = _safe_lufs(m, _ensure_stereo(base_mix), sr)
        base_lufs: dict[str, float] = {
            k: _safe_lufs(m, _ensure_stereo(v), sr) for k, v in base_stems.items()
        }
        for gname, members in groups.items():
            bsum = _sum_group(base_stems, members)
            if bsum is not None:
                base_lufs[gname] = _safe_lufs(m, bsum, sr)
        for key, cur_v in bus_lufs.items():
            base_v = base_lufs.get(key)
            if base_v is not None and cur_v > -65.0 and base_v > -65.0:
                drifts[key] = round((cur_v - mix_lufs) - (base_v - base_mix_lufs), 2)
            else:
                drifts[key] = None

    return {
        **mix_m,
        "bus_lufs": bus_lufs,
        "solo_vs_rhythm_db": solo_vs_rhythm,
        "kick_pump_rhythm_db": kick_pump_rhythm,
        "kick_pump_db": kick_pump_mix,
        "drifts_vs_baseline": drifts,
    }


def load_section_stems(
    sec_dir: str | Path,
    *,
    stem_names: Sequence[str] | None = None,
    mix_filename: str | None = None,
    mix_candidates: Sequence[str] = ("mix.wav", "reference_mix.wav"),
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Load section stem WAVs and mix WAV (auto-discovering stems when `stem_names` is omitted)."""
    sdir = Path(sec_dir).expanduser().resolve()
    if not sdir.is_dir():
        raise FileNotFoundError(f"Section stem directory not found: {sdir}")

    mix_path: Path | None = None
    if mix_filename:
        cand = sdir / mix_filename
        if not cand.exists():
            raise FileNotFoundError(f"Mix WAV not found: {cand}")
        mix_path = cand
    else:
        for name in mix_candidates:
            cand = sdir / name
            if cand.exists():
                mix_path = cand
                break

    excluded = {mix_path.resolve()} if mix_path is not None else set()
    stems: dict[str, np.ndarray] = {}
    sr = DEFAULT_SR
    if stem_names is not None:
        for b in stem_names:
            p = sdir / (b if b.lower().endswith(".wav") else f"{b}.wav")
            arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
            stems[Path(b).stem] = _ensure_stereo(arr)
    else:
        for p in sorted(sdir.glob("*.wav")):
            if p.resolve() in excluded:
                continue
            arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
            stems[p.stem] = _ensure_stereo(arr)

    if mix_path is not None:
        mix_arr, mix_sr = sf.read(str(mix_path), dtype="float32", always_2d=True)
        mix_wav = _ensure_stereo(mix_arr)
        sr = int(mix_sr)
    else:
        summed = _sum_group(stems, list(stems.keys()))
        if summed is None:
            raise FileNotFoundError(f"No stem or mix WAV files found in {sdir}")
        mix_wav = summed

    return stems, mix_wav, int(sr)
