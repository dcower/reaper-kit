"""Optional local offline mixdown renderer for frozen WAV stems."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import PluginRegistry


def render_local_from_frozen(
    stems_dir: str | Path,
    out_wav: str | Path,
    *,
    stem_ids: Sequence[str] | None = None,
    start_offset_s: float = 0.0,
    duration_s: float | None = None,
    master_jsfx_chain: Sequence[tuple[str, Sequence[float]]] | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Fast local offline mixdown of frozen WAV stems with optional JSFX master chain."""
    import numpy as np
    import soundfile as sf

    sdir = Path(stems_dir).expanduser().resolve()
    wavs = [
        w
        for w in (
            [sdir / f"{sid}.wav" for sid in stem_ids]
            if stem_ids
            else sorted(p for p in sdir.glob("*.wav") if p.is_file())
        )
        if w.exists()
    ]
    if not wavs:
        raise FileNotFoundError(f"No frozen WAV stems found in {sdir}")
    info0 = sf.info(str(wavs[0]))
    sr, start_frame = int(info0.samplerate), round(start_offset_s * int(info0.samplerate))
    n_frames = max(
        1,
        min(
            round(duration_s * sr) if duration_s is not None else (info0.frames - start_frame),
            info0.frames - start_frame,
        ),
    )
    t0, mix = time.monotonic(), np.zeros((n_frames, 2), dtype=np.float64)
    for wp in wavs:
        x, _ = sf.read(str(wp), start=start_frame, frames=n_frames, dtype="float64", always_2d=True)
        mix[: len(x)] += (np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x)[:, :2]
    if master_jsfx_chain:
        from ..render.ysfx import JSFXProcessor

        reg = plugins if plugins is not None else PluginRegistry.default()
        for js_path, sliders in master_jsfx_chain:
            proc = JSFXProcessor(str(reg.resolve_jsfx(js_path)), sr=sr)
            try:
                mix = proc.set_sliders(list(sliders)).process(mix, reset=True, compensate_pdc=True)
            finally:
                proc.close()
    out_p = Path(out_wav).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), mix.astype(np.float32), sr, subtype="PCM_24")
    return {
        "out_wav": str(out_p),
        "stems_summed": len(wavs),
        "duration_s": round(n_frames / sr, 3),
        "peak_dbfs": round(20.0 * math.log10(max(float(np.max(np.abs(mix))), 1e-12)), 2),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


__all__ = ["render_local_from_frozen"]
