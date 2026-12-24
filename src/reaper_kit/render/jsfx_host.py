"""PluginRegistry/JsfxSearchPath JSFX resolution, pin parsing, and deterministic execution."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from reaper_kit.config import JsfxSearchPath, PluginRegistry

from .ysfx import JSFXProcessor

_PIN_CACHE: dict[tuple[str, str], int] = {}
_PIN_LOCK = threading.Lock()
_DEFAULT_REGISTRY = PluginRegistry.default()


def _as_search_path(registry: PluginRegistry | JsfxSearchPath | None) -> JsfxSearchPath:
    if registry is None:
        return _DEFAULT_REGISTRY.search_path
    if isinstance(registry, JsfxSearchPath):
        return registry
    return registry.search_path


def resolve_jsfx(
    js_path: str | Path,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
) -> Path:
    """Resolve a JSFX path via absolute path or PluginRegistry/JsfxSearchPath."""
    p_raw = Path(js_path).expanduser()
    if p_raw.is_absolute() and p_raw.is_file():
        return p_raw.resolve()
    if registry is not None:
        return registry.resolve_jsfx(str(js_path))
    sp = _as_search_path(search_path)
    return sp.resolve(str(js_path))


def _jsfx_pins(
    js_path: str | Path,
    kind: str,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
) -> int:
    resolved = resolve_jsfx(js_path, registry=registry, search_path=search_path)
    key = (kind, str(resolved))
    with _PIN_LOCK:
        cached = _PIN_CACHE.get(key)
    if cached is not None:
        return cached
    txt = resolved.read_text(encoding="utf-8", errors="replace")
    pins = [ln for ln in txt.splitlines() if ln.strip().lower().startswith(f"{kind}_pin:")]
    if pins and all(ln.split(":", 1)[1].strip().lower() == "none" for ln in pins):
        n = 0
    else:
        n = len(pins) if pins else 2
    with _PIN_LOCK:
        _PIN_CACHE[key] = n
    return n


def jsfx_in_pins(
    js_path: str | Path,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
) -> int:
    """Return input pin count declared in a JSFX header (defaults to 2 when unspecified)."""
    return _jsfx_pins(js_path, "in", registry=registry, search_path=search_path)


def jsfx_out_pins(
    js_path: str | Path,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
) -> int:
    """Return output pin count declared in a JSFX header (defaults to 2 when unspecified)."""
    return _jsfx_pins(js_path, "out", registry=registry, search_path=search_path)


def parse_js_sliders(raw: str | None) -> list[float | None]:
    """Parse a space-separated JSFX slider line from an .rpp chunk."""
    out: list[float | None] = []
    for tok in (raw or "").split():
        if tok == "-":
            out.append(None)
        else:
            try:
                out.append(float(tok))
            except ValueError:
                out.append(None)
    while out and out[-1] is None:
        out.pop()
    return out


def run_jsfx(
    js_path: str | Path,
    sliders: list[float | None],
    x: np.ndarray,
    sr: int,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
    block_size: int = 512,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Run a JSFX on (N, C) audio using a fresh processor instance for determinism."""
    sp = registry.search_path if registry is not None else _as_search_path(search_path)
    resolved = resolve_jsfx(js_path, registry=registry, search_path=sp)
    proc = JSFXProcessor(resolved, sr=sr, block_size=block_size, lib_path=lib_path, search_path=sp)
    try:
        proc.set_sliders({i: float(v) for i, v in enumerate(sliders) if v is not None})
        return proc.process(
            np.ascontiguousarray(x, dtype=np.float64), reset=True, compensate_pdc=True
        )
    finally:
        proc.close()


def run_jsfx_automated(
    js_path: str | Path,
    sliders: list[float | None],
    param_trajs: dict[int, np.ndarray],
    x: np.ndarray,
    sr: int,
    block_size: int = 512,
    *,
    registry: PluginRegistry | None = None,
    search_path: JsfxSearchPath | None = None,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Run a JSFX with block-interpolated slider automation (default 512 samples)."""
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    n_frames = x64.shape[0]
    if n_frames == 0:
        return x64.copy()
    if not param_trajs:
        return run_jsfx(
            js_path,
            sliders,
            x64,
            sr,
            registry=registry,
            search_path=search_path,
            block_size=block_size,
            lib_path=lib_path,
        )
    blk = max(16, int(block_size))
    sp = registry.search_path if registry is not None else _as_search_path(search_path)
    resolved = resolve_jsfx(js_path, registry=registry, search_path=sp)
    proc = JSFXProcessor(resolved, sr=sr, block_size=blk, lib_path=lib_path, search_path=sp)
    try:
        sl_dict: dict[int | str, float] = {
            i: float(v) for i, v in enumerate(sliders) if v is not None
        }
        for pidx, arr in param_trajs.items():
            sl_dict[int(pidx)] = float(arr[0])
        proc.set_sliders(sl_dict)
        proc.reset()

        n_ch = x64.shape[1]
        pdc = proc.pdc_delay
        if pdc > 0:
            in_buf: np.ndarray = np.zeros((n_frames + pdc, n_ch), dtype=np.float64)
            in_buf[:n_frames] = x64
        else:
            in_buf = x64

        total = in_buf.shape[0]
        out_buf = np.empty((total, n_ch), dtype=np.float64)
        traj_items = [(int(pi), arr) for pi, arr in param_trajs.items()]
        for s0 in range(0, total, blk):
            s1 = min(total, s0 + blk)
            mid = min(n_frames - 1, (s0 + s1) // 2)
            proc.set_sliders({pi: float(arr[mid]) for pi, arr in traj_items})
            out_buf[s0:s1] = proc.process(in_buf[s0:s1], reset=False, compensate_pdc=False)
        return out_buf[pdc : pdc + n_frames] if pdc > 0 else out_buf
    finally:
        proc.close()


def run_js_fx_node(
    fx: dict,
    buf: np.ndarray,
    t: np.ndarray,
    sr: int,
    eval_env_fn,
    where: str,
    *,
    registry: PluginRegistry | None = None,
    auto_block_size: int = 512,
    warn_fn=None,
) -> np.ndarray:
    """Evaluate a Graph JSFX node dict (handling `utility/volume`, pins, and automation)."""
    path, sl = fx["path"], list(fx["sliders"])
    param_envs = fx.get("param_envs") or {}
    if path == "utility/volume":
        gain_db = np.full(len(t), float(sl[0]) if sl and sl[0] is not None else 0.0)
        if "0" in param_envs:
            gain_db = eval_env_fn(param_envs["0"], t)
        extra = [k for k in param_envs if k != "0"]
        if extra and warn_fn is not None:
            warn_fn(f"{where}/{fx['name']}: ignoring envelopes on params {extra}")
        lim = np.float32(
            2.0 ** ((float(sl[1]) if len(sl) > 1 and sl[1] is not None else 0.0) / 6.0)
        )
        y = buf.copy()
        gain_lin = (
            np.float32(2.0 ** (float(gain_db[0]) / 6.0))
            if np.all(gain_db == gain_db[0])
            else (2.0 ** (gain_db / 6.0)).astype(np.float32)[:, None]
        )
        y[:, :2] *= gain_lin
        np.clip(y[:, :2], -lim, lim, out=y[:, :2])
        return y

    param_trajs: dict[int, np.ndarray] = {}
    all_const = True
    for pidx, eid in param_envs.items():
        ev = eval_env_fn(eid, t)
        if ev is None:
            continue
        i = int(pidx)
        if np.ptp(ev) > 1e-9:
            all_const = False
        param_trajs[i] = ev
        while len(sl) <= i:
            sl.append(None)
        sl[i] = float(ev[0])
    pins = jsfx_in_pins(path, registry=registry)
    if pins == 0:
        raise NotImplementedError(f"{where}/{fx['name']}: generator JSFX not supported")
    nch = 4 if (pins >= 4 and buf.shape[1] >= 4) else 2
    n_out = max(1, min(nch, jsfx_out_pins(path, registry=registry)))
    y = buf.copy()
    if param_trajs and not all_const:
        y[:, :n_out] = run_jsfx_automated(
            path,
            sl,
            param_trajs,
            buf[:, :nch],
            sr,
            block_size=auto_block_size,
            registry=registry,
        )[:, :n_out]
    else:
        y[:, :n_out] = run_jsfx(path, sl, buf[:, :nch], sr, registry=registry)[:, :n_out]
    return y


__all__ = [
    "jsfx_in_pins",
    "jsfx_out_pins",
    "parse_js_sliders",
    "resolve_jsfx",
    "run_js_fx_node",
    "run_jsfx",
    "run_jsfx_automated",
]
