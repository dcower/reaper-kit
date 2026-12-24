"""MasterSession (`fxp:` prefix memoization), proxy master builder, and parity comparison."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import signal

from reaper_kit.rpp.schema import RenderFxDict

from .graph import Graph

DEFAULT_PROXY_LIMITER_JS = "loser/masterLimiter"

PARITY_BANDS: tuple[tuple[str, int, int], ...] = (
    ("20-60", 20, 60),
    ("60-120", 60, 120),
    ("120-400", 120, 400),
    ("400-1k", 400, 1000),
    ("1k-2.5k", 1000, 2500),
    ("2.5k-6k", 2500, 6000),
    ("6k-16k", 6000, 16000),
)


class MasterSession:
    """Pinned premaster buffer session for fast Track-0-only evaluation with `fxp:` prefix memoization."""

    def __init__(
        self,
        renderer: Any,
        graph_ref: Graph,
        sections_map: dict[str, dict[str, Any]],
        sec_ids: tuple[str, ...],
        preroll_s: float,
    ) -> None:
        self._renderer = renderer
        self._graph_ref = graph_ref
        self._sections = sections_map
        self.sec_ids: tuple[str, ...] = sec_ids
        self.sr: int = int(graph_ref.sr)
        self.preroll_s: float = float(preroll_s)
        self._pool_lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._pool_workers: int = 0

    @property
    def premaster_mb(self) -> float:
        total = sum(int(s["premaster"].nbytes) for s in self._sections.values())
        return round(total / (1024 * 1024), 2)

    def get_premaster(self, sec_id: str) -> np.ndarray:
        """Return trimmed (post-preroll) premaster float32 buffer matching `Renderer.render()['premaster']`."""
        sec = self._sections[str(sec_id)]
        return sec["premaster"][sec["n_pre"] :].copy()

    def _get_pool(self, workers: int) -> ThreadPoolExecutor:
        with self._pool_lock:
            if self._pool is None or self._pool_workers < workers:
                old = self._pool
                self._pool = ThreadPoolExecutor(max_workers=workers)
                self._pool_workers = workers
                if old is not None:
                    old.shutdown(wait=False)
            return self._pool

    def _eval_one_section(
        self,
        sid: str,
        fx_list: list[RenderFxDict],
        master_vol: float | None = None,
        graph_override: Graph | None = None,
    ) -> tuple[str, np.ndarray]:
        sec = self._sections[sid]
        ctx: dict[str, Any] = {
            "g": graph_override if graph_override is not None else self._graph_ref,
            "t_proj": sec["t_proj"],
            "env_sig_memo": {},
            "js_stat_memo": {},
        }
        mix = self._renderer._run_fx_chain(
            ctx,
            fx_list,
            sec["premaster"],
            sec["pm_hash"],
            "MASTER",
            allow_last_prefix=True,
            enable_prefix_cache=True,
        )
        n_pre = sec["n_pre"]
        if master_vol is None or abs(master_vol - sec["base_master_vol"]) <= 1e-12:
            mgain = sec["mgain"]
        else:
            mgain = np.full(sec["n"], float(master_vol), dtype=np.float32)
            if sec["mve_f32"] is not None:
                mgain = mgain * sec["mve_f32"]
        out = (mix[n_pre:] * mgain[n_pre:, None]).astype(np.float32, copy=False)
        return sid, out

    def render_master_only(
        self,
        master_fx_list: list[RenderFxDict] | Graph,
        sec_ids: list[str] | tuple[str, ...] | None = None,
        workers: int = 12,
        *,
        master_vol_db: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Run Track 0 `master_fx_list` across pinned sections using shared `fxp:` prefix memoization."""
        if isinstance(master_fx_list, Graph):
            fx_list, g_ov = master_fx_list.master["fx"], master_fx_list
            m_vol = (
                float(master_fx_list.master["vol"])
                if master_vol_db is None
                else 10.0 ** (float(master_vol_db) / 20.0)
            )
        else:
            fx_list, g_ov = master_fx_list, None
            m_vol = None if master_vol_db is None else 10.0 ** (float(master_vol_db) / 20.0)

        target_ids = list(self.sec_ids) if sec_ids is None else [str(s) for s in sec_ids]
        if not target_ids:
            return {}
        eff_workers = min(len(target_ids), max(1, int(workers)))
        if eff_workers <= 1 or len(target_ids) == 1:
            return {sid: self._eval_one_section(sid, fx_list, m_vol, g_ov)[1] for sid in target_ids}

        pool = self._get_pool(eff_workers)
        futs = [
            pool.submit(self._eval_one_section, sid, fx_list, m_vol, g_ov) for sid in target_ids
        ]
        out_map: dict[str, np.ndarray] = {}
        for fut in futs:
            sid, arr = fut.result()
            out_map[sid] = arr
        return {sid: out_map[sid] for sid in target_ids}

    def render_master_batch(
        self,
        master_fx_lists: list[list[RenderFxDict] | Graph],
        sec_ids: list[str] | tuple[str, ...] | None = None,
        workers: int = 12,
    ) -> list[dict[str, np.ndarray]]:
        """Evaluate a batch of candidate master chains section-major across `workers` threads."""
        if not master_fx_lists:
            return []
        target_ids = list(self.sec_ids) if sec_ids is None else [str(s) for s in sec_ids]
        if not target_ids:
            return [{} for _ in master_fx_lists]

        parsed: list[tuple[list[RenderFxDict], float | None, Graph | None]] = []
        for item in master_fx_lists:
            if isinstance(item, Graph):
                parsed.append((item.master["fx"], float(item.master["vol"]), item))
            else:
                parsed.append((item, None, None))

        n_cands = len(parsed)
        results: list[dict[str, np.ndarray]] = [{} for _ in range(n_cands)]
        total_tasks = n_cands * len(target_ids)
        eff_workers = min(total_tasks, max(1, int(workers)))

        if eff_workers <= 1 or total_tasks == 1:
            for sid in target_ids:
                for ci, (fx_list, m_vol, g_ov) in enumerate(parsed):
                    _, results[ci][sid] = self._eval_one_section(sid, fx_list, m_vol, g_ov)
            return [{sid: r[sid] for sid in target_ids} for r in results]

        def _task(ci: int, sid: str) -> tuple[int, str, np.ndarray]:
            fx_list, m_vol, g_ov = parsed[ci]
            _, arr = self._eval_one_section(sid, fx_list, m_vol, g_ov)
            return ci, sid, arr

        pool = self._get_pool(eff_workers)
        if n_cands == 1:
            futs = [pool.submit(_task, 0, sid) for sid in target_ids]
            for fut in futs:
                ci, sid, arr = fut.result()
                results[ci][sid] = arr
        else:
            warm_futs = {pool.submit(_task, 0, sid): sid for sid in target_ids}
            rest_futs: list[Any] = []
            for wf in as_completed(warm_futs):
                ci, sid, arr = wf.result()
                results[ci][sid] = arr
                rest_futs.extend(pool.submit(_task, r_ci, sid) for r_ci in range(1, n_cands))
            for fut in rest_futs:
                ci, sid, arr = fut.result()
                results[ci][sid] = arr
        return [{sid: r[sid] for sid in target_ids} for r in results]

    def close(self) -> None:
        with self._pool_lock:
            pool = self._pool
            self._pool = None
            self._pool_workers = 0
        if pool is not None:
            pool.shutdown(wait=False)
        self._sections.clear()

    def __enter__(self) -> MasterSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_pool", None) is not None or getattr(self, "_sections", None):
            self.close()


def create_master_session(
    renderer: Any,
    g: Graph,
    sections: Any,
    preroll_s: float = 3.0,
    *,
    workers: int | None = None,
    normalize_fn: Any,
    default_workers_fn: Any,
) -> MasterSession:
    """Precompute and pin float32 premaster buffers per section for master-only sweeps."""
    norm = normalize_fn(sections)
    if not norm:
        raise ValueError("prepare_master_session requires at least one section")
    eff_workers = min(len(norm), default_workers_fn() if workers is None else max(1, int(workers)))

    def _prep_one(item: tuple[str, float, float]) -> tuple[str, dict[str, Any]]:
        sid, t0_s, dur_s = item
        ctx, n_pre = renderer._build_ctx(g, t0_s, dur_s, float(preroll_s), None)
        try:
            premaster, pm_hash = renderer._eval_premaster(ctx)
            mve = renderer._env(g, g.master["volenv"], ctx["t_proj"])
            mve_f32 = None if mve is None else mve.astype(np.float32, copy=False)
            base_vol = float(g.master["vol"])
            mgain = np.full(ctx["n"], base_vol, dtype=np.float32) * (
                mve_f32 if mve_f32 is not None else 1.0
            )
            pm_ro = np.ascontiguousarray(premaster, dtype=np.float32).copy()
            pm_ro.setflags(write=False)
            return sid, {
                "premaster": pm_ro,
                "pm_hash": pm_hash,
                "t_proj": ctx["t_proj"],
                "n": ctx["n"],
                "n_pre": n_pre,
                "t0_s": float(t0_s),
                "dur_s": float(dur_s),
                "pre_s": float(ctx["pre_s"]),
                "base_master_vol": base_vol,
                "mve_f32": mve_f32,
                "mgain": mgain,
            }
        finally:
            ctx["pre"].clear()
            ctx["post"].clear()
            ctx.clear()

    if eff_workers <= 1 or len(norm) == 1:
        sec_map = dict(_prep_one(item) for item in norm)
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            sec_map = dict(fut.result() for fut in [pool.submit(_prep_one, item) for item in norm])
    g_ref = Graph()
    g_ref.sr, g_ref.song_t0, g_ref.song_len = int(g.sr), float(g.song_t0), float(g.song_len)
    g_ref.envs, g_ref.env_voltypes = g.envs, g.env_voltypes
    g_ref.master = {"vol": float(g.master["vol"]), "volenv": g.master.get("volenv"), "fx": []}
    return MasterSession(
        renderer, g_ref, sec_map, tuple(sid for sid, _, _ in norm), float(preroll_s)
    )


def build_proxy_master_graph(
    g: Graph,
    *,
    js_path: str | None = None,
    sliders: Sequence[float] | None = None,
    name: str | None = None,
    ceiling_dbtp: float = -1.2,
    drive_db: float = 0.0,
) -> Graph:
    """Clone `g` and replace Track 0's master chain with a single configurable proxy limiter.

    Preserves master fader, master volume envelope, and any active `utility/volume` trim slots.
    Defaults to REAPER stock `loser/masterLimiter` when `js_path` is omitted.
    """
    pg = g.clone()
    preserved_trims: list[RenderFxDict] = [
        fx
        for fx in pg.master["fx"]
        if fx.get("kind") == "js"
        and fx.get("path") == "utility/volume"
        and not fx.get("bypassed")
        and not fx.get("offline")
    ]
    limiter_path = str(js_path) if js_path else DEFAULT_PROXY_LIMITER_JS
    limiter_sliders = (
        [float(v) for v in sliders]
        if sliders is not None
        else [float(drive_db), 0.0, 0.0, float(ceiling_dbtp)]
    )
    proxy_limiter: RenderFxDict = {
        "name": name or f"Proxy Master Limiter ({limiter_path})",
        "kind": "js",
        "path": limiter_path,
        "sliders": limiter_sliders,
        "bypassed": False,
        "offline": False,
        "wet": 1.0,
        "wet_env": None,
        "byp_env": None,
        "param_envs": {},
    }
    pg.master["fx"] = [*preserved_trims, proxy_limiter]
    return pg


def parity_vs_reference(sim: np.ndarray, ref: np.ndarray, sr: int) -> dict[str, Any]:
    """Level, spectral, M/S, and best-lag correlation parity between headless render and reference."""
    n = min(len(sim), len(ref))
    a, b = sim[:n].astype(np.float64), ref[:n].astype(np.float64)

    def rms_db(x: np.ndarray) -> float:
        return 10.0 * math.log10(float(np.mean(x * x)) + 1e-20)

    out: dict[str, Any] = {"rms_delta_db": round(rms_db(a) - rms_db(b), 2)}
    am, bm = a.mean(axis=1), b.mean(axis=1)
    bands: dict[str, float] = {}
    for nm, lo, hi in PARITY_BANDS:
        sos = signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos")
        bands[nm] = round(rms_db(signal.sosfilt(sos, am)) - rms_db(signal.sosfilt(sos, bm)), 2)
    out["band_delta_db"] = bands
    out["max_abs_band_delta_db"] = round(max(abs(v) for v in bands.values()), 2)

    def ms_db(x: np.ndarray) -> float:
        return rms_db(0.5 * (x[:, 0] - x[:, 1])) - rms_db(0.5 * (x[:, 0] + x[:, 1]))

    out["ms_delta_db"] = round(ms_db(a) - ms_db(b), 2)
    best, best_lag = -2.0, 0
    for lag in range(-64, 65):
        if lag >= 0:
            x, y = am[lag:], bm[: len(bm) - lag]
        else:
            x, y = am[:lag], bm[-lag:]
        c = float(np.dot(x, y) / (math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y))) + 1e-20))
        if c > best:
            best, best_lag = c, lag
    out["corr"] = round(best, 4)
    out["lag_samples"] = best_lag
    out["peak_delta_db"] = round(
        20.0 * math.log10((np.max(np.abs(a)) + 1e-12) / (np.max(np.abs(b)) + 1e-12)),
        2,
    )
    return out


__all__ = [
    "DEFAULT_PROXY_LIMITER_JS",
    "PARITY_BANDS",
    "MasterSession",
    "build_proxy_master_graph",
    "create_master_session",
    "parity_vs_reference",
]
