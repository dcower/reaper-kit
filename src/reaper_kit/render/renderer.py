"""Section-major parallel headless mix graph renderer with two-tier RAM + disk memoization."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from reaper_kit.config import PluginRegistry
from reaper_kit.rpp.schema import RenderSendDict

from .cache import DEFAULT_DISK_CACHE_DIR, RenderCache, normalize_sections
from .dsp_nodes import eval_envelope
from .graph import Graph
from .jsfx_host import resolve_jsfx
from .master_session import MasterSession, build_proxy_master_graph, create_master_session
from .renderer_exec import _RendererExecMixin

_UNSET = object()


def default_workers() -> int:
    """Default parallel worker count for headless batch rendering."""
    return min(12, max(2, (os.cpu_count() or 4) - 2))


class Renderer(_RendererExecMixin):
    """Renders song-time windows of a `Graph` with two-tier (RAM + disk) memoization."""

    def __init__(
        self,
        preroll_s: float = 2.0,
        cache_mb: float = 128.0,
        volatile: tuple[int, ...] | None = None,
        min_cache_cost_s: float = 0.015,
        threads: int = 1,
        disk_cache_dir: str | os.PathLike[str] | None = DEFAULT_DISK_CACHE_DIR,
        disk_cache_max_mb: float = 4096.0,
        min_disk_cache_cost_s: float = 0.15,
        auto_block_size: int = 512,
        registry: PluginRegistry | None = None,
    ) -> None:
        self.preroll_s = float(preroll_s)
        self.volatile = tuple(volatile) if volatile else ()
        self.min_cache_cost_s = float(min_cache_cost_s)
        self.threads = max(1, int(threads))
        self.auto_block_size = max(16, int(auto_block_size))
        self.registry = registry if registry is not None else PluginRegistry.default()
        self.cache = RenderCache(
            cache_mb=cache_mb,
            disk_cache_dir=os.fspath(disk_cache_dir) if disk_cache_dir is not None else None,
            disk_cache_max_mb=disk_cache_max_mb,
            min_disk_cache_cost_s=min_disk_cache_cost_s,
        )
        self._lock, self._warn_lock = threading.Lock(), threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self.warnings: set[str] = set()

    def _warn(self, msg: str) -> None:
        with self._warn_lock:
            self.warnings.add(msg)

    def _get_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.threads)
            return self._pool

    def close(self) -> None:
        self.unpin_sections()
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)

    def __del__(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self.close()

    def pin_sections(
        self,
        g: Graph,
        sections: Any,
        preroll_s: float = 3.0,
        *,
        max_mb: float = 2560.0,
        workers: int | None = None,
    ) -> dict[str, Any]:
        return self.cache.pin_sections(
            g, sections, preroll_s=preroll_s, max_mb=max_mb, workers=workers
        )

    def unpin_sections(self) -> None:
        self.cache.unpin_sections()

    def cache_mb(self) -> float:
        return self.cache.ram_mb()

    def cache_stats(self) -> dict[str, Any]:
        return self.cache.stats()

    def _env(self, g: Graph, env_id: str | None, t: np.ndarray) -> np.ndarray | None:
        return (
            None
            if env_id is None
            else eval_envelope(g.envs[env_id], t, g.env_voltypes.get(env_id, 0))
        )

    _default_workers = staticmethod(default_workers)

    def _env_sig(self, ctx: dict[str, Any], eid: str | None) -> Any:
        if eid is None:
            return None
        memo = ctx["env_sig_memo"]
        if eid not in memo:
            g: Graph = ctx["g"]
            memo[eid] = self.cache.hash_obj([g.env_voltypes.get(eid, 0), g.envs.get(eid)])
        return memo[eid]

    def _file_stat(self, ctx: dict[str, Any], path: str | None) -> tuple[int, int] | None:
        if not path:
            return None
        memo = ctx["stat_memo"]
        if path in memo:
            return memo[path]
        pinned_st = self.cache.pinned_stat(path)
        if pinned_st is not _UNSET:
            memo[path] = pinned_st
            return pinned_st
        try:
            st = os.stat(path)
            val: tuple[int, int] | None = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            val = None
        memo[path] = val
        return val

    def _jsfx_stat(self, ctx: dict[str, Any], js_path: str) -> Any:
        memo = ctx["js_stat_memo"]
        if js_path not in memo:
            try:
                st = os.stat(resolve_jsfx(js_path, registry=self.registry))
                memo[js_path] = (int(st.st_mtime_ns), int(st.st_size))
            except (FileNotFoundError, OSError):
                memo[js_path] = "missing"
        return memo[js_path]

    def _fx_spec(self, ctx: dict[str, Any], fx: dict[str, Any]) -> dict[str, Any]:
        spec = dict(fx)
        spec["wet_env"] = self._env_sig(ctx, fx.get("wet_env"))
        spec["byp_env"] = self._env_sig(ctx, fx.get("byp_env"))
        pe = fx.get("param_envs") or {}
        spec["param_envs"] = {k: self._env_sig(ctx, v) for k, v in sorted(pe.items())}
        if fx.get("kind") == "js":
            spec["_js_stat"] = self._jsfx_stat(ctx, str(fx.get("path", "")))
            if pe and fx.get("path") != "utility/volume":
                spec["_auto_blk"] = self.auto_block_size
        return spec

    def _build_ctx(
        self,
        g: Graph,
        t0_s: float,
        dur_s: float,
        preroll_s: float,
        volatile: tuple[int, ...] | None,
    ) -> tuple[dict[str, Any], int]:
        sr, pre_s = g.sr, min(preroll_s, t0_s)
        start, n, n_pre = round((t0_s - pre_s) * sr), round((dur_s + pre_s) * sr), round(pre_s * sr)
        children: dict[int, list[int]] = {}
        for tid, tr in g.tracks.items():
            children.setdefault(tr["parent"], []).append(tid)
        recvs: dict[int, list[RenderSendDict]] = {}
        for s in g.sends:
            if not s["muted"]:
                recvs.setdefault(s["dst"], []).append(s)  # type: ignore[arg-type]
        region: set[int] = set()
        stack = [g.tid(o) for o in (self.volatile if volatile is None else volatile) if o != 0]
        while stack:
            tid = stack.pop()
            if tid in region:
                continue
            region.add(tid)
            if g.tracks[tid]["mainsend"] and g.tracks[tid]["parent"]:
                stack.append(g.tracks[tid]["parent"])
            stack.extend(s["dst"] for s in g.sends if s["src"] == tid and not s["muted"])
        cacheable = {
            tid
            for tid, tr in g.tracks.items()
            if tid not in region
            and any(
                c == 0 or c in region
                for c in ([tr["parent"]] if tr["mainsend"] else [])
                + [s["dst"] for s in g.sends if s["src"] == tid and not s["muted"]]
            )
        }
        ctx: dict[str, Any] = {
            "g": g,
            "n": n,
            "start": start,
            "pre_s": pre_s,
            "cache_win_key": f"{int(sr)}:{float(g.song_t0)!r}:{start}:{n}",
            "cacheable": cacheable,
            "region": region,
            "t_proj": g.song_t0 + (start + np.arange(n)) / sr,
            "children": children,
            "recvs": recvs,
            "key_memo": {},
            "pre_input_memo": {},
            "env_sig_memo": {},
            "stat_memo": {},
            "js_stat_memo": {},
            "visiting": set(),
            "pre": {},
            "post": {},
        }
        return ctx, n_pre

    def _keys(self, ctx: dict[str, Any], tid: int) -> tuple[str, str]:
        memo = ctx["key_memo"]
        if tid in memo:
            return memo[tid]
        if tid in ctx["visiting"]:
            raise RuntimeError(f"Routing feedback loop through track {tid}")
        ctx["visiting"].add(tid)
        g, tr = ctx["g"], ctx["g"].tracks[tid]
        deps: list[Any] = [
            ("c", c, self._keys(ctx, c)[1])
            for c in sorted(ctx["children"].get(tid, []))
            if g.tracks[c]["mainsend"]
        ]
        for s in ctx["recvs"].get(tid, []):
            sk = self._keys(ctx, s["src"])
            deps.append(
                (
                    "s",
                    s["src"],
                    sk[0] if s["mode"] == 3 else sk[1],
                    s["mode"],
                    round(s["vol"], 9),
                    s["src_chan"],
                    s["dst_chan"],
                )
            )
        input_spec = {
            "nchan": tr["nchan"],
            "stem": tr["stem"],
            "stem_pos": tr["stem_pos"],
            "stem_stat": self._file_stat(ctx, tr["stem"]),
        }
        pre_input_key = self.cache.hash_obj([ctx["cache_win_key"], input_spec, deps])
        ctx["pre_input_memo"][tid] = pre_input_key
        pre_key = self.cache.hash_obj([pre_input_key, [self._fx_spec(ctx, fx) for fx in tr["fx"]]])
        post_key = self.cache.hash_obj(
            [
                pre_key,
                tr["vol"],
                tr["pan"],
                tr["muted"],
                self._env_sig(ctx, tr["volenv"]),
                self._env_sig(ctx, tr["panenv"]),
            ]
        )
        ctx["visiting"].discard(tid)
        memo[tid] = (pre_key, post_key)
        return memo[tid]

    def _eval_pre(
        self, ctx: dict[str, Any], tid: int, *, store_ctx: bool = True
    ) -> np.ndarray | None:
        if tid in ctx["pre"]:
            return ctx["pre"][tid]
        k = "pre:" + self._keys(ctx, tid)[0]
        hit = self.cache.get_any(k)
        if hit is not None:
            if store_ctx:
                ctx["pre"][tid] = hit["a"]
            return hit["a"]
        t_start, g, tr = time.perf_counter(), ctx["g"], ctx["g"].tracks[tid]
        n, sr, nch, buf = ctx["n"], ctx["g"].sr, max(2, tr["nchan"]), None

        def _acc(acc: np.ndarray | None, a: np.ndarray, ch0: int, gain: float = 1.0) -> np.ndarray:
            if acc is None:
                acc = np.zeros((n, nch), dtype=np.float32)
            acc[:, ch0 : ch0 + 2] += a if gain == 1.0 else a * gain
            return acc

        if tr["stem"]:
            x = self.cache.load_stem(
                tr["stem"], ctx["start"] + round((g.song_t0 - tr["stem_pos"]) * sr), n
            )
            if x is not None:
                buf = _acc(buf, x, 0)
        for c in ctx["children"].get(tid, []):
            if g.tracks[c]["mainsend"] and (a := self._eval_post(ctx, c)) is not None:
                buf = _acc(buf, a, 0)
        for s in ctx["recvs"].get(tid, []):
            if s["mode"] == 0:
                a = self._eval_post(ctx, s["src"])
            elif s["mode"] == 3:
                if s["src_chan"] != 0:
                    raise NotImplementedError("pre-fader send from channels 3/4 is not supported")
                a = self._eval_pre(ctx, s["src"])
            else:
                raise NotImplementedError(f"send mode {s['mode']} (pre-FX) not supported")
            if s["dst_chan"] + 2 > nch:
                raise ValueError(
                    f"send into channel {s['dst_chan']} of {nch}-channel track {tr['name']}"
                )
            if a is not None:
                buf = _acc(buf, a, s["dst_chan"], s["vol"])
        out: np.ndarray | None = None
        if buf is not None and np.any(buf[:, :2]):
            use_fxp = len(tr["fx"]) >= 2 and (tid in ctx["region"] or tid in ctx["cacheable"])
            buf = self._run_fx_chain(
                ctx,
                tr["fx"],
                buf,
                ctx["pre_input_memo"][tid],
                tr["name"],
                allow_last_prefix=(tid in ctx["region"]),
                enable_prefix_cache=use_fxp,
            )
            out = np.ascontiguousarray(buf[:, :2], dtype=np.float32)
        del buf
        cost = time.perf_counter() - t_start
        if tid in ctx["cacheable"] and (out is None or cost >= self.min_cache_cost_s):
            self.cache.put_any(k, {"a": out}, cost)
        if store_ctx:
            ctx["pre"][tid] = out
        return out

    def _eval_post(
        self, ctx: dict[str, Any], tid: int, *, pre_override: Any = _UNSET, store_ctx: bool = True
    ) -> np.ndarray | None:
        if tid in ctx["post"]:
            return ctx["post"][tid]
        g, tr, out = ctx["g"], ctx["g"].tracks[tid], None
        if not tr["muted"]:
            pre = self._eval_pre(ctx, tid) if pre_override is _UNSET else pre_override
            if pre is not None:
                t = ctx["t_proj"]
                gain = np.full(ctx["n"], tr["vol"])
                if (ve := self._env(g, tr["volenv"], t)) is not None:
                    gain = gain * ve
                pan = self._env(g, tr["panenv"], t)
                if pan is None and abs(tr["pan"]) > 1e-9:
                    pan = np.full(ctx["n"], tr["pan"])
                if np.all(gain == 1.0) and (pan is None or not np.any(np.abs(pan) > 1e-9)):
                    out = pre
                else:
                    post = pre * gain.astype(np.float32)[:, None]
                    if pan is not None and np.any(np.abs(pan) > 1e-9):
                        post *= np.stack(
                            [np.minimum(1.0, 1.0 - pan), np.minimum(1.0, 1.0 + pan)], axis=1
                        ).astype(np.float32)
                    out = post if np.any(post) else None
        if store_ctx:
            ctx["post"][tid] = out
        return out

    def _eval_premaster(
        self, ctx: dict[str, Any], taps: tuple[int, ...] = (), post_fader_taps: bool = False
    ) -> tuple[np.ndarray, str]:
        g = ctx["g"]
        top_roots = [tid for tid in sorted(ctx["children"].get(0, [])) if g.tracks[tid]["mainsend"]]
        for tid in top_roots:
            self._keys(ctx, tid)
        pm_hash = self.cache.hash_obj(
            [ctx["cache_win_key"], [(tid, ctx["key_memo"][tid][1]) for tid in top_roots]]
        )
        pm_hit = self.cache.get_any("premaster:" + pm_hash)
        if pm_hit is not None and pm_hit["a"] is not None and pm_hit["a"].shape == (ctx["n"], 2):
            if self.threads > 1 and taps:
                self._eval_waves_parallel(
                    ctx, taps, include_top=False, post_fader_taps=post_fader_taps
                )
            return pm_hit["a"], pm_hash
        t_pm0 = time.perf_counter()
        if self.threads > 1:
            self._eval_waves_parallel(ctx, taps, include_top=True, post_fader_taps=post_fader_taps)
        premaster = np.zeros((ctx["n"], 2), dtype=np.float32)
        for tid in top_roots:
            if (a := self._eval_post(ctx, tid)) is not None:
                premaster += a
        pm_cost = time.perf_counter() - t_pm0
        self.cache.put_any(
            "premaster:" + pm_hash,
            {"a": premaster},
            pm_cost,
            ram_cost_s=max(pm_cost, self.min_cache_cost_s),
        )
        return premaster, pm_hash

    def render(
        self,
        g: Graph,
        t0_s: float,
        dur_s: float,
        taps: tuple[int, ...] = (),
        volatile: tuple[int, ...] | None = None,
        return_premaster: bool = True,
        post_fader_taps: bool = False,
    ) -> dict[str, Any]:
        """Render song-time window `[t0_s, t0_s + dur_s)` returning `mix`, `premaster`, and `taps`."""
        ctx, n_pre = self._build_ctx(g, t0_s, dur_s, self.preroll_s, volatile)
        try:
            premaster, pm_hash = self._eval_premaster(
                ctx, taps=taps, post_fader_taps=post_fader_taps
            )
            if not taps:
                ctx["pre"].clear()
                ctx["post"].clear()
            mix = self._run_fx_chain(
                ctx,
                g.master["fx"],
                premaster,
                pm_hash,
                "MASTER",
                allow_last_prefix=True,
                enable_prefix_cache=True,
            )
            mgain = np.full(ctx["n"], g.master["vol"], dtype=np.float32)
            if (mve := self._env(g, g.master["volenv"], ctx["t_proj"])) is not None:
                mgain = mgain * mve.astype(np.float32, copy=False)
            out: dict[str, Any] = {
                "mix": (mix[n_pre:] * mgain[n_pre:, None]).astype(np.float32, copy=False),
                "premaster": premaster[n_pre:].copy() if return_premaster else None,
                "taps": {},
            }
            for orig in taps:
                p = (
                    self._eval_post(ctx, g.tid(orig))
                    if post_fader_taps
                    else self._eval_pre(ctx, g.tid(orig))
                )
                out["taps"][orig] = (
                    np.zeros((ctx["n"] - n_pre, 2), dtype=np.float32)
                    if p is None
                    else p[n_pre:, :2].copy()
                )
            return out
        finally:
            ctx["pre"].clear()
            ctx["post"].clear()
            ctx.clear()

    def prepare_master_session(
        self, g: Graph, sections: Any, preroll_s: float = 3.0, *, workers: int | None = None
    ) -> MasterSession:
        """Precompute and pin float32 premaster buffers per section for master-only sweeps."""
        return create_master_session(
            self,
            g,
            sections,
            preroll_s=preroll_s,
            workers=workers,
            normalize_fn=normalize_sections,
            default_workers_fn=default_workers,
        )

    @staticmethod
    def build_proxy_master_graph(
        g: Graph,
        *,
        js_path: str | None = None,
        sliders: Sequence[float] | None = None,
        name: str | None = None,
        ceiling_dbtp: float = -1.2,
        drive_db: float = 0.0,
    ) -> Graph:
        return build_proxy_master_graph(
            g,
            js_path=js_path,
            sliders=sliders,
            name=name,
            ceiling_dbtp=ceiling_dbtp,
            drive_db=drive_db,
        )


__all__ = ["Renderer", "default_workers"]
