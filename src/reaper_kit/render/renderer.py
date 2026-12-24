"""Section-major parallel headless mix graph renderer with two-tier RAM + disk memoization."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np

from reaper_kit.config import PluginRegistry
from reaper_kit.rpp.decoders_cockos import reaeq_norm_to_bw, reaeq_norm_to_hz

from .cache import DEFAULT_DISK_CACHE_DIR, RenderCache, normalize_sections
from .dsp_nodes import apply_reacomp, apply_reaeq_with_envs, eval_envelope
from .graph import Graph
from .jsfx_host import resolve_jsfx, run_js_fx_node
from .master_session import MasterSession, build_proxy_master_graph, create_master_session

_UNSET = object()


def default_workers() -> int:
    """Default parallel worker count for headless batch rendering."""
    return min(12, max(2, (os.cpu_count() or 4) - 2))


class Renderer:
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
            cache_mb=cache_mb, disk_cache_dir=disk_cache_dir,
            disk_cache_max_mb=disk_cache_max_mb, min_disk_cache_cost_s=min_disk_cache_cost_s,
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

    def pin_sections(self, g: Graph, sections: Any, preroll_s: float = 3.0, *, max_mb: float = 2560.0, workers: int | None = None) -> dict[str, Any]:
        return self.cache.pin_sections(g, sections, preroll_s=preroll_s, max_mb=max_mb, workers=workers)

    def unpin_sections(self) -> None:
        self.cache.unpin_sections()

    def cache_mb(self) -> float:
        return self.cache.ram_mb()

    def cache_stats(self) -> dict[str, Any]:
        return self.cache.stats()

    def _env(self, g: Graph, env_id: str | None, t: np.ndarray) -> np.ndarray | None:
        return None if env_id is None else eval_envelope(g.envs[env_id], t, g.env_voltypes.get(env_id, 0))

    def _run_fx(self, g: Graph, fx: dict[str, Any], buf: np.ndarray, t: np.ndarray, where: str) -> np.ndarray:
        if fx["offline"]:
            return buf
        if fx.get("inert"):
            self._warn(f"{where}/{fx['name']}: malformed VST chunk (0 state bytes) -> inert, skipped")
            return buf
        byp = self._env(g, fx["byp_env"], t)
        if byp is not None:
            if np.all(byp >= 0.5):
                return buf
            if np.any(byp >= 0.5):
                self._warn(f"{where}/{fx['name']}: bypass envelope toggles inside window (hard wet gate)")
        elif fx["bypassed"]:
            return buf
        wet = self._env(g, fx["wet_env"], t)
        if wet is None:
            wet = np.full(len(t), float(fx["wet"])) if abs(float(fx["wet"]) - 1.0) > 1e-9 else None
        if byp is not None:
            gate = (byp < 0.5).astype(np.float64)
            wet = gate if wet is None else wet * gate
        if wet is not None and not np.any(wet > 1e-6):
            return buf

        kind = fx["kind"]
        if kind == "js":
            y = run_js_fx_node(
                fx, buf, t, g.sr, lambda eid, tt: self._env(g, eid, tt), where,
                registry=self.registry, auto_block_size=self.auto_block_size, warn_fn=self._warn,
            )
        elif kind == "reaeq":
            band_envs: dict[int, dict[int, np.ndarray]] = {}
            bands = fx["bands"]
            for pidx, eid in fx["param_envs"].items():
                b_i, what = divmod(int(pidx), 3)
                if b_i >= len(bands):
                    raise ValueError(f"{where}/{fx['name']}: param env {pidx} beyond band count")
                if what == 1:
                    raise NotImplementedError(f"{where}/{fx['name']}: ReaEQ gain envelope not supported")
                ev = self._env(g, eid, t)
                assert ev is not None
                band_envs.setdefault(b_i, {})[what] = ev
            y = apply_reaeq_with_envs(
                buf, bands, g.sr, float(fx.get("eq_gain", 1.0)), band_envs, reaeq_norm_to_hz, reaeq_norm_to_bw,
            )
        elif kind == "reacomp":
            if fx["param_envs"]:
                raise NotImplementedError(f"{where}/{fx['name']}: ReaComp parameter envelopes not supported")
            y = apply_reacomp(buf, fx["comp"], g.sr)
        else:
            raise NotImplementedError(f"{where}: ACTIVE unsupported plugin {fx.get('plugin', fx['name'])!r}")

        y = y.astype(np.float32, copy=False)
        if wet is not None:
            y -= buf
            y *= wet.astype(np.float32)[:, None]
            y += buf
        return y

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
            return pinned_st  # type: ignore[return-value]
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

    def _run_fx_chain(
        self, ctx: dict[str, Any], fx_list: list[dict[str, Any]], buf_in: np.ndarray,
        parent_hash: str, where: str, *, allow_last_prefix: bool, enable_prefix_cache: bool = True,
    ) -> np.ndarray:
        if not fx_list:
            return buf_in
        g, t_proj = ctx["g"], ctx["t_proj"]
        if not enable_prefix_cache or self.cache.budget <= 0:
            buf = buf_in
            for fx in fx_list:
                buf = self._run_fx(g, fx, buf, t_proj, where)
            return buf
        prefix_hashes: list[str] = []
        h = parent_hash
        for fx in fx_list:
            h = self.cache.hash_obj([h, self._fx_spec(ctx, fx)])
            prefix_hashes.append(h)
        max_k = len(fx_list) - 1 if allow_last_prefix else len(fx_list) - 2
        k_hit, buf_cur = -1, buf_in
        for k in range(max_k, -1, -1):
            hit = self.cache.get("fxp:" + prefix_hashes[k])
            if hit is not None and hit["a"] is not None and hit["a"].shape == buf_in.shape:
                k_hit, buf_cur = k, hit["a"]
                break
        ram_cum_cost = 0.0
        for k in range(k_hit + 1, len(fx_list)):
            t0 = time.perf_counter()
            buf_next = self._run_fx(g, fx_list[k], buf_cur, t_proj, where)
            dt = time.perf_counter() - t0
            changed, buf_cur = (buf_next is not buf_cur), buf_next
            if not changed:
                continue
            ram_cum_cost += dt
            if (k < len(fx_list) - 1 or allow_last_prefix) and ram_cum_cost >= self.min_cache_cost_s:
                self.cache.put("fxp:" + prefix_hashes[k], {"a": buf_cur}, ram_cum_cost)
                ram_cum_cost = 0.0
        return buf_cur

    def _build_ctx(self, g: Graph, t0_s: float, dur_s: float, preroll_s: float, volatile: tuple[int, ...] | None) -> tuple[dict[str, Any], int]:
        sr, pre_s = g.sr, min(preroll_s, t0_s)
        start, n, n_pre = int(round((t0_s - pre_s) * sr)), int(round((dur_s + pre_s) * sr)), int(round(pre_s * sr))
        children: dict[int, list[int]] = {}
        for tid, tr in g.tracks.items():
            children.setdefault(tr["parent"], []).append(tid)
        recvs: dict[int, list[dict[str, Any]]] = {}
        for s in g.sends:
            if not s["muted"]:
                recvs.setdefault(s["dst"], []).append(s)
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
            tid for tid, tr in g.tracks.items()
            if tid not in region and any(
                c == 0 or c in region
                for c in ([tr["parent"]] if tr["mainsend"] else []) + [s["dst"] for s in g.sends if s["src"] == tid and not s["muted"]]
            )
        }
        ctx: dict[str, Any] = {
            "g": g, "n": n, "start": start, "pre_s": pre_s,
            "cache_win_key": f"{int(sr)}:{repr(float(g.song_t0))}:{start}:{n}",
            "cacheable": cacheable, "region": region, "t_proj": g.song_t0 + (start + np.arange(n)) / sr,
            "children": children, "recvs": recvs, "key_memo": {}, "pre_input_memo": {},
            "env_sig_memo": {}, "stat_memo": {}, "js_stat_memo": {}, "visiting": set(), "pre": {}, "post": {},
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
        deps: list[Any] = [("c", c, self._keys(ctx, c)[1]) for c in sorted(ctx["children"].get(tid, [])) if g.tracks[c]["mainsend"]]
        for s in ctx["recvs"].get(tid, []):
            sk = self._keys(ctx, s["src"])
            deps.append(("s", s["src"], sk[0] if s["mode"] == 3 else sk[1], s["mode"], round(s["vol"], 9), s["src_chan"], s["dst_chan"]))
        input_spec = {"nchan": tr["nchan"], "stem": tr["stem"], "stem_pos": tr["stem_pos"], "stem_stat": self._file_stat(ctx, tr["stem"])}
        pre_input_key = self.cache.hash_obj([ctx["cache_win_key"], input_spec, deps])
        ctx["pre_input_memo"][tid] = pre_input_key
        pre_key = self.cache.hash_obj([pre_input_key, [self._fx_spec(ctx, fx) for fx in tr["fx"]]])
        post_key = self.cache.hash_obj([pre_key, tr["vol"], tr["pan"], tr["muted"], self._env_sig(ctx, tr["volenv"]), self._env_sig(ctx, tr["panenv"])])
        ctx["visiting"].discard(tid)
        memo[tid] = (pre_key, post_key)
        return memo[tid]

    def _eval_pre(self, ctx: dict[str, Any], tid: int, *, store_ctx: bool = True) -> np.ndarray | None:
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
            x = self.cache.load_stem(tr["stem"], ctx["start"] + int(round((g.song_t0 - tr["stem_pos"]) * sr)), n)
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
                raise ValueError(f"send into channel {s['dst_chan']} of {nch}-channel track {tr['name']}")
            if a is not None:
                buf = _acc(buf, a, s["dst_chan"], s["vol"])
        out: np.ndarray | None = None
        if buf is not None and np.any(buf[:, :2]):
            use_fxp = len(tr["fx"]) >= 2 and (tid in ctx["region"] or tid in ctx["cacheable"])
            buf = self._run_fx_chain(ctx, tr["fx"], buf, ctx["pre_input_memo"][tid], tr["name"], allow_last_prefix=(tid in ctx["region"]), enable_prefix_cache=use_fxp)
            out = np.ascontiguousarray(buf[:, :2], dtype=np.float32)
        del buf
        cost = time.perf_counter() - t_start
        if tid in ctx["cacheable"] and (out is None or cost >= self.min_cache_cost_s):
            self.cache.put_any(k, {"a": out}, cost)
        if store_ctx:
            ctx["pre"][tid] = out
        return out

    def _eval_post(self, ctx: dict[str, Any], tid: int, *, pre_override: Any = _UNSET, store_ctx: bool = True) -> np.ndarray | None:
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
                        post *= np.stack([np.minimum(1.0, 1.0 - pan), np.minimum(1.0, 1.0 + pan)], axis=1).astype(np.float32)
                    out = post if np.any(post) else None
        if store_ctx:
            ctx["post"][tid] = out
        return out

    def _eval_waves_parallel(self, ctx: dict[str, Any], taps: tuple[int, ...], *, include_top: bool = True, post_fader_taps: bool = False) -> None:
        g, children, recvs = ctx["g"], ctx["children"], ctx["recvs"]
        top_roots = [tid for tid in sorted(children.get(0, [])) if g.tracks[tid]["mainsend"]] if include_top else []
        tap_roots = [g.tid(orig) for orig in taps if orig != 0]
        for tid in top_roots + tap_roots:
            self._keys(ctx, tid)
        need_post, vis_post, vis_pre, cache_hits, uncached_pre = set(), set(), set(), set(), set()

        def _visit(tid: int, as_post: bool) -> None:
            if as_post:
                if tid in vis_post:
                    return
                vis_post.add(tid)
                need_post.add(tid)
                if g.tracks[tid]["muted"]:
                    return
            elif tid in vis_pre:
                return
            else:
                vis_pre.add(tid)
            if tid in cache_hits or tid in uncached_pre:
                return
            if (hit := self.cache.get_any("pre:" + ctx["key_memo"][tid][0])) is not None:
                ctx["pre"][tid] = hit["a"]
                cache_hits.add(tid)
                return
            uncached_pre.add(tid)
            for c in children.get(tid, []):
                if g.tracks[c]["mainsend"]:
                    _visit(c, True)
            for s in recvs.get(tid, []):
                if s["mode"] == 0:
                    _visit(s["src"], True)
                elif s["mode"] == 3 and s["src_chan"] == 0:
                    _visit(s["src"], False)
                else:
                    raise NotImplementedError(f"send mode {s['mode']} (src_chan={s['src_chan']}) not supported")

        for tid in top_roots:
            _visit(tid, True)
        for tid in tap_roots:
            _visit(tid, bool(post_fader_taps))
        for tid in sorted(need_post - uncached_pre):
            self._eval_post(ctx, tid)
        if not uncached_pre:
            return
        levels: dict[int, int] = {}

        def _level(tid: int) -> int:
            if tid not in levels:
                deps = [c for c in children.get(tid, []) if g.tracks[c]["mainsend"] and c in uncached_pre]
                deps.extend(s["src"] for s in recvs.get(tid, []) if s["src"] in uncached_pre)
                levels[tid] = 0 if not deps else 1 + max(_level(d) for d in deps)
            return levels[tid]

        by_level: dict[int, list[int]] = {}
        for tid in uncached_pre:
            by_level.setdefault(_level(tid), []).append(tid)

        def _eval_one(tid: int) -> tuple[int, np.ndarray | None, np.ndarray | None, bool]:
            pre_out = self._eval_pre(ctx, tid, store_ctx=False)
            hp = tid in need_post
            return tid, pre_out, (self._eval_post(ctx, tid, pre_override=pre_out, store_ctx=False) if hp else None), hp

        pool = self._get_pool()
        for lv in sorted(by_level):
            wave = sorted(by_level[lv])
            res_list = [_eval_one(wave[0])] if len(wave) == 1 else [f.result() for f in [pool.submit(_eval_one, tid) for tid in wave]]
            for tid, pre_out, post_out, hp in res_list:
                ctx["pre"][tid] = pre_out
                if hp:
                    ctx["post"][tid] = post_out

    def _eval_premaster(self, ctx: dict[str, Any], taps: tuple[int, ...] = (), post_fader_taps: bool = False) -> tuple[np.ndarray, str]:
        g = ctx["g"]
        top_roots = [tid for tid in sorted(ctx["children"].get(0, [])) if g.tracks[tid]["mainsend"]]
        for tid in top_roots:
            self._keys(ctx, tid)
        pm_hash = self.cache.hash_obj([ctx["cache_win_key"], [(tid, ctx["key_memo"][tid][1]) for tid in top_roots]])
        pm_hit = self.cache.get_any("premaster:" + pm_hash)
        if pm_hit is not None and pm_hit["a"] is not None and pm_hit["a"].shape == (ctx["n"], 2):
            if self.threads > 1 and taps:
                self._eval_waves_parallel(ctx, taps, include_top=False, post_fader_taps=post_fader_taps)
            return pm_hit["a"], pm_hash
        t_pm0 = time.perf_counter()
        if self.threads > 1:
            self._eval_waves_parallel(ctx, taps, include_top=True, post_fader_taps=post_fader_taps)
        premaster = np.zeros((ctx["n"], 2), dtype=np.float32)
        for tid in top_roots:
            if (a := self._eval_post(ctx, tid)) is not None:
                premaster += a
        pm_cost = time.perf_counter() - t_pm0
        self.cache.put_any("premaster:" + pm_hash, {"a": premaster}, pm_cost, ram_cost_s=max(pm_cost, self.min_cache_cost_s))
        return premaster, pm_hash

    def render(self, g: Graph, t0_s: float, dur_s: float, taps: tuple[int, ...] = (), volatile: tuple[int, ...] | None = None, return_premaster: bool = True, post_fader_taps: bool = False) -> dict[str, Any]:
        """Render song-time window `[t0_s, t0_s + dur_s)` returning `mix`, `premaster`, and `taps`."""
        ctx, n_pre = self._build_ctx(g, t0_s, dur_s, self.preroll_s, volatile)
        try:
            premaster, pm_hash = self._eval_premaster(ctx, taps=taps, post_fader_taps=post_fader_taps)
            if not taps:
                ctx["pre"].clear()
                ctx["post"].clear()
            mix = self._run_fx_chain(ctx, g.master["fx"], premaster, pm_hash, "MASTER", allow_last_prefix=True, enable_prefix_cache=True)
            mgain = np.full(ctx["n"], g.master["vol"], dtype=np.float32)
            if (mve := self._env(g, g.master["volenv"], ctx["t_proj"])) is not None:
                mgain = mgain * mve.astype(np.float32, copy=False)
            out: dict[str, Any] = {"mix": (mix[n_pre:] * mgain[n_pre:, None]).astype(np.float32, copy=False), "premaster": premaster[n_pre:].copy() if return_premaster else None, "taps": {}}
            for orig in taps:
                p = self._eval_post(ctx, g.tid(orig)) if post_fader_taps else self._eval_pre(ctx, g.tid(orig))
                out["taps"][orig] = np.zeros((ctx["n"] - n_pre, 2), dtype=np.float32) if p is None else p[n_pre:, :2].copy()
            return out
        finally:
            ctx["pre"].clear()
            ctx["post"].clear()
            ctx.clear()

    def render_batch(self, jobs: list[dict[str, Any]], workers: int | None = None) -> list[dict[str, Any]]:
        """Render a batch of jobs in parallel, ordered section-major for cache locality."""
        if not jobs:
            return []
        eff_workers = default_workers() if workers is None else max(1, int(workers))
        sec_groups: dict[tuple[float, float], list[int]] = {}
        for idx, j in enumerate(jobs):
            sec_groups.setdefault((round(float(j["t0_s"]), 9), round(float(j["dur_s"]), 9)), []).append(idx)
        results: list[dict[str, Any] | None] = [None] * len(jobs)

        def _run_one(idx: int) -> tuple[int, dict[str, Any]]:
            j = jobs[idx]
            return idx, self.render(j["graph"], float(j["t0_s"]), float(j["dur_s"]), taps=tuple(j.get("taps") or ()), volatile=j.get("volatile", None), return_premaster=bool(j.get("return_premaster", True)), post_fader_taps=bool(j.get("post_fader_taps", False)))

        if eff_workers <= 1 or len(jobs) == 1:
            for idxs in sec_groups.values():
                for idx in idxs:
                    _, results[idx] = _run_one(idx)
            return results  # type: ignore[return-value]
        with ThreadPoolExecutor(max_workers=min(eff_workers, len(jobs))) as pool:
            if len(sec_groups) == 1 or not any(len(v) > 1 for v in sec_groups.values()):
                for fut in [pool.submit(_run_one, idx) for idxs in sec_groups.values() for idx in idxs]:
                    idx, res = fut.result()
                    results[idx] = res
                return results  # type: ignore[return-value]
            warm_to_rest = {pool.submit(_run_one, idxs[0]): idxs[1:] for idxs in sec_groups.values()}
            rest_futs = []
            for wf in as_completed(warm_to_rest):
                idx, res = wf.result()
                results[idx] = res
                rest_futs.extend(pool.submit(_run_one, r_idx) for r_idx in warm_to_rest[wf])
            for fut in rest_futs:
                idx, res = fut.result()
                results[idx] = res
        return results  # type: ignore[return-value]

    def prepare_master_session(self, g: Graph, sections: Any, preroll_s: float = 3.0, *, workers: int | None = None) -> MasterSession:
        """Precompute and pin float32 premaster buffers per section for master-only sweeps."""
        return create_master_session(self, g, sections, preroll_s=preroll_s, workers=workers, normalize_fn=normalize_sections, default_workers_fn=default_workers)

    @staticmethod
    def build_proxy_master_graph(g: Graph, *, js_path: str | None = None, sliders: Sequence[float] | None = None, name: str | None = None, ceiling_dbtp: float = -1.2, drive_db: float = 0.0) -> Graph:
        return build_proxy_master_graph(g, js_path=js_path, sliders=sliders, name=name, ceiling_dbtp=ceiling_dbtp, drive_db=drive_db)


__all__ = ["Renderer", "default_workers"]
