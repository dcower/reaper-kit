"""FX chain execution, level-wave parallel DAG scheduling, and batch dispatch for Renderer."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any

import numpy as np

from reaper_kit.rpp.decoders_cockos import reaeq_norm_to_bw, reaeq_norm_to_hz

from .dsp_nodes import apply_reacomp, apply_reaeq_with_envs
from .graph import Graph
from .jsfx_host import run_js_fx_node

if TYPE_CHECKING:
    from reaper_kit.config import PluginRegistry

    from .cache import RenderCache


class _RendererExecMixin:
    """FX-node, FX-chain prefix cache, parallel wave, and batch-render helpers."""

    if TYPE_CHECKING:
        cache: RenderCache
        registry: PluginRegistry
        auto_block_size: int
        min_cache_cost_s: float

        def _warn(self, msg: str) -> None: ...
        def _env(self, g: Graph, env_id: str | None, t: np.ndarray) -> np.ndarray | None: ...
        def _fx_spec(self, ctx: dict[str, Any], fx: dict[str, Any]) -> dict[str, Any]: ...
        def _keys(self, ctx: dict[str, Any], tid: int) -> tuple[str, str]: ...
        def _eval_pre(
            self, ctx: dict[str, Any], tid: int, *, store_ctx: bool = True
        ) -> np.ndarray | None: ...
        def _eval_post(
            self,
            ctx: dict[str, Any],
            tid: int,
            *,
            pre_override: Any = ...,
            store_ctx: bool = True,
        ) -> np.ndarray | None: ...
        def _get_pool(self) -> ThreadPoolExecutor: ...
        @staticmethod
        def _default_workers() -> int: ...
        def render(
            self,
            g: Graph,
            t0_s: float,
            dur_s: float,
            taps: tuple[int, ...] = (),
            volatile: tuple[int, ...] | None = None,
            return_premaster: bool = True,
            post_fader_taps: bool = False,
        ) -> dict[str, Any]: ...

    def _run_fx(
        self, g: Graph, fx: dict[str, Any], buf: np.ndarray, t: np.ndarray, where: str
    ) -> np.ndarray:
        if fx["offline"]:
            return buf
        if fx.get("inert"):
            self._warn(
                f"{where}/{fx['name']}: malformed VST chunk (0 state bytes) -> inert, skipped"
            )
            return buf
        byp = self._env(g, fx["byp_env"], t)
        if byp is not None:
            if np.all(byp >= 0.5):
                return buf
            if np.any(byp >= 0.5):
                self._warn(
                    f"{where}/{fx['name']}: bypass envelope toggles inside window (hard wet gate)"
                )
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
                fx,
                buf,
                t,
                g.sr,
                lambda eid, tt: self._env(g, eid, tt),
                where,
                registry=self.registry,
                auto_block_size=self.auto_block_size,
                warn_fn=self._warn,
            )
        elif kind == "reaeq":
            band_envs: dict[int, dict[int, np.ndarray]] = {}
            bands = fx["bands"]
            for pidx, eid in fx["param_envs"].items():
                b_i, what = divmod(int(pidx), 3)
                if b_i >= len(bands):
                    raise ValueError(f"{where}/{fx['name']}: param env {pidx} beyond band count")
                if what == 1:
                    raise NotImplementedError(
                        f"{where}/{fx['name']}: ReaEQ gain envelope not supported"
                    )
                ev = self._env(g, eid, t)
                assert ev is not None
                band_envs.setdefault(b_i, {})[what] = ev
            y = apply_reaeq_with_envs(
                buf,
                bands,
                g.sr,
                float(fx.get("eq_gain", 1.0)),
                band_envs,
                reaeq_norm_to_hz,
                reaeq_norm_to_bw,
            )
        elif kind == "reacomp":
            if fx["param_envs"]:
                raise NotImplementedError(
                    f"{where}/{fx['name']}: ReaComp parameter envelopes not supported"
                )
            y = apply_reacomp(buf, fx["comp"], g.sr)
        else:
            raise NotImplementedError(
                f"{where}: ACTIVE unsupported plugin {fx.get('plugin', fx['name'])!r}"
            )

        y = y.astype(np.float32, copy=False)
        if wet is not None:
            y -= buf
            y *= wet.astype(np.float32)[:, None]
            y += buf
        return y

    def _run_fx_chain(
        self,
        ctx: dict[str, Any],
        fx_list: list[dict[str, Any]],
        buf_in: np.ndarray,
        parent_hash: str,
        where: str,
        *,
        allow_last_prefix: bool,
        enable_prefix_cache: bool = True,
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
            if (
                k < len(fx_list) - 1 or allow_last_prefix
            ) and ram_cum_cost >= self.min_cache_cost_s:
                self.cache.put("fxp:" + prefix_hashes[k], {"a": buf_cur}, ram_cum_cost)
                ram_cum_cost = 0.0
        return buf_cur

    def _eval_waves_parallel(
        self,
        ctx: dict[str, Any],
        taps: tuple[int, ...],
        *,
        include_top: bool = True,
        post_fader_taps: bool = False,
    ) -> None:
        g, children, recvs = ctx["g"], ctx["children"], ctx["recvs"]
        top_roots = (
            [tid for tid in sorted(children.get(0, [])) if g.tracks[tid]["mainsend"]]
            if include_top
            else []
        )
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
                    raise NotImplementedError(
                        f"send mode {s['mode']} (src_chan={s['src_chan']}) not supported"
                    )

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
                deps = [
                    c
                    for c in children.get(tid, [])
                    if g.tracks[c]["mainsend"] and c in uncached_pre
                ]
                deps.extend(s["src"] for s in recvs.get(tid, []) if s["src"] in uncached_pre)
                levels[tid] = 0 if not deps else 1 + max(_level(d) for d in deps)
            return levels[tid]

        by_level: dict[int, list[int]] = {}
        for tid in uncached_pre:
            by_level.setdefault(_level(tid), []).append(tid)

        def _eval_one(tid: int) -> tuple[int, np.ndarray | None, np.ndarray | None, bool]:
            pre_out = self._eval_pre(ctx, tid, store_ctx=False)
            hp = tid in need_post
            return (
                tid,
                pre_out,
                (self._eval_post(ctx, tid, pre_override=pre_out, store_ctx=False) if hp else None),
                hp,
            )

        pool = self._get_pool()
        for lv in sorted(by_level):
            wave = sorted(by_level[lv])
            res_list = (
                [_eval_one(wave[0])]
                if len(wave) == 1
                else [f.result() for f in [pool.submit(_eval_one, tid) for tid in wave]]
            )
            for tid, pre_out, post_out, hp in res_list:
                ctx["pre"][tid] = pre_out
                if hp:
                    ctx["post"][tid] = post_out

    def render_batch(
        self, jobs: list[dict[str, Any]], workers: int | None = None
    ) -> list[dict[str, Any]]:
        """Render a batch of jobs in parallel, ordered section-major for cache locality."""
        if not jobs:
            return []
        eff_workers = self._default_workers() if workers is None else max(1, int(workers))
        sec_groups: dict[tuple[float, float], list[int]] = {}
        for idx, j in enumerate(jobs):
            sec_groups.setdefault(
                (round(float(j["t0_s"]), 9), round(float(j["dur_s"]), 9)), []
            ).append(idx)
        results: list[dict[str, Any] | None] = [None] * len(jobs)

        def _run_one(idx: int) -> tuple[int, dict[str, Any]]:
            j = jobs[idx]
            return idx, self.render(
                j["graph"],
                float(j["t0_s"]),
                float(j["dur_s"]),
                taps=tuple(j.get("taps") or ()),
                volatile=j.get("volatile", None),
                return_premaster=bool(j.get("return_premaster", True)),
                post_fader_taps=bool(j.get("post_fader_taps", False)),
            )

        if eff_workers <= 1 or len(jobs) == 1:
            for idxs in sec_groups.values():
                for idx in idxs:
                    _, results[idx] = _run_one(idx)
            return results  # type: ignore[return-value]
        with ThreadPoolExecutor(max_workers=min(eff_workers, len(jobs))) as pool:
            if len(sec_groups) == 1 or not any(len(v) > 1 for v in sec_groups.values()):
                for fut in [
                    pool.submit(_run_one, idx) for idxs in sec_groups.values() for idx in idxs
                ]:
                    idx, res = fut.result()
                    results[idx] = res
                return results  # type: ignore[return-value]
            warm_to_rest = {
                pool.submit(_run_one, idxs[0]): idxs[1:] for idxs in sec_groups.values()
            }
            rest_futs: list[Any] = []
            for wf in as_completed(warm_to_rest):
                idx, res = wf.result()
                results[idx] = res
                rest_futs.extend(pool.submit(_run_one, r_idx) for r_idx in warm_to_rest[wf])
            for fut in rest_futs:
                idx, res = fut.result()
                results[idx] = res
        return results  # type: ignore[return-value]


__all__ = ["_RendererExecMixin"]
