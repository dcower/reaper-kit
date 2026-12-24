"""Song-agnostic DAG min-cut pre-bus stem freeze planner for REAPER `.rpp` projects."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..config import PluginRegistry
from ..rpp import RppIndex, active_track_closure
from .freeze_models import (
    FreezePlan,
    FreezeStemTap,
    PartitionStrategy,
    TapEdge,
    _group_fx_envs,
    _quick_stem_sha256,
    build_children_map,
    detect_song_bounds,
    is_fx_emulatable,
    items_require_freeze,
    new_guid,
    parse_jsfx_in_pins,
    slugify,
    subtree,
    transitive_deps,
)


class AutoDagPartitionStrategy:
    """Song-agnostic DAG min-cut partitioner keeping all emulatable buses live."""

    def __init__(
        self,
        *,
        plugins: PluginRegistry | None = None,
        jsfx_in_pins_fn: Callable[[str], int] | None = None,
    ) -> None:
        self.plugins = plugins
        self.jsfx_in_pins_fn = jsfx_in_pins_fn

    def plan(
        self,
        rpp_path: str | Path,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        song_query: str | None = None,
        cache_dir: str | Path | None = None,
        plugins: PluginRegistry | None = None,
    ) -> FreezePlan:
        rpp_p = Path(rpp_path).expanduser().resolve()
        if not rpp_p.exists():
            raise FileNotFoundError(f"RPP not found: {rpp_p}")
        eff_plugins = plugins if plugins is not None else self.plugins

        with RppIndex(rpp_p, cache_dir=cache_dir) as idx:
            sr = int(str(idx.get_meta().get("samplerate", "44100")).split()[0])
            if song_query and (start_s is None or end_s is None):
                song = idx.find_song(song_query)
                s0, s1, song_name = float(song["start_s"]), float(song["end_s"]), str(song["name"])
            elif start_s is None or end_s is None:
                s0, s1 = detect_song_bounds(idx)
                song_name = rpp_p.stem
            else:
                s0, s1, song_name = float(start_s), float(end_s), song_query or rpp_p.stem
            if s1 <= s0:
                raise ValueError(f"Invalid freeze range: start_s={s0} >= end_s={s1}")
            tmap = idx.get_track_map()
            act_set, items_by_track, active_sends_by_dst = active_track_closure(idx, s0, s1)
            fx_rows, envs = idx.get_fx(), idx.get_all_envelopes(active_only=True)

        fx_envs = _group_fx_envs(envs)
        out_edges: dict[int, list[dict[str, Any]]] = defaultdict(list)
        in_edges: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ti in sorted(act_set):
            tr, p = tmap[ti], int(tmap[ti]["parent_idx"] or 0)
            if tr["mainsend"] and (p == 0 or p in act_set):
                fe: dict[str, Any] = {
                    "src": ti,
                    "dst": p,
                    "kind": "folder",
                    "mode": 0,
                    "src_chan": 0,
                    "dst_chan": 0,
                    "vol_db": 0.0,
                }
                out_edges[ti].append(fe)
                in_edges[p].append(fe)
        for dst, slist in active_sends_by_dst.items():
            for s in slist:
                se: dict[str, Any] = {
                    "src": int(s["src_idx"]),
                    "dst": int(dst),
                    "kind": "send",
                    "mode": int(s["mode"]),
                    "src_chan": int(s["src_chan"]),
                    "dst_chan": int(s["dst_chan"]),
                    "vol_db": float(s["vol_db"]),
                }
                out_edges[se["src"]].append(se)
                in_edges[dst].append(se)

        audible: set[int] = set()
        stk, seen = [0], {0}
        while stk:
            for e in in_edges.get(stk.pop(), ()):
                if e["src"] not in seen:
                    seen.add(e["src"])
                    audible.add(e["src"])
                    stk.append(e["src"])

        dirty: dict[int, list[str]] = defaultdict(list)
        master_bad: list[str] = []
        for fx in fx_rows:
            ti = int(fx["track_idx"])
            if ti != 0 and ti not in audible:
                continue
            ok, rsn = is_fx_emulatable(
                fx,
                fx_envs.get(int(fx["id"]), ()),
                plugins=eff_plugins,
                jsfx_in_pins_fn=self.jsfx_in_pins_fn,
            )
            if not ok:
                (master_bad if ti == 0 else dirty[ti]).append(
                    f"T0#{int(fx['slot_idx']) + 1}:{fx['name']}" if ti == 0 else rsn
                )

        for ti in sorted(audible):
            if ir := items_require_freeze(items_by_track.get(ti, ())):
                dirty[ti].append(ir)
            for e in out_edges.get(ti, ()):
                if e["kind"] == "send" and e["dst"] in (audible | {0}):
                    if e["mode"] == 1:
                        dirty[ti].append(f"pre_fx_send_mode1->T{e['dst']}")
                    elif e["mode"] == 3 and e["src_chan"] != 0:
                        dirty[ti].append(f"pre_fader_multichan_send->T{e['dst']}")

        freeze_set, q = set(dirty), list(dirty)
        while q:
            for e in in_edges.get(q.pop(), ()):
                if e["src"] in audible and e["src"] not in freeze_set:
                    freeze_set.add(e["src"])
                    q.append(e["src"])

        live_set, live_w_master = audible - freeze_set, (audible - freeze_set) | {0}
        f_children: dict[int, list[int]] = defaultdict(list)
        for ti in freeze_set:
            if (p := int(tmap[ti]["parent_idx"] or 0)) in freeze_set and tmap[ti]["mainsend"]:
                f_children[p].append(ti)

        def _walk(seeds: Sequence[int], nxt_fn: Callable[[int], Any]) -> list[int]:
            vis: set[int] = set()
            st = [x for x in seeds if x in freeze_set]
            while st:
                if (u := st.pop()) not in vis:
                    vis.add(u)
                    st.extend(v for v in nxt_fn(u) if v in freeze_set and v not in vis)
            return sorted(vis)

        def _up(seeds: Sequence[int]) -> list[int]:
            return _walk(seeds, lambda u: (e["src"] for e in in_edges.get(u, ())))

        def _sub(roots: Sequence[int]) -> list[int]:
            return _walk(roots, lambda u: f_children.get(u, ()))

        folder_cuts: dict[int, list[int]] = defaultdict(list)
        send_cuts: list[dict[str, Any]] = []
        for u in sorted(freeze_set):
            for e in out_edges.get(u, ()):
                if e["dst"] in live_w_master:
                    (
                        folder_cuts[e["dst"]].append(u)
                        if e["kind"] == "folder"
                        else send_cuts.append(e)
                    )

        stems: list[FreezeStemTap] = []
        used_ids, owned_direct, double_counted = set(), set(), set()

        def _uid(base: str) -> str:
            sid, k = base, 2
            while sid in used_ids:
                sid, k = f"{base}_{k}", k + 1
            used_ids.add(sid)
            return sid

        def _claim(tracks: Sequence[int]) -> list[int]:
            for t in tracks:
                if t in owned_direct:
                    double_counted.add(t)
                owned_direct.add(t)
            return sorted(set(tracks))

        for dst in sorted(folder_cuts):
            leaves: list[int] = []
            folders: list[int] = []
            for u in sorted(folder_cuts[dst]):
                (folders if (dst == 0 or f_children.get(u)) else leaves).append(u)
            for u in folders:
                sid, taps = _uid(f"t{u}_{slugify(tmap[u]['name'])}"), [TapEdge(u)]
                direct, deps = _claim(_sub([u])), _up([u])
                fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
                stems.append(
                    FreezeStemTap(
                        sid,
                        dst,
                        0,
                        taps,
                        direct,
                        deps,
                        "child_of_bus",
                        "folder_cut",
                        True,
                        True,
                        fp,
                        f"Folder cut T{u}->T{dst}",
                    )
                )
            if leaves:
                bn = tmap[dst]["name"] if dst > 0 else "master"
                base = (
                    f"t{leaves[0]}_{slugify(tmap[leaves[0]]['name'])}"
                    if len(leaves) == 1
                    else f"b{dst}_{slugify(bn, 'bus')}_stems"
                )
                sid, taps = _uid(base), [TapEdge(u) for u in leaves]
                direct, deps = _claim(leaves), _up(leaves)
                fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
                stems.append(
                    FreezeStemTap(
                        sid,
                        dst,
                        0,
                        taps,
                        direct,
                        deps,
                        "child_of_bus",
                        "leaf_cut",
                        True,
                        True,
                        fp,
                        f"Grouped {len(leaves)} leaf cut(s)->T{dst}",
                    )
                )

        folder_owned = (
            set().union(*(_sub(us) for us in folder_cuts.values())) if folder_cuts else set()
        )
        for e in sorted(
            send_cuts, key=lambda x: (x["dst"], x["src"], x["src_chan"], x["dst_chan"], x["mode"])
        ):
            u, dst = int(e["src"]), int(e["dst"])
            tag = (
                f"sc{e['dst_chan']}"
                if e["dst_chan"] >= 2
                else (f"ch{e['src_chan']}" if e["src_chan"] > 0 else f"m{e['mode']}")
            )
            sid, taps, deps = (
                _uid(f"t{u}_to_t{dst}_{tag}_{slugify(tmap[u]['name'], 'send')}"),
                [TapEdge(u, e["mode"], e["src_chan"], e["vol_db"])],
                _up([u]),
            )
            direct = _claim([t for t in deps if t not in owned_direct and t not in folder_owned])
            fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
            mm = "sidechain_send" if e["dst_chan"] >= 2 else "child_of_bus"
            stems.append(
                FreezeStemTap(
                    sid,
                    dst,
                    e["dst_chan"],
                    taps,
                    direct,
                    deps,
                    mm,
                    "send_cut",
                    e["mode"] != 3,
                    True,
                    fp,
                    f"Send cut T{u}(m={e['mode']},ch={e['src_chan']}->{e['dst_chan']})->T{dst}",
                )
            )

        covered = set().union(*(set(s.dep_tracks) for s in stems)) if stems else set()
        unmapped = sorted((audible - (live_set | covered)) | (freeze_set - covered))
        double_counted |= live_set & freeze_set
        if unmapped or double_counted:
            raise RuntimeError(
                f"Min-cut coverage assertion failed: unmapped={unmapped}, double_counted={sorted(double_counted)}"
            )
        plan_h = hashlib.sha256(
            "|".join(f"{s.stem_id}:{s.fingerprint_sha256}" for s in stems).encode("utf-8")
        ).hexdigest()
        return FreezePlan(
            rpp_p,
            s0,
            s1,
            sr,
            sorted(audible),
            sorted(freeze_set),
            sorted(live_set),
            stems,
            dict(dirty),
            master_bad,
            unmapped,
            sorted(double_counted),
            plan_h,
            song_name,
        )


def compute_min_cut_freeze_plan(
    rpp_path: str | Path,
    start_s: float | None = None,
    end_s: float | None = None,
    *,
    song_query: str | None = None,
    cache_dir: str | Path | None = None,
    plugins: PluginRegistry | None = None,
    jsfx_in_pins_fn: Callable[[str], int] | None = None,
) -> FreezePlan:
    """Compute a song-agnostic DAG min-cut freeze plan for any REAPER `.rpp` project."""
    return AutoDagPartitionStrategy(plugins=plugins, jsfx_in_pins_fn=jsfx_in_pins_fn).plan(
        rpp_path, start_s=start_s, end_s=end_s, song_query=song_query, cache_dir=cache_dir
    )


__all__ = [
    "AutoDagPartitionStrategy",
    "FreezePlan",
    "FreezeStemTap",
    "PartitionStrategy",
    "TapEdge",
    "build_children_map",
    "compute_min_cut_freeze_plan",
    "detect_song_bounds",
    "is_fx_emulatable",
    "items_require_freeze",
    "new_guid",
    "parse_jsfx_in_pins",
    "slugify",
    "subtree",
    "transitive_deps",
]
