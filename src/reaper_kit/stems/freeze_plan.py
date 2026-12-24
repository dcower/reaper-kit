"""Song-agnostic DAG min-cut pre-bus stem freeze planner for REAPER `.rpp` projects."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..config import PluginRegistry
from ..rpp import RppIndex, active_track_closure

_LOG = logging.getLogger(__name__)
_IN_PIN_RE = re.compile(r"^\s*in_pin\s*:\s*(.*)$", re.IGNORECASE)
_SECTION_RE = re.compile(r"^\s*@(?:init|slider|block|sample|gfx|serialize)\b", re.IGNORECASE)


def slugify(name: str, fallback: str = "stem") -> str:
    """Convert an arbitrary track or region name into a filesystem-safe identifier."""
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:36] or fallback


def new_guid() -> str:
    """Generate an uppercase brace-wrapped REAPER GUID."""
    return "{" + str(uuid.uuid4()).upper() + "}"


def build_children_map(tracks: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    """Map parent track index (0 for root/master) to direct child track indices."""
    children: dict[int, list[int]] = {}
    for t in tracks:
        ti = int(t["idx"])
        if ti != 0:
            children.setdefault(int(t.get("parent_idx") or 0), []).append(ti)
    return children


def subtree(root_idx: int, children_map: Mapping[int, Sequence[int]]) -> list[int]:
    """Return depth-first preorder list of `root_idx` and all folder descendants."""
    out: list[int] = []
    stack = [int(root_idx)]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(int(ch) for ch in reversed(children_map.get(cur, ())))
    return out


def transitive_deps(
    seed_tracks: Sequence[int],
    children_map: Mapping[int, Sequence[int]],
    sends_by_dst: Mapping[int, Sequence[Mapping[str, Any]]],
    tmap: Mapping[int, Mapping[str, Any]],
    stop_tracks: set[int] | frozenset[int] | None = None,
) -> list[int]:
    """Compute upstream audio dependency closure (folder descendants + active AUXRECV sources)."""
    seen: set[int] = set()
    stack = [int(t) for t in seed_tracks]
    stops = stop_tracks or frozenset()
    while stack:
        ti = stack.pop()
        if ti in seen or ti == 0 or ti not in tmap:
            continue
        seen.add(ti)
        if ti in stops:
            continue
        stack.extend(int(ch) for ch in children_map.get(ti, ()) if int(ch) not in seen)
        stack.extend(
            int(s["src_idx"]) for s in sends_by_dst.get(ti, ())
            if not s.get("muted") and int(s["src_idx"]) != 0 and int(s["src_idx"]) not in seen
        )
    return sorted(seen)


def parse_jsfx_in_pins(jsfx_file: str | Path) -> int:
    """Count audio input pins declared in a JSFX header (`in_pin:none` => 0, omitted => 2)."""
    saw_decl, count = False, 0
    with open(jsfx_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if _SECTION_RE.match(line):
                break
            if (m := _IN_PIN_RE.match(line)):
                saw_decl = True
                label = m.group(1).strip().lower()
                if label and label != "none":
                    count += 1
    return count if saw_decl else 2


@dataclass(frozen=True)
class TapEdge:
    """Single AUXRECV tap feeding a freeze stem capture track."""
    src_track: int
    mode: int = 0
    src_chan: int = 0
    vol_db: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"src_track": self.src_track, "mode": self.mode, "src_chan": self.src_chan, "vol_db": round(self.vol_db, 4)}


@dataclass
class FreezeStemTap:
    """Specification of a single frozen pre-bus stem and its mount target."""
    stem_id: str
    target_bus: int
    dst_chan: int
    taps: list[TapEdge]
    direct_tracks: list[int]
    dep_tracks: list[int]
    mount_mode: str = "child_of_bus"
    category: str = "auto"
    include_tap_track_post_fx: bool = True
    is_active_in_song: bool = True
    fingerprint_sha256: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem_id": self.stem_id, "category": self.category, "target_bus": self.target_bus,
            "dst_chan": self.dst_chan, "mount_mode": self.mount_mode,
            "taps": [t.to_dict() for t in self.taps], "direct_tracks": list(self.direct_tracks),
            "dep_tracks": list(self.dep_tracks), "include_tap_track_post_fx": self.include_tap_track_post_fx,
            "is_active_in_song": self.is_active_in_song, "fingerprint_sha256": self.fingerprint_sha256,
            "notes": self.notes,
        }


@dataclass
class FreezePlan:
    """Complete pre-bus stem freeze partition plan for an `.rpp` window."""
    rpp_path: Path
    start_s: float
    end_s: float
    sr: int
    audible_tracks: list[int]
    freeze_upstream: list[int]
    live_buses: list[int]
    stems: list[FreezeStemTap]
    dirty_reasons: dict[int, list[str]] = field(default_factory=dict)
    master_non_emulatable_fx: list[str] = field(default_factory=list)
    unmapped_tracks: list[int] = field(default_factory=list)
    double_counted_tracks: list[int] = field(default_factory=list)
    plan_sha256: str = ""
    song_name: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpp_path": str(self.rpp_path), "song_name": self.song_name,
            "start_s": round(self.start_s, 6), "end_s": round(self.end_s, 6),
            "duration_s": round(self.duration_s, 6), "sr": self.sr,
            "audible_count": len(self.audible_tracks), "freeze_upstream_count": len(self.freeze_upstream),
            "live_bus_count": len(self.live_buses), "stem_count": len(self.stems),
            "live_buses": list(self.live_buses), "freeze_upstream": list(self.freeze_upstream),
            "stems": [s.to_dict() for s in self.stems],
            "dirty_reasons": {str(k): v for k, v in sorted(self.dirty_reasons.items())},
            "master_non_emulatable_fx": list(self.master_non_emulatable_fx),
            "unmapped_tracks": list(self.unmapped_tracks),
            "double_counted_tracks": list(self.double_counted_tracks),
            "plan_sha256": self.plan_sha256,
        }


def is_fx_emulatable(
    fx: Mapping[str, Any],
    fx_envs: Sequence[Mapping[str, Any]] = (),
    *,
    plugins: PluginRegistry | None = None,
    jsfx_in_pins_fn: Callable[[str], int] | None = None,
) -> tuple[bool, str]:
    """Return `(emulatable, reason)` for native headless DSP graph emulation."""
    if fx.get("offline"):
        return True, "offline"
    if not fx.get("is_active") and not fx.get("has_bypass_env"):
        return True, "inactive"
    ptype, name = str(fx.get("plugin_type") or "").upper(), str(fx.get("name") or "")
    name_lo = name.lower()
    pidxs = [str(e.get("param_idx") or "").split(":", 1)[0] for e in fx_envs if not str(e.get("param_idx") or "").endswith((":wet", ":bypass"))]
    if ptype == "JS":
        jp = str(fx.get("js_path") or "").strip()
        if jp.lower() == "utility/volume":
            return True, "utility_volume"
        reg = plugins if plugins is not None else PluginRegistry.default()
        try:
            resolved = reg.resolve_jsfx(jp)
            pins = int(jsfx_in_pins_fn(jp)) if jsfx_in_pins_fn is not None else parse_jsfx_in_pins(resolved)
        except (FileNotFoundError, OSError, ValueError) as exc:
            _LOG.debug("Unresolved JSFX %s during freeze planning: %s", jp, exc)
            return False, f"unresolved_jsfx:{jp}"
        return (True, "jsfx") if pins > 0 else (False, f"generator_jsfx:{jp}")
    if ptype == "VST" and "reaeq" in name_lo and "reaxcomp" not in name_lo:
        return (False, "reaeq_gain_env") if any(p.isdigit() and (int(p) % 3) == 1 for p in pidxs) else (True, "reaeq")
    if ptype == "VST" and "reacomp" in name_lo and "reaxcomp" not in name_lo:
        return (False, "reacomp_param_env") if pidxs else (True, "reacomp")
    return False, f"non_emulatable_fx:{ptype}:{name}"


def _group_fx_envs(envs: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    out: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for e in envs:
        if e.get("fx_id") is not None:
            out[int(e["fx_id"])].append(e)
    return out


def detect_song_bounds(idx: RppIndex) -> tuple[float, float]:
    """Auto-detect `[start_s, end_s]` from audible items, render range, or regions."""
    tmap = idx.get_track_map()
    aud = [it for it in idx.get_items_in_range(0.0, 1e12, unmuted_only=True) if (t := tmap.get(it["track_idx"])) and not t["effective_muted"]]
    if aud and (s1 := max(float(it["end_s"]) for it in aud)) > (s0 := min(float(it["pos_s"]) for it in aud)):
        return s0, s1
    rr = str(idx.get_meta().get("render_range", "")).split()
    if len(rr) >= 3 and float(rr[2]) > float(rr[1]):
        return float(rr[1]), float(rr[2])
    regs = [r for r in idx.get_regions() if float(r["end_s"]) > float(r["start_s"])]
    if regs:
        return min(float(r["start_s"]) for r in regs), max(float(r["end_s"]) for r in regs)
    raise ValueError("Cannot auto-detect song bounds: no audible items, render range, or regions found.")


def items_require_freeze(items: Sequence[Mapping[str, Any]]) -> str | None:
    """Return a reason string when a track's items require pre-bus stem freezing."""
    if not items:
        return None
    if len(items) > 1:
        return f"multi_items:{len(items)}"
    it = items[0]
    if str(it.get("active_type") or "").upper() != "WAVE":
        return f"non_wave_item:{it.get('active_type')}"
    if int(it.get("sm_count") or 0) > 0:
        return "stretch_markers"
    if abs(float(it.get("playrate") or 1.0) - 1.0) > 1e-4 or abs(float(it.get("pitch_st") or 0.0)) > 1e-4:
        return "rate_or_pitch"
    if float(it.get("fadein_s") or 0.0) > 1e-5 or float(it.get("fadeout_s") or 0.0) > 1e-5:
        return "item_fades"
    if abs(float(it.get("vol_db") or 0.0)) > 1e-3 or abs(float(it.get("take_vol_db") or 0.0)) > 1e-3:
        return "item_gain"
    return None


def _quick_stem_sha256(
    rpp_path: Path, stem_id: str, taps: Sequence[TapEdge], dep_tracks: Sequence[int],
    tmap: Mapping[int, Mapping[str, Any]], items_by_track: Mapping[int, Sequence[Mapping[str, Any]]],
    start_s: float, end_s: float,
) -> str:
    h = hashlib.sha256(f"{stem_id}|{start_s:.6f}|{end_s:.6f}|".encode("utf-8"))
    for tp in taps:
        h.update(f"tap:{tp.src_track}:{tp.mode}:{tp.src_chan}:{tp.vol_db:.4f}|".encode("utf-8"))
    media: set[str] = set()
    with open(rpp_path, "rb") as f:
        for ti in sorted(dep_tracks):
            if (tr := tmap.get(ti)) is None:
                continue
            h.update(f"T{ti}:".encode("ascii"))
            f.seek(int(tr["byte_start"]))
            h.update(f.read(max(0, int(tr["byte_end"]) - int(tr["byte_start"]))))
            media.update(str(it["active_file"]) for it in items_by_track.get(ti, ()) if it.get("active_file"))
    for mf in sorted(media):
        mp = Path(mf) if Path(mf).is_absolute() else (rpp_path.parent / mf)
        try:
            st = os.stat(mp)
            h.update(f"M:{mf}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"M:{mf}:missing|".encode("utf-8"))
    return h.hexdigest()


@runtime_checkable
class PartitionStrategy(Protocol):
    """Protocol for pluggable pre-bus stem freeze partition strategies."""

    def plan(
        self, rpp_path: str | Path, *, start_s: float | None = None, end_s: float | None = None,
        song_query: str | None = None, cache_dir: str | Path | None = None, plugins: PluginRegistry | None = None,
    ) -> FreezePlan: ...


class AutoDagPartitionStrategy:
    """Song-agnostic DAG min-cut partitioner keeping all emulatable buses live."""

    def __init__(self, *, plugins: PluginRegistry | None = None, jsfx_in_pins_fn: Callable[[str], int] | None = None) -> None:
        self.plugins = plugins
        self.jsfx_in_pins_fn = jsfx_in_pins_fn

    def plan(
        self, rpp_path: str | Path, *, start_s: float | None = None, end_s: float | None = None,
        song_query: str | None = None, cache_dir: str | Path | None = None, plugins: PluginRegistry | None = None,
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
                e = {"src": ti, "dst": p, "kind": "folder", "mode": 0, "src_chan": 0, "dst_chan": 0, "vol_db": 0.0}
                out_edges[ti].append(e); in_edges[p].append(e)
        for dst, slist in active_sends_by_dst.items():
            for s in slist:
                e = {"src": int(s["src_idx"]), "dst": int(dst), "kind": "send", "mode": int(s["mode"]),
                     "src_chan": int(s["src_chan"]), "dst_chan": int(s["dst_chan"]), "vol_db": float(s["vol_db"])}
                out_edges[e["src"]].append(e); in_edges[dst].append(e)

        audible: set[int] = set()
        stk, seen = [0], {0}
        while stk:
            for e in in_edges.get(stk.pop(), ()):
                if e["src"] not in seen:
                    seen.add(e["src"]); audible.add(e["src"]); stk.append(e["src"])

        dirty: dict[int, list[str]] = defaultdict(list)
        master_bad: list[str] = []
        for fx in fx_rows:
            ti = int(fx["track_idx"])
            if ti != 0 and ti not in audible:
                continue
            ok, rsn = is_fx_emulatable(fx, fx_envs.get(int(fx["id"]), ()), plugins=eff_plugins, jsfx_in_pins_fn=self.jsfx_in_pins_fn)
            if not ok:
                (master_bad if ti == 0 else dirty[ti]).append(f"T0#{int(fx['slot_idx']) + 1}:{fx['name']}" if ti == 0 else rsn)

        for ti in sorted(audible):
            if (ir := items_require_freeze(items_by_track.get(ti, ()))):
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
                    freeze_set.add(e["src"]); q.append(e["src"])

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
                    vis.add(u); st.extend(v for v in nxt_fn(u) if v in freeze_set and v not in vis)
            return sorted(vis)

        _up = lambda seeds: _walk(seeds, lambda u: (e["src"] for e in in_edges.get(u, ())))
        _sub = lambda roots: _walk(roots, lambda u: f_children.get(u, ()))

        folder_cuts: dict[int, list[int]] = defaultdict(list)
        send_cuts: list[dict[str, Any]] = []
        for u in sorted(freeze_set):
            for e in out_edges.get(u, ()):
                if e["dst"] in live_w_master:
                    (folder_cuts[e["dst"]].append(u) if e["kind"] == "folder" else send_cuts.append(e))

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
            leaves, folders = [], []
            for u in sorted(folder_cuts[dst]):
                (folders if (dst == 0 or f_children.get(u)) else leaves).append(u)
            for u in folders:
                sid, taps = _uid(f"t{u}_{slugify(tmap[u]['name'])}"), [TapEdge(u)]
                direct, deps = _claim(_sub([u])), _up([u])
                fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
                stems.append(FreezeStemTap(sid, dst, 0, taps, direct, deps, "child_of_bus", "folder_cut", True, True, fp, f"Folder cut T{u}->T{dst}"))
            if leaves:
                bn = tmap[dst]["name"] if dst > 0 else "master"
                base = f"t{leaves[0]}_{slugify(tmap[leaves[0]]['name'])}" if len(leaves) == 1 else f"b{dst}_{slugify(bn, 'bus')}_stems"
                sid, taps = _uid(base), [TapEdge(u) for u in leaves]
                direct, deps = _claim(leaves), _up(leaves)
                fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
                stems.append(FreezeStemTap(sid, dst, 0, taps, direct, deps, "child_of_bus", "leaf_cut", True, True, fp, f"Grouped {len(leaves)} leaf cut(s)->T{dst}"))

        folder_owned = set().union(*(_sub(us) for us in folder_cuts.values())) if folder_cuts else set()
        for e in sorted(send_cuts, key=lambda x: (x["dst"], x["src"], x["src_chan"], x["dst_chan"], x["mode"])):
            u, dst = e["src"], e["dst"]
            tag = f"sc{e['dst_chan']}" if e["dst_chan"] >= 2 else (f"ch{e['src_chan']}" if e["src_chan"] > 0 else f"m{e['mode']}")
            sid, taps, deps = _uid(f"t{u}_to_t{dst}_{tag}_{slugify(tmap[u]['name'], 'send')}"), [TapEdge(u, e["mode"], e["src_chan"], e["vol_db"])], _up([u])
            direct = _claim([t for t in deps if t not in owned_direct and t not in folder_owned])
            fp = _quick_stem_sha256(rpp_p, sid, taps, deps, tmap, items_by_track, s0, s1)
            mm = "sidechain_send" if e["dst_chan"] >= 2 else "child_of_bus"
            stems.append(FreezeStemTap(sid, dst, e["dst_chan"], taps, direct, deps, mm, "send_cut", e["mode"] != 3, True, fp, f"Send cut T{u}(m={e['mode']},ch={e['src_chan']}->{e['dst_chan']})->T{dst}"))

        covered = set().union(*(set(s.dep_tracks) for s in stems)) if stems else set()
        unmapped = sorted((audible - (live_set | covered)) | (freeze_set - covered))
        double_counted |= live_set & freeze_set
        if unmapped or double_counted:
            raise RuntimeError(f"Min-cut coverage assertion failed: unmapped={unmapped}, double_counted={sorted(double_counted)}")
        plan_h = hashlib.sha256("|".join(f"{s.stem_id}:{s.fingerprint_sha256}" for s in stems).encode("utf-8")).hexdigest()
        return FreezePlan(rpp_p, s0, s1, sr, sorted(audible), sorted(freeze_set), sorted(live_set), stems, dict(dirty), master_bad, unmapped, sorted(double_counted), plan_h, song_name)


def compute_min_cut_freeze_plan(
    rpp_path: str | Path, start_s: float | None = None, end_s: float | None = None, *,
    song_query: str | None = None, cache_dir: str | Path | None = None,
    plugins: PluginRegistry | None = None, jsfx_in_pins_fn: Callable[[str], int] | None = None,
) -> FreezePlan:
    """Compute a song-agnostic DAG min-cut freeze plan for any REAPER `.rpp` project."""
    return AutoDagPartitionStrategy(plugins=plugins, jsfx_in_pins_fn=jsfx_in_pins_fn).plan(
        rpp_path, start_s=start_s, end_s=end_s, song_query=song_query, cache_dir=cache_dir
    )
