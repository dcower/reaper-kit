"""Data models, JSFX pin inspection, and graph/hash helpers for stem freeze planning."""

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
from ..rpp import RppIndex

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
            int(s["src_idx"])
            for s in sends_by_dst.get(ti, ())
            if not s.get("muted") and int(s["src_idx"]) != 0 and int(s["src_idx"]) not in seen
        )
    return sorted(seen)


def parse_jsfx_in_pins(jsfx_file: str | Path) -> int:
    """Count audio input pins declared in a JSFX header (`in_pin:none` => 0, omitted => 2)."""
    saw_decl, count = False, 0
    with open(jsfx_file, encoding="utf-8", errors="replace") as f:
        for line in f:
            if _SECTION_RE.match(line):
                break
            if m := _IN_PIN_RE.match(line):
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
        return {
            "src_track": self.src_track,
            "mode": self.mode,
            "src_chan": self.src_chan,
            "vol_db": round(self.vol_db, 4),
        }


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
            "stem_id": self.stem_id,
            "category": self.category,
            "target_bus": self.target_bus,
            "dst_chan": self.dst_chan,
            "mount_mode": self.mount_mode,
            "taps": [t.to_dict() for t in self.taps],
            "direct_tracks": list(self.direct_tracks),
            "dep_tracks": list(self.dep_tracks),
            "include_tap_track_post_fx": self.include_tap_track_post_fx,
            "is_active_in_song": self.is_active_in_song,
            "fingerprint_sha256": self.fingerprint_sha256,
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
            "rpp_path": str(self.rpp_path),
            "song_name": self.song_name,
            "start_s": round(self.start_s, 6),
            "end_s": round(self.end_s, 6),
            "duration_s": round(self.duration_s, 6),
            "sr": self.sr,
            "audible_count": len(self.audible_tracks),
            "freeze_upstream_count": len(self.freeze_upstream),
            "live_bus_count": len(self.live_buses),
            "stem_count": len(self.stems),
            "live_buses": list(self.live_buses),
            "freeze_upstream": list(self.freeze_upstream),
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
    pidxs = [
        str(e.get("param_idx") or "").split(":", 1)[0]
        for e in fx_envs
        if not str(e.get("param_idx") or "").endswith((":wet", ":bypass"))
    ]
    if ptype == "JS":
        jp = str(fx.get("js_path") or "").strip()
        if jp.lower() == "utility/volume":
            return True, "utility_volume"
        reg = plugins if plugins is not None else PluginRegistry.default()
        try:
            resolved = reg.resolve_jsfx(jp)
            pins = (
                int(jsfx_in_pins_fn(jp))
                if jsfx_in_pins_fn is not None
                else parse_jsfx_in_pins(resolved)
            )
        except (FileNotFoundError, OSError, ValueError) as exc:
            _LOG.debug("Unresolved JSFX %s during freeze planning: %s", jp, exc)
            return False, f"unresolved_jsfx:{jp}"
        return (True, "jsfx") if pins > 0 else (False, f"generator_jsfx:{jp}")
    if ptype == "VST" and "reaeq" in name_lo and "reaxcomp" not in name_lo:
        return (
            (False, "reaeq_gain_env")
            if any(p.isdigit() and (int(p) % 3) == 1 for p in pidxs)
            else (True, "reaeq")
        )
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
    aud = [
        it
        for it in idx.get_items_in_range(0.0, 1e12, unmuted_only=True)
        if (t := tmap.get(it["track_idx"])) and not t["effective_muted"]
    ]
    if aud and (s1 := max(float(it["end_s"]) for it in aud)) > (
        s0 := min(float(it["pos_s"]) for it in aud)
    ):
        return s0, s1
    rr = str(idx.get_meta().get("render_range", "")).split()
    if len(rr) >= 3 and float(rr[2]) > float(rr[1]):
        return float(rr[1]), float(rr[2])
    regs = [r for r in idx.get_regions() if float(r["end_s"]) > float(r["start_s"])]
    if regs:
        return min(float(r["start_s"]) for r in regs), max(float(r["end_s"]) for r in regs)
    raise ValueError(
        "Cannot auto-detect song bounds: no audible items, render range, or regions found."
    )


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
    if (
        abs(float(it.get("playrate") or 1.0) - 1.0) > 1e-4
        or abs(float(it.get("pitch_st") or 0.0)) > 1e-4
    ):
        return "rate_or_pitch"
    if float(it.get("fadein_s") or 0.0) > 1e-5 or float(it.get("fadeout_s") or 0.0) > 1e-5:
        return "item_fades"
    if (
        abs(float(it.get("vol_db") or 0.0)) > 1e-3
        or abs(float(it.get("take_vol_db") or 0.0)) > 1e-3
    ):
        return "item_gain"
    return None


def _quick_stem_sha256(
    rpp_path: Path,
    stem_id: str,
    taps: Sequence[TapEdge],
    dep_tracks: Sequence[int],
    tmap: Mapping[int, Mapping[str, Any]],
    items_by_track: Mapping[int, Sequence[Mapping[str, Any]]],
    start_s: float,
    end_s: float,
) -> str:
    h = hashlib.sha256(f"{stem_id}|{start_s:.6f}|{end_s:.6f}|".encode())
    for tp in taps:
        h.update(f"tap:{tp.src_track}:{tp.mode}:{tp.src_chan}:{tp.vol_db:.4f}|".encode())
    media: set[str] = set()
    with open(rpp_path, "rb") as f:
        for ti in sorted(dep_tracks):
            if (tr := tmap.get(ti)) is None:
                continue
            h.update(f"T{ti}:".encode("ascii"))
            f.seek(int(tr["byte_start"]))
            h.update(f.read(max(0, int(tr["byte_end"]) - int(tr["byte_start"]))))
            media.update(
                str(it["active_file"]) for it in items_by_track.get(ti, ()) if it.get("active_file")
            )
    for mf in sorted(media):
        mp = Path(mf) if Path(mf).is_absolute() else (rpp_path.parent / mf)
        try:
            st = os.stat(mp)
            h.update(f"M:{mf}:{st.st_size}:{st.st_mtime_ns}|".encode())
        except OSError:
            h.update(f"M:{mf}:missing|".encode())
    return h.hexdigest()


@runtime_checkable
class PartitionStrategy(Protocol):
    """Protocol for pluggable pre-bus stem freeze partition strategies."""

    def plan(
        self,
        rpp_path: str | Path,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        song_query: str | None = None,
        cache_dir: str | Path | None = None,
        plugins: PluginRegistry | None = None,
    ) -> FreezePlan: ...


__all__ = [
    "FreezePlan",
    "FreezeStemTap",
    "PartitionStrategy",
    "TapEdge",
    "_group_fx_envs",
    "_quick_stem_sha256",
    "build_children_map",
    "detect_song_bounds",
    "is_fx_emulatable",
    "items_require_freeze",
    "new_guid",
    "parse_jsfx_in_pins",
    "slugify",
    "subtree",
    "transitive_deps",
]
