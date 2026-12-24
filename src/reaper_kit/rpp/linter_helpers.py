"""Helper utilities, bus-topology inference, boundary loading, and dry-run audit for linter."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import PluginRegistry, ProtectionPolicy
from .indexer import RppIndex
from .recipe import apply_patch_recipe


def _slider_float(sliders: Sequence[Any], idx0: int, default: float | None = None) -> float | None:
    if idx0 < 0 or idx0 >= len(sliders) or sliders[idx0] in (None, "-"):
        return default
    try:
        return float(sliders[idx0])
    except (TypeError, ValueError):
        return default


def _norm_js_path(js_path: str | None) -> str:
    return (js_path or "").strip().replace("\\", "/").lower()


def infer_core_bus_tracks(
    idx: RppIndex,
    tmap: Mapping[int, Mapping[str, Any]],
    policy: ProtectionPolicy | None = None,
) -> frozenset[int]:
    """Infer core mix-bus tracks from policy override or project folder/send topology.

    Returns ``policy.core_bus_tracks`` when explicitly provided; otherwise infers Master (0),
    folder parent tracks (``isbus_type == 1`` or referenced by ``parent_idx``), and active
    audio send-return buses (``dst_idx`` of unmuted sends).
    """
    if policy is not None and policy.core_bus_tracks is not None:
        return frozenset(int(x) for x in policy.core_bus_tracks)

    buses: set[int] = {0}
    for tid, tr in tmap.items():
        if int(tr.get("isbus_type") or 0) == 1:
            buses.add(int(tid))
        parent = int(tr.get("parent_idx") or 0)
        if parent > 0 and parent in tmap:
            buses.add(parent)
    for s in idx.get_sends():
        if not s.get("muted"):
            dst = int(s.get("dst_idx") or 0)
            if dst > 0 and dst in tmap:
                buses.add(dst)
    return frozenset(buses)


def _estimate_op_positive_boost_db(op: Mapping[str, Any], plugins: PluginRegistry) -> float:
    if bool(op.get("bypassed", False)):
        return 0.0
    kind = str(op.get("op", ""))
    if kind == "set_track_vol":
        v = op.get("vol_db")
        return max(0.0, float(v)) if v is not None else 0.0
    if kind == "insert_reaeq":
        best = 0.0
        for b in op.get("bands") or []:
            if b.get("enabled", True):
                best = max(best, float(b.get("gain_db", 0.0)))
        return max(0.0, best)
    return float(plugins.estimate_boost_db(op))


def audit_recipe_artist_fx_touches(
    src_rpp: str | Path,
    recipe_path: str | Path,
    *,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Dry-run a patch recipe and report any pre-existing artist FX modified."""
    src = Path(src_rpp).expanduser().resolve()
    rpath = Path(recipe_path).expanduser().resolve()
    recipe = json.loads(rpath.read_text(encoding="utf-8"))
    report = apply_patch_recipe(
        rpp_path=src,
        out_path=rpath.with_suffix(".dryrun.rpp"),
        recipe=recipe,
        allow_shared=True,
        dry_run=True,
        quiet=True,
        policy=policy,
        plugins=plugins,
    )
    touches = report.get("artist_fx_touches", [])
    summary_items = []
    for t_item in touches:
        env_tag = ""
        if t_item.get("has_parmenv"):
            pts = sum(int(p.get("points", 0)) for p in t_item.get("parmenvs", []))
            env_tag = f"[PARMENV:{pts}pts]"
        elif t_item.get("has_programenv"):
            env_tag = "[PROGRAMENV]"
        summary_items.append(
            f"T{t_item['track_idx']}#{t_item['fx_slot']}:{t_item['fx_name']}({t_item['op']}){env_tag}"
        )
    line = (
        f"[artist_fx_touches] {len(touches)} pre-existing FX modified: " + ", ".join(summary_items)
        if touches
        else "[artist_fx_touches] 0 pre-existing artist FX modified."
    )
    return {"summary_line": line, "count": len(touches), "artist_fx_touches": touches}


def load_boundaries_rpp_s(boundaries_json: str | Path | None) -> list[float] | None:
    """Load verified hard musical boundaries (RPP seconds) from a JSON list or map file."""
    if not boundaries_json:
        return None
    data = json.loads(Path(boundaries_json).expanduser().resolve().read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [float(x) for x in data]
    if isinstance(data, dict):
        for key in ("hard_boundaries_rpp_s", "boundaries_rpp_s", "boundaries"):
            vals = data.get(key)
            if isinstance(vals, list) and vals:
                if isinstance(vals[0], (int, float)):
                    return [float(x) for x in vals]
                out = []
                for it in vals:
                    if isinstance(it, dict):
                        if "is_hard_boundary" in it and not it["is_hard_boundary"]:
                            continue
                        for tk in ("rpp_s", "time_rpp_s", "start_rpp_s"):
                            if tk in it:
                                out.append(float(it[tk]))
                                break
                if out:
                    return out
        out = []
        for key in ("movements", "sections"):
            for it in data.get(key) or []:
                if isinstance(it, dict):
                    for tk in ("start_rpp_s", "end_rpp_s"):
                        if tk in it and it[tk] is not None:
                            out.append(float(it[tk]))
        return sorted(set(out)) if out else None
    return None


__all__ = [
    "_estimate_op_positive_boost_db",
    "_norm_js_path",
    "_slider_float",
    "audit_recipe_artist_fx_touches",
    "infer_core_bus_tracks",
    "load_boundaries_rpp_s",
]
