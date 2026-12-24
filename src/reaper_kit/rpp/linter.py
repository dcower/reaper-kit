"""Policy- and registry-driven hard safety linter for declarative mix/master recipes (pure stdlib)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import PluginRegistry, ProtectionPolicy
from .indexer import RppIndex
from .routing import resolve_track
from .recipe import apply_patch_recipe, expand_recipe_ops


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


def lint_recipe(
    recipe: Mapping[str, Any],
    src_rpp: str | Path | None = None,
    musical_boundaries_rpp_s: Sequence[float] | None = None,
    *,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
    max_master_fx: int = 10,
    max_wet_ranges: int = 15,
    max_ops: int = 90,
    min_volume_ramp_s: float = 6.0,
    boundary_tolerance_s: float = 1.5,
    strict_budget: bool = True,
    core_bus_tracks: set[int] | frozenset[int] | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Static + RPP-aware hard safety linter driven by ``ProtectionPolicy`` and ``PluginRegistry``.

    Enforces:
      1. ``WET_RANGE_ON_PHASE_OR_IIR_FX``: blocks ``wet_range`` on phase-rotating/IIR plugins.
      2. ``STACKED_NONLINEAR_ON_BUS`` / ``STACKED_NONLINEAR_ON_MASTER``: caps nonlinear stages.
      3. ``LOW_CEILING_WITH_POSITIVE_BOOST``: flags ceilings ``< -0.5 dBFS`` paired with ``> +1.5 dB`` boost.
      4. ``STACKED_PHASE_GUARD`` / ``EXCESSIVE_PHASE_GUARD_CORR``: via ``PluginRegistry``.
      5. Complexity budgets (``max_master_fx``, ``max_wet_ranges``, ``max_ops``).
      6. ``RAPID_WET_VOLUME_RAMP``: volume ramps shorter than ``min_volume_ramp_s`` off boundaries.
      7. ``ARTIST_CREATIVE_FX_TOUCH``: policy-protected / automated / non-utility pre-existing FX edits.
    """
    eff_policy = policy if policy is not None else ProtectionPolicy()
    eff_plugins = plugins if plugins is not None else PluginRegistry.default()
    ops = expand_recipe_ops(recipe.get("ops") or [])
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def _add(level: str, code: str, message: str, **extra: Any) -> None:
        item = {"severity": level, "code": code, "message": message, **extra}
        (errors if level == "ERROR" else warnings).append(item)

    song_start_s: float | None = None
    song_end_s: float | None = None
    tmap: dict[int, dict[str, Any]] = {}
    all_tids: set[int] = set()
    artist_fx_touches: list[dict[str, Any]] = []

    src_path = Path(src_rpp).expanduser().resolve() if src_rpp else None
    if core_bus_tracks is not None:
        effective_core_bus_tracks = frozenset(int(x) for x in core_bus_tracks)
    elif eff_policy.core_bus_tracks is not None:
        effective_core_bus_tracks = eff_policy.core_bus_tracks
    else:
        effective_core_bus_tracks = frozenset({0})

    if src_path is not None and src_path.exists():
        with RppIndex(src_path) as idx:
            tmap = idx.get_track_map()
            all_tids = set(tmap.keys())
            if core_bus_tracks is None:
                effective_core_bus_tracks = infer_core_bus_tracks(idx, tmap, policy=eff_policy)
            song_q = recipe.get("song") or (recipe.get("render") or {}).get("song")
            if song_q:
                try:
                    s_obj = idx.find_song(str(song_q))
                    song_start_s = float(s_obj["start_s"])
                    song_end_s = float(s_obj["end_s"])
                except (KeyError, ValueError) as exc:
                    _add("WARNING", "SONG_RANGE_UNRESOLVED", f"Could not resolve song {song_q!r}: {exc}")
        try:
            dry = apply_patch_recipe(
                rpp_path=src_path,
                out_path=src_path.with_name(src_path.stem + ".lint_dryrun.rpp"),
                recipe=recipe,
                allow_shared=True,
                dry_run=True,
                quiet=True,
                policy=eff_policy,
                plugins=eff_plugins,
            )
            artist_fx_touches = list(dry.get("artist_fx_touches") or [])
        except Exception as exc:
            _add("WARNING", "DRY_RUN_AUDIT_SKIPPED", f"Could not run src_rpp artist_fx_touches dry-run: {exc}")

    def _resolve_tkey(raw_t: Any) -> tuple[int | str, str]:
        s = str(raw_t if raw_t is not None else 0).strip()
        if s.upper() in ("MASTER", "0", "#0"):
            return 0, "T0 (MASTER)"
        if s.startswith("#") and s[1:].isdigit():
            ti = int(s[1:])
            return ti, f"T{ti} ({tmap[ti]['name']})" if ti in tmap else f"T{ti}"
        if s.isdigit():
            ti = int(s)
            return ti, f"T{ti} ({tmap[ti]['name']})" if ti in tmap else f"T{ti}"
        if tmap:
            try:
                ti = resolve_track(tmap, all_tids, s)
                return ti, f"T{ti} ({tmap[ti]['name']})"
            except (KeyError, ValueError):
                return s, s
        return s, s

    boundaries = [float(b) for b in (musical_boundaries_rpp_s or [])]
    master_fx_count = 0
    wet_range_count = 0
    nonlinear_by_track: dict[int | str, list[dict[str, Any]]] = {}
    ceilings_by_track: dict[int | str, list[dict[str, Any]]] = {}
    boosts_by_track: dict[int | str, list[dict[str, Any]]] = {}
    phase_guards_by_track: dict[int | str, list[dict[str, Any]]] = {}
    track_labels: dict[int | str, str] = {}

    for oi, op in enumerate(ops):
        kind = str(op.get("op", ""))
        bypassed = bool(op.get("bypassed", False))
        tkey, tlabel = _resolve_tkey(op.get("track", 0))
        track_labels[tkey] = tlabel
        jp = _norm_js_path(op.get("js_path"))
        sl = list(op.get("sliders") or [])
        wr = op.get("wet_range")

        if tkey == 0 and kind in ("insert_jsfx", "insert_reaeq") and not bypassed:
            master_fx_count += 1

        if wr is not None:
            wet_range_count += 1
            is_pi, pi_label = eff_plugins.classify_phase_or_iir(op)
            if is_pi and not bypassed:
                _add(
                    "ERROR",
                    "WET_RANGE_ON_PHASE_OR_IIR_FX",
                    f"Op #{oi} on {tlabel}: `wet_range` on phase-rotating/all-pass/IIR plugin `{pi_label}` causes comb-filtering/phaser artifacts during dry/wet crossfades.",
                    op_index=oi,
                    track=tlabel,
                    plugin=pi_label,
                    wet_range=list(wr),
                    wet_ramp_s=float(op.get("wet_ramp_s", 0.05)),
                )

            is_vol_op = (
                (kind == "insert_jsfx" and jp in ("utility/volume", "utility/volume_pan", "utility/volume_pan_sample_accurate_auto"))
                or (kind == "edit_envelope_region" and str(op.get("mode", "scale_db")) in ("scale_db", "set_db"))
            )
            if is_vol_op and not bypassed and len(wr) >= 2:
                ramp_s = float(op.get("wet_ramp_s", op.get("ramp_s", 0.05)))
                gain_db = float(_slider_float(sl, 0, 0.0) or 0.0) if kind == "insert_jsfx" else float(op.get("value", 0.0))
                if ramp_s < min_volume_ramp_s:
                    unaligned: list[float] = []
                    for edge in (float(wr[0]), float(wr[1])):
                        if (song_start_s is not None and edge <= song_start_s + 1.0) or (song_end_s is not None and edge >= song_end_s - 1.0):
                            continue
                        if edge <= 1.0 or edge >= 3000.0:
                            continue
                        if boundaries and min(abs(edge - b) for b in boundaries) <= boundary_tolerance_s:
                            continue
                        unaligned.append(round(edge, 2))
                    if unaligned:
                        sev = "ERROR" if abs(gain_db) >= 1.5 else "WARNING"
                        _add(
                            sev,
                            "RAPID_WET_VOLUME_RAMP",
                            f"Op #{oi} on {tlabel}: `wet_range` volume ramp ({gain_db:+.2f} dB, ramp={ramp_s:.2f}s < {min_volume_ramp_s:.1f}s) has unaligned internal edge(s) {unaligned}.",
                            op_index=oi,
                            track=tlabel,
                            gain_db=round(gain_db, 2),
                            wet_ramp_s=ramp_s,
                            unaligned_edges_rpp_s=unaligned,
                            custom_name=str(op.get("custom_name", "")),
                        )

        is_nl, nl_desc = eff_plugins.classify_nonlinear(op)
        if is_nl:
            nonlinear_by_track.setdefault(tkey, []).append({"op_index": oi, "plugin": nl_desc, "custom_name": str(op.get("custom_name", ""))})

        ceil_db, ceil_desc = eff_plugins.extract_ceiling_db(op)
        if ceil_db is not None:
            ceilings_by_track.setdefault(tkey, []).append({"op_index": oi, "ceiling_dbfs": round(ceil_db, 2), "plugin": ceil_desc})

        pos_boost = _estimate_op_positive_boost_db(op, eff_plugins)
        if pos_boost > 0.0:
            boosts_by_track.setdefault(tkey, []).append(
                {"op_index": oi, "boost_db": round(pos_boost, 2), "op": kind, "plugin": op.get("js_path") or kind, "custom_name": str(op.get("custom_name", ""))}
            )

        if kind == "insert_jsfx" and not bypassed:
            meta = eff_plugins.get(op.get("js_path"))
            if meta is not None and meta.phase_guard_slider_idx is not None:
                pg_corr = _slider_float(sl, meta.phase_guard_slider_idx)
                if pg_corr is not None and pg_corr > 0.005:
                    phase_guards_by_track.setdefault(tkey, []).append(
                        {"op_index": oi, "plugin": op.get("js_path"), "min_corr": round(pg_corr, 3), "max_corr": meta.phase_guard_max_corr, "custom_name": str(op.get("custom_name", ""))}
                    )
            guard_msg = eff_plugins.check_phase_guard(op)
            if guard_msg is not None:
                _add("ERROR", "EXCESSIVE_PHASE_GUARD_CORR", f"Op #{oi} on {tlabel}: {guard_msg}", op_index=oi, track=tlabel, plugin=op.get("js_path"))

    for tkey, stages in nonlinear_by_track.items():
        tlabel = track_labels.get(tkey, str(tkey))
        limit, code = (2, "STACKED_NONLINEAR_ON_MASTER") if tkey == 0 else (1, "STACKED_NONLINEAR_ON_BUS")
        if len(stages) > limit:
            _add("ERROR", code, f"{tlabel} stacks {len(stages)} nonlinear saturators/clippers/limiters (max {limit}): " + ", ".join(s["plugin"] for s in stages), track=tlabel, count=len(stages), stages=stages)

    for tkey, clist in ceilings_by_track.items():
        if tkey == 0:
            continue
        tlabel = track_labels.get(tkey, str(tkey))
        low_ceils = [c for c in clist if c["ceiling_dbfs"] < -0.5]
        if not low_ceils:
            continue
        min_c = min(low_ceils, key=lambda c: c["ceiling_dbfs"])
        blist = boosts_by_track.get(tkey, [])
        total_boost = round(sum(b["boost_db"] for b in blist), 2)
        if total_boost > 1.5:
            _add("ERROR", "LOW_CEILING_WITH_POSITIVE_BOOST", f"{tlabel} has hard bus ceiling {min_c['ceiling_dbfs']:+.2f} dBFS (< -0.5 via {min_c['plugin']}) with +{total_boost:.2f} dB positive boost.", track=tlabel, min_ceiling_dbfs=min_c["ceiling_dbfs"], ceilings=low_ceils, total_positive_boost_db=total_boost, boosts=blist)
        else:
            _add("WARNING", "LOW_BUS_CLIPPER_CEILING", f"{tlabel} has hard bus ceiling {min_c['ceiling_dbfs']:+.2f} dBFS (< -0.5 via {min_c['plugin']}); verify headroom.", track=tlabel, min_ceiling_dbfs=min_c["ceiling_dbfs"], ceilings=low_ceils, total_positive_boost_db=total_boost)

    for tkey, pglist in phase_guards_by_track.items():
        if len(pglist) > 1:
            tlabel = track_labels.get(tkey, str(tkey))
            _add("ERROR", "STACKED_PHASE_GUARD", f"{tlabel} stacks {len(pglist)} Adaptive Phase-Correlation Guards: " + ", ".join(f"{p['plugin']}(min_corr={p['min_corr']})" for p in pglist), track=tlabel, count=len(pglist), guards=pglist)

    b_sev = "ERROR" if strict_budget else "WARNING"
    for count, limit, code, label in (
        (master_fx_count, max_master_fx, "MASTER_FX_BUDGET_EXCEEDED", "Track 0 (Master) inserts FX plugins"),
        (wet_range_count, max_wet_ranges, "WET_RANGE_BUDGET_EXCEEDED", "Recipe uses `wet_range` FX ops"),
        (len(ops), max_ops, "TOTAL_OPS_BUDGET_EXCEEDED", "Recipe total ops"),
    ):
        if count > limit:
            _add(b_sev, code, f"{label}: {count} (budget max {limit}).", count=count, limit=limit)

    creative_touches: list[dict[str, Any]] = []
    for t_item in artist_fx_touches:
        fx_name = str(t_item.get("fx_name", ""))
        t_idx = int(t_item.get("track_idx", -1))
        slot_idx = int(t_item.get("fx_slot", 0))
        has_parmenv = bool(t_item.get("has_parmenv"))
        is_util = eff_policy.is_utility_fx(fx_name)
        is_vol_clip_lift = "utility/volume" in fx_name.lower() and t_item.get("op") == "set_jsfx_slider"
        explicit_prot = eff_policy.is_fx_protected(t_idx, slot_idx, has_parmenv=has_parmenv)
        is_violation = (
            explicit_prot
            or (t_item.get("op") == "insert_parmenv")
            or (not is_util)
            or (t_idx not in effective_core_bus_tracks and not is_vol_clip_lift)
        )
        if is_violation:
            creative_touches.append(t_item)
            _add(
                "ERROR",
                "ARTIST_CREATIVE_FX_TOUCH",
                f"Op #{t_item['op_index']} modifies pre-existing FX T{t_idx}#{slot_idx}:{fx_name} ({t_item['op']})"
                + (" [HAS PARMENV!]" if has_parmenv else ""),
                touch=t_item,
            )
        elif eff_policy.warn_on_programenv and t_item.get("has_programenv"):
            _add(
                "WARNING",
                "PREEXISTING_BUS_FX_PROGRAMENV_TOUCH",
                f"Op #{t_item['op_index']} modifies pre-existing bus FX T{t_idx}#{slot_idx}:{fx_name} [PROGRAMENV] ({t_item['op']}).",
                touch=t_item,
            )

    errors_by_code: dict[str, int] = {}
    for e in errors:
        errors_by_code[e["code"]] = errors_by_code.get(e["code"], 0) + 1
    warnings_by_code: dict[str, int] = {}
    for w in warnings:
        warnings_by_code[w["code"]] = warnings_by_code.get(w["code"], 0) + 1

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors_by_code": errors_by_code,
        "warnings_by_code": warnings_by_code,
        "stats": {
            "total_ops": len(ops),
            "master_fx_count": master_fx_count,
            "wet_range_count": wet_range_count,
            "bus_tracks_with_nonlinear": {track_labels.get(k, str(k)): len(v) for k, v in nonlinear_by_track.items()},
            "artist_fx_touches_total": len(artist_fx_touches),
            "artist_creative_fx_violations": len(creative_touches),
            "core_bus_tracks": sorted(effective_core_bus_tracks),
            "limits": {"max_master_fx": max_master_fx, "max_wet_ranges": max_wet_ranges, "max_ops": max_ops, "min_volume_ramp_s": min_volume_ramp_s},
        },
        "errors": errors,
        "warnings": warnings,
        "artist_fx_touches": artist_fx_touches,
    }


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
        summary_items.append(f"T{t_item['track_idx']}#{t_item['fx_slot']}:{t_item['fx_name']}({t_item['op']}){env_tag}")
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


def lint_recipe_file(
    recipe_path: str | Path,
    src_rpp: str | Path | None = None,
    boundaries_json: str | Path | None = None,
    strict_budget: bool = True,
    *,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Run ``lint_recipe`` on a JSON recipe file and return the structured report."""
    rpath = Path(recipe_path).expanduser().resolve()
    recipe = json.loads(rpath.read_text(encoding="utf-8"))
    boundaries = load_boundaries_rpp_s(boundaries_json)
    src_eff: Path | None = None
    if src_rpp:
        cand = Path(src_rpp).expanduser().resolve()
        if cand.exists():
            src_eff = cand
    report = lint_recipe(
        recipe=recipe,
        src_rpp=src_eff,
        musical_boundaries_rpp_s=boundaries,
        policy=policy,
        plugins=plugins,
        strict_budget=strict_budget,
    )
    report["recipe_path"] = str(rpath)
    report["src_rpp"] = str(src_eff) if src_eff else None
    return report


_load_boundaries_rpp_s = load_boundaries_rpp_s

__all__ = [
    "infer_core_bus_tracks",
    "lint_recipe",
    "audit_recipe_artist_fx_touches",
    "load_boundaries_rpp_s",
    "lint_recipe_file",
]
