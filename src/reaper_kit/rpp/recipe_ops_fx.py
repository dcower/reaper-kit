"""Pure-stdlib FX, envelope, and fade-gate operation handlers for patch recipes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import JsfxSearchPath, PluginRegistry
from .blocks import build_jsfx_block, build_parmenv_block, build_reaeq_block, build_volenv_block
from .indexer import RppIndex
from .patcher import RppPatcher
from .schema import FxDict, RecipeOpDict, RegionDict, TrackDict


def resolve_fx_on_track(idx: RppIndex, track_idx: int, fx_query: str | int, nth: int = 0) -> FxDict:
    """Resolve an FX slot on ``track_idx`` by 1-based slot number or substring match."""
    fxs = idx.get_fx(track_idx=track_idx)
    if nth < 0:
        raise ValueError(f"FX nth must be >= 0, got {nth}")
    if isinstance(fx_query, int) or (
        isinstance(fx_query, str) and fx_query.lstrip("#Ss").isdigit()
    ):
        if nth != 0:
            raise KeyError(
                f"Track #{track_idx} slot lookup {fx_query!r} does not support nth={nth}"
            )
        slot = int(str(fx_query).lstrip("#Ss"))
        hit = next((f for f in fxs if f["slot_idx"] + 1 == slot), None)
        if hit is not None:
            return hit
        raise KeyError(f"Track #{track_idx} has no FX at slot #{slot}")
    ql = str(fx_query).lower()
    active_m = [
        f
        for f in fxs
        if f["is_active"]
        and (
            ql in f["name"].lower()
            or ql in (f["custom_name"] or "").lower()
            or ql in (f["js_path"] or "").lower()
        )
    ]
    if nth < len(active_m):
        return active_m[nth]
    all_m = [
        f
        for f in fxs
        if ql in f["name"].lower()
        or ql in (f["custom_name"] or "").lower()
        or ql in (f["js_path"] or "").lower()
    ]
    if nth < len(all_m):
        return all_m[nth]
    raise KeyError(f"No FX matching {fx_query!r} (nth={nth}) found on track #{track_idx}")


@dataclass
class _OpContext:
    """Shared execution context passed to recipe operation handlers."""

    idx: RppIndex
    patcher: RppPatcher
    tmap: dict[int, TrackDict]
    all_tids: set[int]
    wet_range: tuple[float, float] | None
    default_song: RegionDict | None
    inserted_fxs: list[dict[str, Any]]
    applied_ops: list[dict[str, Any]]
    record_touch: Any
    plugins: PluginRegistry | None = None

    @property
    def search_path(self) -> JsfxSearchPath | None:
        return self.plugins.search_path if self.plugins is not None else None

    @staticmethod
    def fx_indent(tidx: int) -> str:
        return "    " if tidx == 0 else "      "


def _op_set_fx_bypass(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    try:
        fx = resolve_fx_on_track(ctx.idx, tidx, op["fx"])
    except (ValueError, KeyError):
        if op.get("optional"):
            ctx.applied_ops.append(
                {"op": kind, "track": tname, "fx": str(op["fx"]), "skipped": "not_present"}
            )
            return
        raise
    ctx.record_touch(tidx, tname, oi, kind, fx, op)
    bypassed = bool(op.get("bypassed", True))
    ctx.patcher.set_fx_bypass(
        fx["byte_start"], bypassed=bypassed, offline=bool(op.get("offline", False))
    )
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
            "bypassed": bypassed,
        }
    )


def _op_set_jsfx_slider(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    fx = resolve_fx_on_track(ctx.idx, tidx, op["fx"], nth=int(op.get("nth", 0) or 0))
    ctx.record_touch(tidx, tname, oi, kind, fx, op)
    slider_num = int(op["slider"])
    ctx.patcher.set_jsfx_slider(fx["byte_start"], fx["byte_end"], slider_num, op["value"])
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
            "slider": slider_num,
            "value": op["value"],
        }
    )


def _op_insert_fx(ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    fx_indent = ctx.fx_indent(tidx)
    cname = str(op.get("custom_name", "Alchemist EQ" if kind == "insert_reaeq" else ""))
    jp_str = "" if kind == "insert_reaeq" else str(op["js_path"])
    if kind == "insert_reaeq":
        block = build_reaeq_block(
            op["bands"],
            custom_name=cname,
            bypassed=bool(op.get("bypassed", False)),
            wet=float(op.get("wet", 1.0)),
            wet_range=ctx.wet_range,
            wet_ramp_s=float(op.get("wet_ramp_s", 0.05)),
            indent=fx_indent,
            eol=ctx.patcher.eol,
        )
        extra: dict[str, Any] = {"custom_name": cname, "bands": len(op["bands"])}
    else:
        block = build_jsfx_block(
            jp_str,
            list(op.get("sliders") or ()),
            custom_name=cname,
            bypassed=bool(op.get("bypassed", False)),
            wet=float(op.get("wet", 1.0)),
            wet_range=ctx.wet_range,
            wet_ramp_s=float(op.get("wet_ramp_s", 0.05)),
            num_sliders=op.get("num_sliders"),
            indent=fx_indent,
            eol=ctx.patcher.eol,
            search_path=ctx.search_path,
        )
        extra = {"js_path": jp_str}
    wrapped = tidx != 0 and not int(ctx.tmap[tidx].get("fxchain_byte_end") or 0)
    ctx.patcher.insert_fx_on_track(ctx.idx, tidx, block)
    ctx.inserted_fxs.append(
        {
            "track_idx": tidx,
            "edit_idx": len(ctx.patcher._edits) - 1,
            "name": cname or jp_str,
            "custom_name": cname,
            "js_path": jp_str,
            "wrapped_fxchain": wrapped,
        }
    )
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "wet_range": list(ctx.wet_range) if ctx.wet_range else None,
            **extra,
        }
    )


def _op_insert_parmenv(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    fx_q = op.get("fx_match") if op.get("fx_match") is not None else op.get("fx")
    raw_pidx, raw_pts = op.get("param_idx"), op.get("points") or []
    if (
        fx_q is None
        or not str(fx_q).strip()
        or raw_pidx is None
        or not str(raw_pidx).strip()
        or not raw_pts
    ):
        raise ValueError(
            f"Op #{oi} (insert_parmenv) requires 'fx_match', 'param_idx', and non-empty 'points'."
        )
    pidx_s, label = str(raw_pidx).strip(), str(op.get("label", ""))
    pts = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in raw_pts]
    min_v, max_v = float(op.get("min_v", 0.0)), float(op.get("max_v", 1.0))
    mid_v = float(op["mid_v"]) if op.get("mid_v") is not None else 0.5 * (min_v + max_v)
    nth = int(op.get("nth", 0) or 0)
    is_slot = isinstance(fx_q, int) or (isinstance(fx_q, str) and fx_q.lstrip("#Ss").isdigit())
    matches = (
        []
        if is_slot
        else [
            r
            for r in ctx.inserted_fxs
            if r["track_idx"] == tidx
            and str(fx_q).lower() in (r["custom_name"] + r["name"] + r["js_path"]).lower()
        ]
    )
    fx_indent = ctx.fx_indent(tidx)
    if nth < len(matches):
        tgt = matches[nth]
        ctx.patcher.append_parmenv_to_edit(
            tgt["edit_idx"],
            build_parmenv_block(
                pidx_s,
                pts,
                label=label,
                min_v=min_v,
                max_v=max_v,
                mid_v=mid_v,
                indent=fx_indent,
                eol=ctx.patcher.eol,
            ),
            inside_wrapped_fxchain=tgt["wrapped_fxchain"],
        )
        target_name, target_kind = tgt["name"], "inserted_fx"
    else:
        fx = resolve_fx_on_track(ctx.idx, tidx, fx_q, nth=nth)
        ctx.record_touch(tidx, tname, oi, kind, fx, op)
        ex_env = next(
            (
                e
                for e in ctx.idx.get_envelopes_for_tracks([tidx], active_only=False)
                if e.get("fx_id") == fx.get("id")
                and e.get("env_type") == "PARMENV"
                and str(e.get("param_idx", "")) == pidx_s
            ),
            None,
        )
        ctx.patcher.insert_parmenv(
            fx["byte_end"],
            pidx_s,
            pts,
            label=label,
            min_v=min_v,
            max_v=max_v,
            mid_v=mid_v,
            indent=fx_indent,
            existing_env=dict(ex_env) if ex_env is not None else None,
        )
        target_name, target_kind = f"#{fx['slot_idx'] + 1} {fx['name']}", "existing_fx"
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "fx": target_name,
            "param_idx": pidx_s,
            "label": label,
            "points": len(pts),
            "target": target_kind,
        }
    )


def _op_edit_reaeq_band(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    fx = resolve_fx_on_track(ctx.idx, tidx, op.get("fx", "ReaEQ"))
    ctx.record_touch(tidx, tname, oi, kind, fx, op)
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
            **ctx.patcher.edit_reaeq_band(
                fx["byte_start"],
                fx["byte_end"],
                band_num=int(op["band"]),
                freq_hz=op.get("freq_hz"),
                gain_db=op.get("gain_db"),
                bw_oct=op.get("bw_oct"),
                enabled=op.get("enabled"),
                band_type=op.get("type"),
            ),
        }
    )


def _op_edit_reacomp(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    fx = resolve_fx_on_track(ctx.idx, tidx, op.get("fx", "ReaComp"))
    ctx.record_touch(tidx, tname, oi, kind, fx, op)
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
            **ctx.patcher.edit_reacomp(
                fx["byte_start"],
                fx["byte_end"],
                thresh_db=op.get("thresh_db"),
                ratio=op.get("ratio"),
                attack_ms=op.get("attack_ms"),
                release_ms=op.get("release_ms"),
                wet_db=op.get("wet_db"),
                dry_db=op.get("dry_db"),
                detector_input=op.get("detector_input"),
            ),
        }
    )


def _op_insert_vol_automation(
    ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str
) -> None:
    if tidx == 0:
        raise ValueError("insert_vol_automation is for <TRACK>; use VOLENV2 on tracks.")
    pts = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in op["points"]]
    env_tag = str(op.get("env_tag", "VOLENV2"))
    ctx.patcher.insert_track_envelope(
        ctx.tmap[tidx]["byte_start"],
        ctx.tmap[tidx]["byte_end"],
        build_volenv_block(pts, env_tag=env_tag, indent="    ", eol=ctx.patcher.eol),
    )
    ctx.applied_ops.append({"op": op["op"], "track": tname, "env_tag": env_tag, "points": len(pts)})


def _op_edit_envelope_region(
    ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str
) -> None:
    kind = op["op"]
    wet_range = ctx.wet_range
    if wet_range is None:
        if ctx.default_song is None:
            raise ValueError(f"Op #{oi} (edit_envelope_region) requires song or wet_range.")
        wet_range = (float(ctx.default_song["start_s"]), float(ctx.default_song["end_s"]))
    env_type = str(op.get("env_type", "MASTERVOLENV2" if tidx == 0 else "VOLENV2"))
    mode, val, ramp_s = (
        str(op.get("mode", "scale_db")),
        float(op.get("value", 0.0)),
        float(op.get("ramp_s", 0.05)),
    )
    param_q = str(op["param_name"]).lower() if op.get("param_name") else ""
    cands = [
        e
        for e in ctx.idx.get_envelopes_for_tracks([tidx], active_only=False)
        if e["env_type"] == env_type and (not param_q or param_q in (e["param_name"] or "").lower())
    ]
    if cands:
        tgt = next((e for e in cands if e["active"]), cands[0])
        ctx.applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "env_type": env_type,
                **ctx.patcher.edit_envelope_region(
                    tgt["byte_start"],
                    tgt["byte_end"],
                    wet_range[0],
                    wet_range[1],
                    mode=mode,
                    value=val,
                    ramp_s=ramp_s,
                    preserve_silence=op.get("preserve_silence"),
                ),
            }
        )
        return
    if tidx == 0:
        raise ValueError(f"No existing {env_type} found on MASTER.")
    lin = (10.0 ** (val / 20.0)) if mode in ("scale_db", "set_db") else val
    st_r, en_r = wet_range
    pts = (
        [(0.0, 1.0, 0), *([(st_r - ramp_s, 1.0, 0)] if st_r - ramp_s > 1e-4 else [])]
        if st_r > 0
        else []
    )
    pts.extend([(st_r, lin, 0), (en_r, lin, 0), (en_r + ramp_s, 1.0, 0)])
    ctx.patcher.insert_track_envelope(
        ctx.tmap[tidx]["byte_start"],
        ctx.tmap[tidx]["byte_end"],
        build_volenv_block(pts, env_tag=env_type, indent="    ", eol=ctx.patcher.eol),
    )
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            "env_type": env_type,
            "created_new": True,
            "range": list(wet_range),
            "value": val,
        }
    )


__all__ = [
    "_OpContext",
    "_op_edit_envelope_region",
    "_op_edit_reacomp",
    "_op_edit_reaeq_band",
    "_op_insert_fx",
    "_op_insert_parmenv",
    "_op_insert_vol_automation",
    "_op_set_fx_bypass",
    "_op_set_jsfx_slider",
    "resolve_fx_on_track",
]
