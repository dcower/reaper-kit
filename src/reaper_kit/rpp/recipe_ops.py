"""Pure-stdlib patch-recipe operation dispatch table and track/send/item handlers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..config import PluginRegistry
from .indexer import RppIndex
from .patcher import RppPatcher
from .recipe_ops_fx import (
    _op_edit_envelope_region,
    _op_edit_reacomp,
    _op_edit_reaeq_band,
    _op_insert_fx,
    _op_insert_parmenv,
    _op_insert_vol_automation,
    _op_set_fx_bypass,
    _op_set_jsfx_slider,
    _OpContext,
    resolve_fx_on_track,
)
from .routing import resolve_track
from .schema import RecipeOpDict, RegionDict, TrackDict


def _op_set_track_vol(ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    vdb = float(op["vol_db"]) if "vol_db" in op else None
    pan = float(op["pan"]) if "pan" in op else None
    if tidx == 0:
        if vdb is None:
            raise ValueError("set_track_vol on MASTER requires vol_db")
        ctx.patcher.set_master_vol(vdb)
    else:
        ctx.patcher.set_track_vol(
            ctx.tmap[tidx]["byte_start"], ctx.tmap[tidx]["byte_end"], vol_db=vdb, pan=pan
        )
    ctx.applied_ops.append({"op": op["op"], "track": tname, "vol_db": vdb, "pan": pan})


def _op_set_track_phase(ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    if tidx == 0:
        raise ValueError("set_track_phase applies to non-Master tracks (track_idx > 0).")
    inverted = bool(op.get("inverted", True))
    ctx.patcher.set_track_phase(
        ctx.tmap[tidx]["byte_start"], ctx.tmap[tidx]["byte_end"], inverted=inverted
    )
    ctx.applied_ops.append({"op": op["op"], "track": tname, "inverted": inverted})


def _op_edit_send(ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    if kind == "add_send" and tidx == 0:
        raise ValueError("add_send applies to non-Master destination tracks (track_idx > 0).")
    src_tidx = resolve_track(ctx.tmap, ctx.all_tids, str(op["src_track"]))
    res = (
        ctx.patcher.edit_send(
            ctx.tmap[tidx]["byte_start"],
            ctx.tmap[tidx]["byte_end"],
            src_idx=src_tidx,
            vol_db=op.get("vol_db"),
            muted=op.get("muted"),
            mode=int(op["mode"]) if op.get("mode") is not None else None,
        )
        if kind == "edit_send"
        else ctx.patcher.add_send(
            tidx,
            ctx.tmap[tidx]["byte_start"],
            ctx.tmap[tidx]["byte_end"],
            src_idx=src_tidx,
            vol_db=float(op.get("vol_db", 0.0)),
            mode=int(op.get("mode", 0)),
            src_chan=int(op.get("src_chan", 0)),
            dst_chan=int(op.get("dst_chan", 0)),
            muted=bool(op.get("muted", False)),
        )
    )
    ctx.applied_ops.append({"op": kind, "dst_track": tname, **res})


def _op_set_zero_fades(ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, _tname: str) -> None:
    s_obj = ctx.idx.find_song(op["song"]) if op.get("song") else ctx.default_song
    st_f, en_f = (float(s_obj["start_s"]), float(s_obj["end_s"])) if s_obj else (0.0, 1e9)
    fade_s = float(op.get("fade_ms", 5.0)) / 1000.0
    filter_t = tidx if op.get("track") not in (None, 0, "0", "ALL") else None
    patched = 0
    for it in ctx.idx.get_items_in_range(st_f, en_f, unmuted_only=True):
        if it["active_type"] == "MIDI" or (filter_t is not None and it["track_idx"] != filter_t):
            continue
        fi = fade_s if (it.get("fadein_s") or 0.0) <= 1e-6 else None
        fo = fade_s if (it.get("fadeout_s") or 0.0) <= 1e-6 else None
        if fi is not None or fo is not None:
            ctx.patcher.set_item_fades(it["byte_start"], it["byte_end"], fadein_s=fi, fadeout_s=fo)
            patched += 1
    ctx.applied_ops.append(
        {
            "op": op["op"],
            "scope": s_obj["name"] if s_obj else "ALL",
            "fade_ms": round(fade_s * 1000.0, 2),
            "items_patched": patched,
        }
    )


def _op_set_item_take_vol(
    ctx: _OpContext, _oi: int, op: RecipeOpDict, tidx: int, tname: str
) -> None:
    s_obj = ctx.idx.find_song(op["song"]) if op.get("song") else ctx.default_song
    st_f = float(op.get("start_s", s_obj["start_s"] if s_obj else 0.0))
    en_f = float(op.get("end_s", s_obj["end_s"] if s_obj else 1e9))
    items_in = [
        it
        for it in ctx.idx.get_items_in_range(st_f, en_f, unmuted_only=True)
        if it["track_idx"] == tidx
    ]
    for it in items_in:
        ctx.patcher.set_item_take_vol(
            it["byte_start"],
            it["byte_end"],
            take_vol_db=op.get("take_vol_db"),
            take_pan=op.get("take_pan"),
        )
    ctx.applied_ops.append(
        {
            "op": op["op"],
            "track": tname,
            "items_patched": len(items_in),
            "take_vol_db": op.get("take_vol_db"),
            "take_pan": op.get("take_pan"),
        }
    )


def _op_fade_gate(ctx: _OpContext, oi: int, op: RecipeOpDict, tidx: int, tname: str) -> None:
    kind = op["op"]
    wins = op.get("active_windows") or (
        [list(ctx.wet_range)]
        if ctx.wet_range is not None
        else (
            [[float(ctx.default_song["start_s"]), float(ctx.default_song["end_s"])]]
            if ctx.default_song
            else None
        )
    )
    if not wins:
        raise ValueError(f"Op #{oi} ({kind}) requires active_windows or song.")
    win_pairs = [(float(w[0]), float(w[1])) for w in wins]
    if kind == "mute_with_fade":
        ctx.applied_ops.append(
            {
                "op": kind,
                "track": tname,
                **ctx.patcher.set_mute_with_fade(
                    ctx.idx,
                    tidx,
                    win_pairs,
                    fade_ms=float(op.get("fade_ms", 40.0)),
                    mute_pad_ms=float(op.get("mute_pad_ms", 10.0)),
                    level_db=float(op.get("level_db", 0.0)),
                ),
            }
        )
        return
    fx = resolve_fx_on_track(ctx.idx, tidx, op["fx"])
    ctx.record_touch(tidx, tname, oi, kind, fx, op)
    ctx.applied_ops.append(
        {
            "op": kind,
            "track": tname,
            **ctx.patcher.set_bypass_with_fade(
                ctx.idx,
                dict(fx),
                win_pairs,
                fade_ms=float(op.get("fade_ms", 40.0)),
                bypass_pad_ms=float(op.get("bypass_pad_ms", 10.0)),
                bypass_param_idx=(
                    str(op["bypass_param_idx"]) if op.get("bypass_param_idx") is not None else None
                ),
                wet_param_idx=(
                    str(op["wet_param_idx"]) if op.get("wet_param_idx") is not None else None
                ),
            ),
        }
    )


_OpHandler = Callable[[_OpContext, int, RecipeOpDict, int, str], None]

_OP_HANDLERS: dict[str, _OpHandler] = {
    "set_fx_bypass": _op_set_fx_bypass,
    "set_track_vol": _op_set_track_vol,
    "set_track_phase": _op_set_track_phase,
    "set_jsfx_slider": _op_set_jsfx_slider,
    "insert_reaeq": _op_insert_fx,
    "insert_jsfx": _op_insert_fx,
    "insert_parmenv": _op_insert_parmenv,
    "insert_vol_automation": _op_insert_vol_automation,
    "edit_envelope_region": _op_edit_envelope_region,
    "edit_reaeq_band": _op_edit_reaeq_band,
    "edit_reacomp": _op_edit_reacomp,
    "edit_send": _op_edit_send,
    "add_send": _op_edit_send,
    "set_zero_fades": _op_set_zero_fades,
    "set_item_take_vol": _op_set_item_take_vol,
    "mute_with_fade": _op_fade_gate,
    "bypass_with_fade": _op_fade_gate,
}


def _apply_single_op(
    idx: RppIndex,
    patcher: RppPatcher,
    tmap: dict[int, TrackDict],
    all_tids: set[int],
    oi: int,
    op: RecipeOpDict,
    tidx: int,
    tname: str,
    wet_range: tuple[float, float] | None,
    default_song: RegionDict | None,
    inserted_fxs: list[dict[str, Any]],
    applied_ops: list[dict[str, Any]],
    record_touch: Any,
    plugins: PluginRegistry | None,
) -> None:
    """Dispatch a single validated patch operation through `_OP_HANDLERS`."""
    ctx = _OpContext(
        idx=idx,
        patcher=patcher,
        tmap=tmap,
        all_tids=all_tids,
        wet_range=wet_range,
        default_song=default_song,
        inserted_fxs=inserted_fxs,
        applied_ops=applied_ops,
        record_touch=record_touch,
        plugins=plugins,
    )
    kind = op["op"]
    handler = _OP_HANDLERS.get(kind)
    if handler is None:
        raise ValueError(f"Unknown patch op: {kind!r}")
    handler(ctx, oi, op, tidx, tname)


__all__ = ["_OP_HANDLERS", "_OpContext", "_apply_single_op", "resolve_fx_on_track"]
