"""Typed recipe schema validation, op expansion, and blast-radius-guarded runner (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, ProtectionPolicy
from .blocks import build_jsfx_block, build_parmenv_block, build_reaeq_block, build_volenv_block
from .indexer import RppIndex
from .inspect_fx_stereo import analyze_album_matrix
from .patcher import BlastRadiusError, RppPatcher
from .routing import active_track_closure, resolve_track

SUPPORTED_RECIPE_OPS: frozenset[str] = frozenset({
    "set_fx_bypass", "set_track_vol", "set_track_phase", "set_jsfx_slider", "set_jsfx_sliders",
    "insert_reaeq", "insert_jsfx", "insert_parmenv", "insert_vol_automation", "edit_envelope_region",
    "edit_reaeq_band", "edit_reacomp", "edit_send", "add_send", "set_zero_fades",
    "set_item_take_vol", "mute_with_fade", "bypass_with_fade",
})


@dataclass(frozen=True)
class RecipeOp:
    op: str
    track: int | str = 0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InsertJsfxOp(RecipeOp):
    js_path: str = ""
    sliders: tuple[float | int | str, ...] = ()
    custom_name: str = ""
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class InsertReaEqOp(RecipeOp):
    bands: tuple[dict[str, Any], ...] = ()
    custom_name: str = "Alchemist EQ"
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class SetJsfxSlidersOp(RecipeOp):
    fx: int | str = ""
    sliders: dict[int, Any] = field(default_factory=dict)
    nth: int = 0


@dataclass(frozen=True)
class SetTrackVolOp(RecipeOp):
    vol_db: float | None = None
    pan: float | None = None


@dataclass(frozen=True)
class EditSendOp(RecipeOp):
    src_track: int | str = 0
    vol_db: float | None = None
    muted: bool | None = None
    mode: int | None = None


@dataclass(frozen=True)
class EditEnvelopeRegionOp(RecipeOp):
    env_type: str = "VOLENV2"
    mode: str = "scale_db"
    value: float = 0.0
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class PatchRecipe:
    ops: tuple[RecipeOp, ...]
    song: str | None = None
    render: dict[str, Any] | None = None
    remap_media: dict[str, str] = field(default_factory=dict)
    remote_media_root: str | None = None


def _parse_recipe_op(op: Mapping[str, Any], index: int) -> RecipeOp:
    if not isinstance(op, Mapping):
        raise ValueError(f"Recipe op #{index} must be a mapping, got {type(op).__name__}")
    kind = str(op.get("op") or "").strip()
    if kind not in SUPPORTED_RECIPE_OPS:
        raise ValueError(f"Recipe op #{index} has missing/unknown op {kind!r}")
    track, raw, wr_raw = op.get("track", 0), dict(op), op.get("wet_range")
    wr: tuple[float, float] | None = None
    if wr_raw is not None:
        if not isinstance(wr_raw, Sequence) or isinstance(wr_raw, (str, bytes)) or len(wr_raw) < 2:
            raise ValueError(f"Recipe op #{index} ({kind}) has invalid 'wet_range': {wr_raw!r}")
        wr = (float(wr_raw[0]), float(wr_raw[1]))
    if kind == "insert_jsfx":
        if not str(op.get("js_path") or "").strip():
            raise ValueError(f"Recipe op #{index} (insert_jsfx) requires 'js_path'")
        return InsertJsfxOp(op=kind, track=track, raw=raw, js_path=str(op["js_path"]), sliders=tuple(op.get("sliders") or ()), custom_name=str(op.get("custom_name", "")), wet_range=wr)
    if kind == "insert_reaeq":
        bands = op.get("bands")
        if not isinstance(bands, Sequence) or not bands:
            raise ValueError(f"Recipe op #{index} (insert_reaeq) requires non-empty 'bands'")
        return InsertReaEqOp(op=kind, track=track, raw=raw, bands=tuple(dict(b) for b in bands), custom_name=str(op.get("custom_name", "Alchemist EQ")), wet_range=wr)
    if kind == "set_jsfx_sliders":
        sliders = op.get("sliders")
        if not isinstance(sliders, Mapping) or not sliders:
            raise ValueError(f"Recipe op #{index} (set_jsfx_sliders) requires non-empty 'sliders' dict")
        norm = {int(k): v for k, v in sliders.items()}
        if any(not 1 <= k <= 64 for k in norm):
            raise ValueError("JSFX slider index must be 1..64")
        return SetJsfxSlidersOp(op=kind, track=track, raw=raw, fx=op["fx"], sliders=norm, nth=int(op.get("nth", 0) or 0))
    if kind == "set_track_vol":
        return SetTrackVolOp(op=kind, track=track, raw=raw, vol_db=float(op["vol_db"]) if op.get("vol_db") is not None else None, pan=float(op["pan"]) if op.get("pan") is not None else None)
    if kind == "edit_send":
        if "src_track" not in op:
            raise ValueError(f"Recipe op #{index} (edit_send) requires 'src_track'")
        return EditSendOp(op=kind, track=track, raw=raw, src_track=op["src_track"], vol_db=op.get("vol_db"), muted=op.get("muted"), mode=op.get("mode"))
    if kind == "edit_envelope_region":
        return EditEnvelopeRegionOp(op=kind, track=track, raw=raw, env_type=str(op.get("env_type", "VOLENV2")), mode=str(op.get("mode", "scale_db")), value=float(op.get("value", 0.0)), wet_range=wr)
    return RecipeOp(op=kind, track=track, raw=raw)


def validate_recipe(recipe: Mapping[str, Any]) -> PatchRecipe:
    """Validate a declarative recipe mapping against ``RecipeSchema``."""
    if not isinstance(recipe, Mapping):
        raise ValueError(f"Recipe must be a mapping, got {type(recipe).__name__}")
    raw_ops = recipe.get("ops", [])
    if not isinstance(raw_ops, Sequence) or isinstance(raw_ops, (str, bytes)):
        raise ValueError("Recipe 'ops' must be a sequence of op dicts")
    return PatchRecipe(
        ops=tuple(_parse_recipe_op(op, i) for i, op in enumerate(raw_ops)),
        song=str(recipe["song"]) if recipe.get("song") else None,
        render=dict(recipe["render"]) if isinstance(recipe.get("render"), Mapping) else None,
        remap_media={str(k): str(v) for k, v in (recipe.get("remap_media") or {}).items()},
        remote_media_root=str(recipe["remote_media_root"]) if recipe.get("remote_media_root") else None,
    )


def expand_recipe_ops(ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand compact ``set_jsfx_sliders`` ops into sorted ``set_jsfx_slider`` ops."""
    out: list[dict[str, Any]] = []
    for op in ops:
        if op.get("op") != "set_jsfx_sliders":
            out.append(dict(op))
            continue
        sliders = op.get("sliders")
        if not isinstance(sliders, dict) or not sliders:
            raise ValueError("set_jsfx_sliders requires a non-empty 'sliders' dict")
        norm = {int(k): v for k, v in sliders.items()}
        for sidx in sorted(norm):
            if not 1 <= sidx <= 64:
                raise ValueError(f"JSFX slider index must be 1..64, got {sidx}")
            eop: dict[str, Any] = {"op": "set_jsfx_slider", "track": op.get("track", 0), "fx": op["fx"], "slider": sidx, "value": norm[sidx]}
            if op.get("nth") is not None:
                eop["nth"] = int(op["nth"])
            if "note" in op:
                eop["note"] = op["note"]
            out.append(eop)
    return out


def resolve_fx_on_track(idx: RppIndex, track_idx: int, fx_query: str | int, nth: int = 0) -> dict[str, Any]:
    """Resolve an FX slot on ``track_idx`` by 1-based slot number or substring match."""
    fxs = idx.get_fx(track_idx=track_idx)
    if nth < 0:
        raise ValueError(f"FX nth must be >= 0, got {nth}")
    if isinstance(fx_query, int) or (isinstance(fx_query, str) and fx_query.lstrip("#Ss").isdigit()):
        if nth != 0:
            raise KeyError(f"Track #{track_idx} slot lookup {fx_query!r} does not support nth={nth}")
        slot = int(str(fx_query).lstrip("#Ss"))
        hit = next((f for f in fxs if f["slot_idx"] + 1 == slot), None)
        if hit is not None:
            return hit
        raise KeyError(f"Track #{track_idx} has no FX at slot #{slot}")
    ql = str(fx_query).lower()
    active_m = [f for f in fxs if f["is_active"] and (ql in f["name"].lower() or ql in (f["custom_name"] or "").lower() or ql in (f["js_path"] or "").lower())]
    if nth < len(active_m):
        return active_m[nth]
    all_m = [f for f in fxs if ql in f["name"].lower() or ql in (f["custom_name"] or "").lower() or ql in (f["js_path"] or "").lower()]
    if nth < len(all_m):
        return all_m[nth]
    raise KeyError(f"No FX matching {fx_query!r} (nth={nth}) found on track #{track_idx}")


def build_reaper_cli_hint(clone_path: Path) -> str:
    return f'REAPER -newinst -nosplash -ignoreerrors -renderproject "{clone_path}"'


def _compute_blast_map(idx: RppIndex, policy: ProtectionPolicy) -> dict[int, dict[str, Any]]:
    mat = analyze_album_matrix(idx)
    songs = idx.get_regions(songs_only=True)
    track_songs: dict[int, list[str]] = {0: [s["name"] for s in songs]}
    for s in songs:
        act, _, _ = active_track_closure(idx, s["start_s"], s["end_s"])
        for ti in act:
            track_songs.setdefault(ti, []).append(s["name"])
    out: dict[int, dict[str, Any]] = {}
    for ti, slist in track_songs.items():
        n = len(slist)
        tier = "MASTER" if ti == 0 else ("ALBUM-WIDE" if n >= policy.blast_radius_album_wide_threshold else ("MULTI-SONG" if n >= policy.blast_radius_multi_song_threshold else "SONG-EXCLUSIVE"))
        out[ti] = {"tier": tier, "song_count": n, "total_songs": mat["total_songs"], "songs": slist}
    return out


def _apply_single_op(
    idx: RppIndex, patcher: RppPatcher, tmap: dict[int, dict[str, Any]], all_tids: set[int],
    oi: int, op: dict[str, Any], tidx: int, tname: str, wet_range: tuple[float, float] | None,
    default_song: dict[str, Any] | None, inserted_fxs: list[dict[str, Any]],
    applied_ops: list[dict[str, Any]], record_touch: Any, plugins: PluginRegistry | None,
) -> None:
    kind, fx_indent = op["op"], ("    " if tidx == 0 else "      ")
    sp = plugins.search_path if plugins is not None else None
    if kind == "set_fx_bypass":
        try:
            fx = resolve_fx_on_track(idx, tidx, op["fx"])
        except (ValueError, KeyError):
            if op.get("optional"):
                applied_ops.append({"op": kind, "track": tname, "fx": str(op["fx"]), "skipped": "not_present"})
                return
            raise
        record_touch(tidx, tname, oi, kind, fx, op)
        patcher.set_fx_bypass(fx["byte_start"], bypassed=bool(op.get("bypassed", True)), offline=bool(op.get("offline", False)))
        applied_ops.append({"op": kind, "track": tname, "fx": f"#{fx['slot_idx']+1} {fx['name']}", "bypassed": bool(op.get("bypassed", True))})
    elif kind == "set_track_vol":
        vdb, pan = (float(op["vol_db"]) if "vol_db" in op else None), (float(op["pan"]) if "pan" in op else None)
        if tidx == 0:
            if vdb is None:
                raise ValueError("set_track_vol on MASTER requires vol_db")
            patcher.set_master_vol(vdb)
        else:
            patcher.set_track_vol(tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], vol_db=vdb, pan=pan)
        applied_ops.append({"op": kind, "track": tname, "vol_db": vdb, "pan": pan})
    elif kind == "set_track_phase":
        if tidx == 0:
            raise ValueError("set_track_phase applies to non-Master tracks (track_idx > 0).")
        patcher.set_track_phase(tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], inverted=bool(op.get("inverted", True)))
        applied_ops.append({"op": kind, "track": tname, "inverted": bool(op.get("inverted", True))})
    elif kind == "set_jsfx_slider":
        fx = resolve_fx_on_track(idx, tidx, op["fx"], nth=int(op.get("nth", 0) or 0))
        record_touch(tidx, tname, oi, kind, fx, op)
        patcher.set_jsfx_slider(fx["byte_start"], fx["byte_end"], int(op["slider"]), op["value"])
        applied_ops.append({"op": kind, "track": tname, "fx": f"#{fx['slot_idx']+1} {fx['name']}", "slider": int(op["slider"]), "value": op["value"]})
    elif kind in ("insert_reaeq", "insert_jsfx"):
        cname = str(op.get("custom_name", "Alchemist EQ" if kind == "insert_reaeq" else ""))
        jp_str = "" if kind == "insert_reaeq" else str(op["js_path"])
        block = (
            build_reaeq_block(op["bands"], custom_name=cname, bypassed=bool(op.get("bypassed", False)), wet=float(op.get("wet", 1.0)), wet_range=wet_range, wet_ramp_s=float(op.get("wet_ramp_s", 0.05)), indent=fx_indent, eol=patcher.eol)
            if kind == "insert_reaeq"
            else build_jsfx_block(jp_str, list(op.get("sliders", [])), custom_name=cname, bypassed=bool(op.get("bypassed", False)), wet=float(op.get("wet", 1.0)), wet_range=wet_range, wet_ramp_s=float(op.get("wet_ramp_s", 0.05)), num_sliders=op.get("num_sliders"), indent=fx_indent, eol=patcher.eol, search_path=sp)
        )
        wrapped = tidx != 0 and not int(tmap[tidx].get("fxchain_byte_end") or 0)
        patcher.insert_fx_on_track(idx, tidx, block)
        inserted_fxs.append({"track_idx": tidx, "edit_idx": len(patcher._edits) - 1, "name": cname or jp_str, "custom_name": cname, "js_path": jp_str, "wrapped_fxchain": wrapped})
        rec = {"op": kind, "track": tname, "wet_range": list(wet_range) if wet_range else None}
        rec.update({"custom_name": cname, "bands": len(op["bands"])} if kind == "insert_reaeq" else {"js_path": jp_str})
        applied_ops.append(rec)
    elif kind == "insert_parmenv":
        fx_q, raw_pidx, raw_pts = (op.get("fx_match") if op.get("fx_match") is not None else op.get("fx")), op.get("param_idx"), (op.get("points") or [])
        if fx_q is None or not str(fx_q).strip() or raw_pidx is None or not str(raw_pidx).strip() or not raw_pts:
            raise ValueError(f"Op #{oi} (insert_parmenv) requires 'fx_match', 'param_idx', and non-empty 'points'.")
        pidx_s, label = str(raw_pidx).strip(), str(op.get("label", ""))
        pts = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in raw_pts]
        min_v, max_v = float(op.get("min_v", 0.0)), float(op.get("max_v", 1.0))
        mid_v = float(op["mid_v"]) if op.get("mid_v") is not None else 0.5 * (min_v + max_v)
        nth, is_slot = int(op.get("nth", 0) or 0), isinstance(fx_q, int) or (isinstance(fx_q, str) and fx_q.lstrip("#Ss").isdigit())
        matches = [] if is_slot else [r for r in inserted_fxs if r["track_idx"] == tidx and str(fx_q).lower() in (r["custom_name"] + r["name"] + r["js_path"]).lower()]
        if nth < len(matches):
            tgt = matches[nth]
            patcher.append_parmenv_to_edit(tgt["edit_idx"], build_parmenv_block(pidx_s, pts, label=label, min_v=min_v, max_v=max_v, mid_v=mid_v, indent=fx_indent, eol=patcher.eol), inside_wrapped_fxchain=tgt["wrapped_fxchain"])
            applied_ops.append({"op": kind, "track": tname, "fx": tgt["name"], "param_idx": pidx_s, "label": label, "points": len(pts), "target": "inserted_fx"})
        else:
            fx = resolve_fx_on_track(idx, tidx, fx_q, nth=nth)
            record_touch(tidx, tname, oi, kind, fx, op)
            ex_env = next((e for e in idx.get_envelopes_for_tracks([tidx], active_only=False) if e.get("fx_id") == fx.get("id") and e.get("env_type") == "PARMENV" and str(e.get("param_idx", "")) == pidx_s), None)
            patcher.insert_parmenv(fx["byte_end"], pidx_s, pts, label=label, min_v=min_v, max_v=max_v, mid_v=mid_v, indent=fx_indent, existing_env=ex_env)
            applied_ops.append({"op": kind, "track": tname, "fx": f"#{fx['slot_idx']+1} {fx['name']}", "param_idx": pidx_s, "label": label, "points": len(pts), "target": "existing_fx"})
    elif kind == "insert_vol_automation":
        if tidx == 0:
            raise ValueError("insert_vol_automation is for <TRACK>; use VOLENV2 on tracks.")
        pts, env_tag = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in op["points"]], str(op.get("env_tag", "VOLENV2"))
        patcher.insert_track_envelope(tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], build_volenv_block(pts, env_tag=env_tag, indent="    ", eol=patcher.eol))
        applied_ops.append({"op": kind, "track": tname, "env_tag": env_tag, "points": len(pts)})
    elif kind == "edit_envelope_region":
        if wet_range is None:
            if default_song is None:
                raise ValueError(f"Op #{oi} (edit_envelope_region) requires song or wet_range.")
            wet_range = (float(default_song["start_s"]), float(default_song["end_s"]))
        env_type, mode, val, ramp_s = str(op.get("env_type", "MASTERVOLENV2" if tidx == 0 else "VOLENV2")), str(op.get("mode", "scale_db")), float(op.get("value", 0.0)), float(op.get("ramp_s", 0.05))
        cands = [e for e in idx.get_envelopes_for_tracks([tidx], active_only=False) if e["env_type"] == env_type and (not op.get("param_name") or op["param_name"].lower() in (e["param_name"] or "").lower())]
        if cands:
            tgt = next((e for e in cands if e["active"]), cands[0])
            applied_ops.append({"op": kind, "track": tname, "env_type": env_type, **patcher.edit_envelope_region(tgt["byte_start"], tgt["byte_end"], wet_range[0], wet_range[1], mode=mode, value=val, ramp_s=ramp_s, preserve_silence=op.get("preserve_silence"))})
        else:
            if tidx == 0:
                raise ValueError(f"No existing {env_type} found on MASTER.")
            lin, (st_r, en_r) = ((10.0 ** (val / 20.0)) if mode in ("scale_db", "set_db") else val), wet_range
            pts = ([(0.0, 1.0, 0)] + ([(st_r - ramp_s, 1.0, 0)] if st_r - ramp_s > 1e-4 else [])) if st_r > 0 else []
            pts.extend([(st_r, lin, 0), (en_r, lin, 0), (en_r + ramp_s, 1.0, 0)])
            patcher.insert_track_envelope(tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], build_volenv_block(pts, env_tag=env_type, indent="    ", eol=patcher.eol))
            applied_ops.append({"op": kind, "track": tname, "env_type": env_type, "created_new": True, "range": list(wet_range), "value": val})
    elif kind == "edit_reaeq_band":
        fx = resolve_fx_on_track(idx, tidx, op.get("fx", "ReaEQ"))
        record_touch(tidx, tname, oi, kind, fx, op)
        applied_ops.append({"op": kind, "track": tname, "fx": f"#{fx['slot_idx']+1} {fx['name']}", **patcher.edit_reaeq_band(fx["byte_start"], fx["byte_end"], band_num=int(op["band"]), freq_hz=op.get("freq_hz"), gain_db=op.get("gain_db"), bw_oct=op.get("bw_oct"), enabled=op.get("enabled"), band_type=op.get("type"))})
    elif kind == "edit_reacomp":
        fx = resolve_fx_on_track(idx, tidx, op.get("fx", "ReaComp"))
        record_touch(tidx, tname, oi, kind, fx, op)
        applied_ops.append({"op": kind, "track": tname, "fx": f"#{fx['slot_idx']+1} {fx['name']}", **patcher.edit_reacomp(fx["byte_start"], fx["byte_end"], thresh_db=op.get("thresh_db"), ratio=op.get("ratio"), attack_ms=op.get("attack_ms"), release_ms=op.get("release_ms"), wet_db=op.get("wet_db"), dry_db=op.get("dry_db"), detector_input=op.get("detector_input"))})
    elif kind in ("edit_send", "add_send"):
        if kind == "add_send" and tidx == 0:
            raise ValueError("add_send applies to non-Master destination tracks (track_idx > 0).")
        src_tidx = resolve_track(tmap, all_tids, str(op["src_track"]))
        res = (
            patcher.edit_send(tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], src_idx=src_tidx, vol_db=op.get("vol_db"), muted=op.get("muted"), mode=op.get("mode"))
            if kind == "edit_send"
            else patcher.add_send(tidx, tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], src_idx=src_tidx, vol_db=float(op.get("vol_db", 0.0)), mode=int(op.get("mode", 0)), src_chan=int(op.get("src_chan", 0)), dst_chan=int(op.get("dst_chan", 0)), muted=bool(op.get("muted", False)))
        )
        applied_ops.append({"op": kind, "dst_track": tname, **res})
    elif kind == "set_zero_fades":
        s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
        st_f, en_f = (float(s_obj["start_s"]), float(s_obj["end_s"])) if s_obj else (0.0, 1e9)
        fade_s, filter_t, patched = float(op.get("fade_ms", 5.0)) / 1000.0, (tidx if op.get("track") not in (None, 0, "0", "ALL") else None), 0
        for it in idx.get_items_in_range(st_f, en_f, unmuted_only=True):
            if it["active_type"] == "MIDI" or (filter_t is not None and it["track_idx"] != filter_t):
                continue
            fi = fade_s if (it.get("fadein_s") or 0.0) <= 1e-6 else None
            fo = fade_s if (it.get("fadeout_s") or 0.0) <= 1e-6 else None
            if fi is not None or fo is not None:
                patcher.set_item_fades(it["byte_start"], it["byte_end"], fadein_s=fi, fadeout_s=fo)
                patched += 1
        applied_ops.append({"op": kind, "scope": s_obj["name"] if s_obj else "ALL", "fade_ms": round(fade_s * 1000.0, 2), "items_patched": patched})
    elif kind == "set_item_take_vol":
        s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
        st_f, en_f = float(op.get("start_s", s_obj["start_s"] if s_obj else 0.0)), float(op.get("end_s", s_obj["end_s"] if s_obj else 1e9))
        items_in = [it for it in idx.get_items_in_range(st_f, en_f, unmuted_only=True) if it["track_idx"] == tidx]
        for it in items_in:
            patcher.set_item_take_vol(it["byte_start"], it["byte_end"], take_vol_db=op.get("take_vol_db"), take_pan=op.get("take_pan"))
        applied_ops.append({"op": kind, "track": tname, "items_patched": len(items_in), "take_vol_db": op.get("take_vol_db"), "take_pan": op.get("take_pan")})
    elif kind in ("mute_with_fade", "bypass_with_fade"):
        wins = op.get("active_windows") or ([list(wet_range)] if wet_range is not None else ([[float(default_song["start_s"]), float(default_song["end_s"])]] if default_song else None))
        if not wins:
            raise ValueError(f"Op #{oi} ({kind}) requires active_windows or song.")
        win_pairs = [(float(w[0]), float(w[1])) for w in wins]
        if kind == "mute_with_fade":
            applied_ops.append({"op": kind, "track": tname, **patcher.set_mute_with_fade(idx, tidx, win_pairs, fade_ms=float(op.get("fade_ms", 40.0)), mute_pad_ms=float(op.get("mute_pad_ms", 10.0)), level_db=float(op.get("level_db", 0.0)))})
        else:
            fx = resolve_fx_on_track(idx, tidx, op["fx"])
            record_touch(tidx, tname, oi, kind, fx, op)
            applied_ops.append({"op": kind, "track": tname, **patcher.set_bypass_with_fade(idx, fx, win_pairs, fade_ms=float(op.get("fade_ms", 40.0)), bypass_pad_ms=float(op.get("bypass_pad_ms", 10.0)), bypass_param_idx=op.get("bypass_param_idx"), wet_param_idx=op.get("wet_param_idx"))})
    else:
        raise ValueError(f"Unknown patch op: {kind!r}")


def apply_patch_recipe(
    rpp_path: str | Path, out_path: str | Path, recipe: Mapping[str, Any],
    allow_shared: bool = False, dry_run: bool = False, quiet: bool = False,
    *, policy: ProtectionPolicy | None = None, plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Apply a declarative JSON mix/mastering/render recipe safely with blast-radius protection."""
    eff_policy = policy if policy is not None else ProtectionPolicy()
    src, dst = Path(rpp_path).expanduser().resolve(), Path(out_path).expanduser().resolve()
    if eff_policy.no_overwrite_source and dst == src:
        raise ValueError("Refusing to overwrite original .rpp in place — specify a new output path.")
    if eff_policy.is_path_protected(dst):
        raise ValueError(f"Refusing to write to protected path: {dst}")

    with RppIndex(src) as idx:
        tmap, all_tids = idx.get_track_map(), set(idx.get_track_map().keys())
        default_song = idx.find_song(recipe["song"]) if recipe.get("song") else None
        ops = expand_recipe_ops(recipe.get("ops", []))
        blast_map = _compute_blast_map(idx, eff_policy) if ops else {}
        patcher = RppPatcher(src, policy=eff_policy, codecs=codecs, search_path=plugins.search_path if plugins is not None else None)
        applied_ops, blast_checks, artist_fx_touches, inserted_fxs = [], [], [], []

        def _record_touch(t_idx: int, t_name: str, op_i: int, op_kind: str, fx_obj: dict[str, Any], op_dict: dict[str, Any]) -> None:
            envs = [e for e in idx.get_envelopes_for_tracks([t_idx], active_only=False) if e.get("fx_id") == fx_obj.get("id") and e.get("env_type") == "PARMENV"]
            tail = patcher._read_span(fx_obj["byte_end"], fx_obj["byte_end"] + 4096)
            nb = tail.find(b"BYPASS ")
            artist_fx_touches.append({
                "op_index": op_i, "op": op_kind, "track_idx": t_idx, "track": t_name, "fx_slot": fx_obj["slot_idx"] + 1,
                "fx_name": fx_obj["name"], "custom_name": fx_obj.get("custom_name") or "",
                "has_parmenv": bool(envs), "has_programenv": b"<PROGRAMENV " in (tail[:nb] if nb != -1 else tail),
                "parmenvs": [{"param": e.get("param_name") or e.get("param_idx") or "", "points": int(e.get("point_count", 0)), "v_min": e.get("v_min"), "v_max": e.get("v_max")} for e in envs],
                "note": str(op_dict.get("note", "")),
            })

        for oi, op in enumerate(ops):
            kind, raw_t = op["op"], op.get("track", 0)
            tidx, tname = (0, "MASTER") if str(raw_t).upper() in ("MASTER", "0", "#0") else ((ti := resolve_track(tmap, all_tids, str(raw_t))), f"#{ti} {tmap[ti]['path']}")
            wet_range: tuple[float, float] | None = None
            if op.get("wet_range"):
                wet_range = (float(op["wet_range"][0]), float(op["wet_range"][1]))
            elif op.get("song_scoped") or op.get("song"):
                s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
                if not s_obj:
                    raise ValueError(f"Op #{oi} ({kind}) requested song_scoped=True but no song was specified.")
                wet_range = (float(s_obj["start_s"]), float(s_obj["end_s"]))
            is_scoped = (kind in ("insert_reaeq", "insert_jsfx") and wet_range is not None) or kind in ("insert_vol_automation", "insert_parmenv", "edit_envelope_region", "set_zero_fades", "set_item_take_vol", "mute_with_fade", "bypass_with_fade")
            binfo = blast_map.get(tidx, {"tier": "SONG-EXCLUSIVE", "song_count": 0, "total_songs": 0, "songs": []})
            is_shared = binfo["tier"] in ("MASTER", "ALBUM-WIDE", "MULTI-SONG")
            if is_shared and not is_scoped and not allow_shared:
                raise BlastRadiusError(f"BLOCKED op #{oi} ({kind}) on {tname}: track is {binfo['tier']} ({binfo['song_count']}/{binfo['total_songs']} songs). Use region-scoped automation or pass --allow-shared.")
            blast_checks.append({"op_index": oi, "op": kind, "track_idx": tidx, "track": tname, "tier": binfo["tier"], "affected_songs": binfo["song_count"], "guard_status": "SCOPED-SAFE" if (is_shared and is_scoped) else ("SAFE" if not is_shared else "SHARED-OVERRIDE")})
            _apply_single_op(idx, patcher, tmap, all_tids, oi, op, tidx, tname, wet_range, default_song, inserted_fxs, applied_ops, _record_touch, plugins)

        render_summary = None
        if recipe.get("render"):
            rcfg = recipe["render"]
            r_song = idx.find_song(rcfg["song"]) if rcfg.get("song") else default_song
            start_s = float(rcfg["start_s"]) if "start_s" in rcfg else (float(r_song["start_s"]) if r_song else 0.0)
            end_s = float(rcfg["end_s"]) if "end_s" in rcfg else (float(r_song["end_s"]) if r_song else 0.0)
            mode = str(rcfg.get("mode", "master"))
            sel_idxs = [resolve_track(tmap, all_tids, str(x)) for x in rcfg["tracks"]] if rcfg.get("tracks") is not None else None
            default_pat = "$tracknumber_$track" if mode in ("stems", "via-master") else (r_song["name"] if r_song else "$project")
            render_summary = patcher.configure_render(idx=idx, out_dir=str(rcfg["out_dir"]), pattern=str(rcfg.get("pattern", default_pat)), start_s=start_s, end_s=end_s, mode=mode, tail_ms=int(rcfg.get("tail_ms", 2000)), fmt=str(rcfg.get("fmt", "wav24")), selected_track_idxs=sel_idxs)

        media_stats = patcher.remap_media_paths(prefix_map=dict(recipe.get("remap_media") or {}), relative_media_root=recipe.get("remote_media_root")) if (recipe.get("remap_media") or recipe.get("remote_media_root")) else {"remapped_absolute": 0, "absolutized_relative": 0}
        written_path = str(patcher.save_copy(dst)) if not dry_run else None
        if dry_run and artist_fx_touches and not quiet:
            print(f"[artist_fx_touches] {len(artist_fx_touches)} pre-existing FX modified: " + ", ".join(f"T{t['track_idx']}#{t['fx_slot']}:{t['fx_name']}({t['op']})" for t in artist_fx_touches))

    return {
        "src_rpp": str(src), "out_rpp": written_path or str(dst), "dry_run": dry_run, "edit_spans": len(patcher._edits),
        "ops_applied": applied_ops, "blast_checks": blast_checks, "artist_fx_touches": artist_fx_touches,
        "render_config": render_summary, "remapped_media_lines": media_stats["remapped_absolute"],
        "absolutized_relative_media_lines": media_stats["absolutized_relative"], "reaper_cli_command": build_reaper_cli_hint(dst),
    }


__all__ = [
    "SUPPORTED_RECIPE_OPS", "RecipeOp", "InsertJsfxOp", "InsertReaEqOp", "SetJsfxSlidersOp",
    "SetTrackVolOp", "EditSendOp", "EditEnvelopeRegionOp", "PatchRecipe", "validate_recipe",
    "expand_recipe_ops", "resolve_fx_on_track", "build_reaper_cli_hint", "apply_patch_recipe",
]
