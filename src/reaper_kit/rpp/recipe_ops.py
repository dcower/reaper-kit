"""Pure-stdlib FX resolution and single-operation application for patch recipes."""

from __future__ import annotations

from typing import Any

from ..config import PluginRegistry
from .blocks import build_jsfx_block, build_parmenv_block, build_reaeq_block, build_volenv_block
from .indexer import RppIndex
from .patcher import RppPatcher
from .routing import resolve_track


def resolve_fx_on_track(
    idx: RppIndex, track_idx: int, fx_query: str | int, nth: int = 0
) -> dict[str, Any]:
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


def _apply_single_op(
    idx: RppIndex,
    patcher: RppPatcher,
    tmap: dict[int, dict[str, Any]],
    all_tids: set[int],
    oi: int,
    op: dict[str, Any],
    tidx: int,
    tname: str,
    wet_range: tuple[float, float] | None,
    default_song: dict[str, Any] | None,
    inserted_fxs: list[dict[str, Any]],
    applied_ops: list[dict[str, Any]],
    record_touch: Any,
    plugins: PluginRegistry | None,
) -> None:
    kind, fx_indent = op["op"], ("    " if tidx == 0 else "      ")
    sp = plugins.search_path if plugins is not None else None
    if kind == "set_fx_bypass":
        try:
            fx = resolve_fx_on_track(idx, tidx, op["fx"])
        except (ValueError, KeyError):
            if op.get("optional"):
                applied_ops.append(
                    {"op": kind, "track": tname, "fx": str(op["fx"]), "skipped": "not_present"}
                )
                return
            raise
        record_touch(tidx, tname, oi, kind, fx, op)
        patcher.set_fx_bypass(
            fx["byte_start"],
            bypassed=bool(op.get("bypassed", True)),
            offline=bool(op.get("offline", False)),
        )
        applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
                "bypassed": bool(op.get("bypassed", True)),
            }
        )
    elif kind == "set_track_vol":
        vdb, pan = (
            (float(op["vol_db"]) if "vol_db" in op else None),
            (float(op["pan"]) if "pan" in op else None),
        )
        if tidx == 0:
            if vdb is None:
                raise ValueError("set_track_vol on MASTER requires vol_db")
            patcher.set_master_vol(vdb)
        else:
            patcher.set_track_vol(
                tmap[tidx]["byte_start"], tmap[tidx]["byte_end"], vol_db=vdb, pan=pan
            )
        applied_ops.append({"op": kind, "track": tname, "vol_db": vdb, "pan": pan})
    elif kind == "set_track_phase":
        if tidx == 0:
            raise ValueError("set_track_phase applies to non-Master tracks (track_idx > 0).")
        patcher.set_track_phase(
            tmap[tidx]["byte_start"],
            tmap[tidx]["byte_end"],
            inverted=bool(op.get("inverted", True)),
        )
        applied_ops.append({"op": kind, "track": tname, "inverted": bool(op.get("inverted", True))})
    elif kind == "set_jsfx_slider":
        fx = resolve_fx_on_track(idx, tidx, op["fx"], nth=int(op.get("nth", 0) or 0))
        record_touch(tidx, tname, oi, kind, fx, op)
        patcher.set_jsfx_slider(fx["byte_start"], fx["byte_end"], int(op["slider"]), op["value"])
        applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
                "slider": int(op["slider"]),
                "value": op["value"],
            }
        )
    elif kind in ("insert_reaeq", "insert_jsfx"):
        cname = str(op.get("custom_name", "Alchemist EQ" if kind == "insert_reaeq" else ""))
        jp_str = "" if kind == "insert_reaeq" else str(op["js_path"])
        block = (
            build_reaeq_block(
                op["bands"],
                custom_name=cname,
                bypassed=bool(op.get("bypassed", False)),
                wet=float(op.get("wet", 1.0)),
                wet_range=wet_range,
                wet_ramp_s=float(op.get("wet_ramp_s", 0.05)),
                indent=fx_indent,
                eol=patcher.eol,
            )
            if kind == "insert_reaeq"
            else build_jsfx_block(
                jp_str,
                list(op.get("sliders", [])),
                custom_name=cname,
                bypassed=bool(op.get("bypassed", False)),
                wet=float(op.get("wet", 1.0)),
                wet_range=wet_range,
                wet_ramp_s=float(op.get("wet_ramp_s", 0.05)),
                num_sliders=op.get("num_sliders"),
                indent=fx_indent,
                eol=patcher.eol,
                search_path=sp,
            )
        )
        wrapped = tidx != 0 and not int(tmap[tidx].get("fxchain_byte_end") or 0)
        patcher.insert_fx_on_track(idx, tidx, block)
        inserted_fxs.append(
            {
                "track_idx": tidx,
                "edit_idx": len(patcher._edits) - 1,
                "name": cname or jp_str,
                "custom_name": cname,
                "js_path": jp_str,
                "wrapped_fxchain": wrapped,
            }
        )
        rec = {"op": kind, "track": tname, "wet_range": list(wet_range) if wet_range else None}
        rec.update(
            {"custom_name": cname, "bands": len(op["bands"])}
            if kind == "insert_reaeq"
            else {"js_path": jp_str}
        )
        applied_ops.append(rec)
    elif kind == "insert_parmenv":
        fx_q, raw_pidx, raw_pts = (
            (op.get("fx_match") if op.get("fx_match") is not None else op.get("fx")),
            op.get("param_idx"),
            (op.get("points") or []),
        )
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
        nth, is_slot = (
            int(op.get("nth", 0) or 0),
            isinstance(fx_q, int) or (isinstance(fx_q, str) and fx_q.lstrip("#Ss").isdigit()),
        )
        matches = (
            []
            if is_slot
            else [
                r
                for r in inserted_fxs
                if r["track_idx"] == tidx
                and str(fx_q).lower() in (r["custom_name"] + r["name"] + r["js_path"]).lower()
            ]
        )
        if nth < len(matches):
            tgt = matches[nth]
            patcher.append_parmenv_to_edit(
                tgt["edit_idx"],
                build_parmenv_block(
                    pidx_s,
                    pts,
                    label=label,
                    min_v=min_v,
                    max_v=max_v,
                    mid_v=mid_v,
                    indent=fx_indent,
                    eol=patcher.eol,
                ),
                inside_wrapped_fxchain=tgt["wrapped_fxchain"],
            )
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    "fx": tgt["name"],
                    "param_idx": pidx_s,
                    "label": label,
                    "points": len(pts),
                    "target": "inserted_fx",
                }
            )
        else:
            fx = resolve_fx_on_track(idx, tidx, fx_q, nth=nth)
            record_touch(tidx, tname, oi, kind, fx, op)
            ex_env = next(
                (
                    e
                    for e in idx.get_envelopes_for_tracks([tidx], active_only=False)
                    if e.get("fx_id") == fx.get("id")
                    and e.get("env_type") == "PARMENV"
                    and str(e.get("param_idx", "")) == pidx_s
                ),
                None,
            )
            patcher.insert_parmenv(
                fx["byte_end"],
                pidx_s,
                pts,
                label=label,
                min_v=min_v,
                max_v=max_v,
                mid_v=mid_v,
                indent=fx_indent,
                existing_env=ex_env,
            )
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
                    "param_idx": pidx_s,
                    "label": label,
                    "points": len(pts),
                    "target": "existing_fx",
                }
            )
    elif kind == "insert_vol_automation":
        if tidx == 0:
            raise ValueError("insert_vol_automation is for <TRACK>; use VOLENV2 on tracks.")
        pts, env_tag = (
            [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in op["points"]],
            str(op.get("env_tag", "VOLENV2")),
        )
        patcher.insert_track_envelope(
            tmap[tidx]["byte_start"],
            tmap[tidx]["byte_end"],
            build_volenv_block(pts, env_tag=env_tag, indent="    ", eol=patcher.eol),
        )
        applied_ops.append({"op": kind, "track": tname, "env_tag": env_tag, "points": len(pts)})
    elif kind == "edit_envelope_region":
        if wet_range is None:
            if default_song is None:
                raise ValueError(f"Op #{oi} (edit_envelope_region) requires song or wet_range.")
            wet_range = (float(default_song["start_s"]), float(default_song["end_s"]))
        env_type, mode, val, ramp_s = (
            str(op.get("env_type", "MASTERVOLENV2" if tidx == 0 else "VOLENV2")),
            str(op.get("mode", "scale_db")),
            float(op.get("value", 0.0)),
            float(op.get("ramp_s", 0.05)),
        )
        cands = [
            e
            for e in idx.get_envelopes_for_tracks([tidx], active_only=False)
            if e["env_type"] == env_type
            and (
                not op.get("param_name")
                or op["param_name"].lower() in (e["param_name"] or "").lower()
            )
        ]
        if cands:
            tgt = next((e for e in cands if e["active"]), cands[0])
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    "env_type": env_type,
                    **patcher.edit_envelope_region(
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
        else:
            if tidx == 0:
                raise ValueError(f"No existing {env_type} found on MASTER.")
            lin, (st_r, en_r) = (
                ((10.0 ** (val / 20.0)) if mode in ("scale_db", "set_db") else val),
                wet_range,
            )
            pts = (
                ([(0.0, 1.0, 0)] + ([(st_r - ramp_s, 1.0, 0)] if st_r - ramp_s > 1e-4 else []))
                if st_r > 0
                else []
            )
            pts.extend([(st_r, lin, 0), (en_r, lin, 0), (en_r + ramp_s, 1.0, 0)])
            patcher.insert_track_envelope(
                tmap[tidx]["byte_start"],
                tmap[tidx]["byte_end"],
                build_volenv_block(pts, env_tag=env_type, indent="    ", eol=patcher.eol),
            )
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    "env_type": env_type,
                    "created_new": True,
                    "range": list(wet_range),
                    "value": val,
                }
            )
    elif kind == "edit_reaeq_band":
        fx = resolve_fx_on_track(idx, tidx, op.get("fx", "ReaEQ"))
        record_touch(tidx, tname, oi, kind, fx, op)
        applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
                **patcher.edit_reaeq_band(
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
    elif kind == "edit_reacomp":
        fx = resolve_fx_on_track(idx, tidx, op.get("fx", "ReaComp"))
        record_touch(tidx, tname, oi, kind, fx, op)
        applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "fx": f"#{fx['slot_idx'] + 1} {fx['name']}",
                **patcher.edit_reacomp(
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
    elif kind in ("edit_send", "add_send"):
        if kind == "add_send" and tidx == 0:
            raise ValueError("add_send applies to non-Master destination tracks (track_idx > 0).")
        src_tidx = resolve_track(tmap, all_tids, str(op["src_track"]))
        res = (
            patcher.edit_send(
                tmap[tidx]["byte_start"],
                tmap[tidx]["byte_end"],
                src_idx=src_tidx,
                vol_db=op.get("vol_db"),
                muted=op.get("muted"),
                mode=op.get("mode"),
            )
            if kind == "edit_send"
            else patcher.add_send(
                tidx,
                tmap[tidx]["byte_start"],
                tmap[tidx]["byte_end"],
                src_idx=src_tidx,
                vol_db=float(op.get("vol_db", 0.0)),
                mode=int(op.get("mode", 0)),
                src_chan=int(op.get("src_chan", 0)),
                dst_chan=int(op.get("dst_chan", 0)),
                muted=bool(op.get("muted", False)),
            )
        )
        applied_ops.append({"op": kind, "dst_track": tname, **res})
    elif kind == "set_zero_fades":
        s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
        st_f, en_f = (float(s_obj["start_s"]), float(s_obj["end_s"])) if s_obj else (0.0, 1e9)
        fade_s, filter_t, patched = (
            float(op.get("fade_ms", 5.0)) / 1000.0,
            (tidx if op.get("track") not in (None, 0, "0", "ALL") else None),
            0,
        )
        for it in idx.get_items_in_range(st_f, en_f, unmuted_only=True):
            if it["active_type"] == "MIDI" or (
                filter_t is not None and it["track_idx"] != filter_t
            ):
                continue
            fi = fade_s if (it.get("fadein_s") or 0.0) <= 1e-6 else None
            fo = fade_s if (it.get("fadeout_s") or 0.0) <= 1e-6 else None
            if fi is not None or fo is not None:
                patcher.set_item_fades(it["byte_start"], it["byte_end"], fadein_s=fi, fadeout_s=fo)
                patched += 1
        applied_ops.append(
            {
                "op": kind,
                "scope": s_obj["name"] if s_obj else "ALL",
                "fade_ms": round(fade_s * 1000.0, 2),
                "items_patched": patched,
            }
        )
    elif kind == "set_item_take_vol":
        s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
        st_f, en_f = (
            float(op.get("start_s", s_obj["start_s"] if s_obj else 0.0)),
            float(op.get("end_s", s_obj["end_s"] if s_obj else 1e9)),
        )
        items_in = [
            it
            for it in idx.get_items_in_range(st_f, en_f, unmuted_only=True)
            if it["track_idx"] == tidx
        ]
        for it in items_in:
            patcher.set_item_take_vol(
                it["byte_start"],
                it["byte_end"],
                take_vol_db=op.get("take_vol_db"),
                take_pan=op.get("take_pan"),
            )
        applied_ops.append(
            {
                "op": kind,
                "track": tname,
                "items_patched": len(items_in),
                "take_vol_db": op.get("take_vol_db"),
                "take_pan": op.get("take_pan"),
            }
        )
    elif kind in ("mute_with_fade", "bypass_with_fade"):
        wins = op.get("active_windows") or (
            [list(wet_range)]
            if wet_range is not None
            else (
                [[float(default_song["start_s"]), float(default_song["end_s"])]]
                if default_song
                else None
            )
        )
        if not wins:
            raise ValueError(f"Op #{oi} ({kind}) requires active_windows or song.")
        win_pairs = [(float(w[0]), float(w[1])) for w in wins]
        if kind == "mute_with_fade":
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    **patcher.set_mute_with_fade(
                        idx,
                        tidx,
                        win_pairs,
                        fade_ms=float(op.get("fade_ms", 40.0)),
                        mute_pad_ms=float(op.get("mute_pad_ms", 10.0)),
                        level_db=float(op.get("level_db", 0.0)),
                    ),
                }
            )
        else:
            fx = resolve_fx_on_track(idx, tidx, op["fx"])
            record_touch(tidx, tname, oi, kind, fx, op)
            applied_ops.append(
                {
                    "op": kind,
                    "track": tname,
                    **patcher.set_bypass_with_fade(
                        idx,
                        fx,
                        win_pairs,
                        fade_ms=float(op.get("fade_ms", 40.0)),
                        bypass_pad_ms=float(op.get("bypass_pad_ms", 10.0)),
                        bypass_param_idx=op.get("bypass_param_idx"),
                        wet_param_idx=op.get("wet_param_idx"),
                    ),
                }
            )
    else:
        raise ValueError(f"Unknown patch op: {kind!r}")


__all__ = ["_apply_single_op", "resolve_fx_on_track"]
