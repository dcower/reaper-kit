"""Pure-stdlib MUTEENV and FX bypass ramp pairing analyzer."""

from __future__ import annotations

import math
from typing import Any

from .indexer import RppIndex, read_envelope_points
from .routing import eval_env_simple, fmt_mmss
from .schema import ItemDict, TrackDict


def _estimate_ramp_ms(
    vpts: list[tuple[float, float, int]], t_tog: float, turning_off: bool
) -> float | None:
    if not vpts:
        return None
    if turning_off:
        prev_a = [p[0] for p in vpts if t_tog - 5.0 <= p[0] < t_tog - 1e-4 and p[1] > 0.01]
        return round((t_tog - max(prev_a)) * 1000.0, 1) if prev_a else None
    next_a = [p[0] for p in vpts if t_tog + 1e-4 < p[0] <= t_tog + 5.0 and p[1] > 0.01]
    return round((min(next_a) - t_tog) * 1000.0, 1) if next_a else None


def analyze_mute_fade_pairs(
    idx: RppIndex,
    track_idxs: set[int] | list[int],
    st: float,
    en: float,
    tmap: dict[int, TrackDict],
    items_by_track: dict[int, list[ItemDict]] | None = None,
    rel_origin_s: float = 0.0,
) -> dict[str, Any]:
    """Pair MUTEENV and FX :bypass toggles with VOLENV2/:wet ramps to flag hard clicks vs clean fades."""
    vol_pts_by_t: dict[int, list[tuple[float, float, int]]] = {}
    wet_pts_by_fx: dict[int, list[tuple[float, float, int]]] = {}
    mute_envs, byp_envs = [], []
    for e in idx.get_envelopes_for_tracks(sorted(track_idxs), active_only=True):
        et, pidx = e["env_type"], (e["param_idx"] or "").lower()
        if et in ("VOLENV2", "VOLENV", "MASTERVOLENV2"):
            vol_pts_by_t[e["track_idx"]] = read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )
        elif et == "MUTEENV":
            mute_envs.append(e)
        elif et == "PARMENV" and pidx.endswith(":wet") and e["fx_id"] is not None:
            wet_pts_by_fx[e["fx_id"]] = read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )
        elif et == "PARMENV" and pidx.endswith(":bypass"):
            byp_envs.append(e)

    clean_pairs: list[dict[str, Any]] = []
    hard_toggles: list[dict[str, Any]] = []
    for e in mute_envs:
        tidx = e["track_idx"]
        t_row = tmap.get(tidx)
        tpath = "MASTER" if tidx == 0 else (t_row["path"] if t_row is not None else f"#{tidx}")
        mpts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        vpts = vol_pts_by_t.get(tidx, [])
        for k in range(1, len(mpts)):
            _, v_prev, _ = mpts[k - 1]
            t_cur, v_cur, _ = mpts[k]
            if abs(v_cur - v_prev) < 0.5 or not (st - 0.02 <= t_cur <= en + 0.02):
                continue
            turning_off = v_prev >= 0.5 and v_cur < 0.5
            vol_lin = (
                eval_env_simple(vpts, t_cur, side=("left" if turning_off else "right"))
                if vpts
                else 1.0
            )
            rec = {
                "track_idx": tidx,
                "track": tpath,
                "kind": "MUTEENV",
                "direction": "UNMUTED->MUTED" if turning_off else "MUTED->UNMUTED",
                "abs_s": round(t_cur, 3),
                "song_mmss": fmt_mmss(max(0.0, t_cur - rel_origin_s)),
                "vol_db_at_toggle": -150.0
                if vol_lin <= 1e-6
                else round(20.0 * math.log10(vol_lin), 1),
                "has_volenv": bool(vpts),
                "item_overlapping": any(
                    it["pos_s"] <= t_cur + 0.2 and it["end_s"] >= t_cur - 0.2
                    for it in items_by_track[tidx]
                )
                if items_by_track is not None and tidx in items_by_track
                else True,
            }
            if vpts and vol_lin <= 0.005:
                rec.update(
                    {
                        "fade_ms": _estimate_ramp_ms(vpts, t_cur, turning_off),
                        "status": "CLEAN_FADE_MUTE",
                    }
                )
                clean_pairs.append(rec)
            else:
                rec["status"] = "HARD_UNFADED_MUTE"
                hard_toggles.append(rec)

    for e in byp_envs:
        tidx = e["track_idx"]
        t_row = tmap.get(tidx)
        tpath = "MASTER" if tidx == 0 else (t_row["path"] if t_row is not None else f"#{tidx}")
        bpts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        wpts = wet_pts_by_fx.get(e["fx_id"], []) if e["fx_id"] is not None else []
        vpts = vol_pts_by_t.get(tidx, [])
        for k in range(1, len(bpts)):
            _, v_prev, _ = bpts[k - 1]
            t_cur, v_cur, _ = bpts[k]
            if abs(v_cur - v_prev) < 0.5 or not (st - 0.02 <= t_cur <= en + 0.02):
                continue
            turning_off = v_prev < 0.5 and v_cur >= 0.5
            side = "left" if turning_off else "right"
            if (wpts and eval_env_simple(wpts, t_cur, side=side) <= 0.01) or (
                vpts and eval_env_simple(vpts, t_cur, side=side) <= 0.005
            ):
                clean_pairs.append(
                    {
                        "track_idx": tidx,
                        "track": tpath,
                        "kind": f"FX_BYPASS ({e['param_name']})",
                        "direction": "ACTIVE->BYPASSED" if turning_off else "BYPASSED->ACTIVE",
                        "abs_s": round(t_cur, 3),
                        "song_mmss": fmt_mmss(max(0.0, t_cur - rel_origin_s)),
                        "status": "CLEAN_FADE_BYPASS",
                    }
                )
    return {"clean_fade_mutes": clean_pairs, "hard_mute_toggles": hard_toggles}


__all__ = ["analyze_mute_fade_pairs"]
