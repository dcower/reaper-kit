"""Streaming single-pass .rpp -> SQLite index builder."""

from __future__ import annotations

import base64
import binascii
import sqlite3
from pathlib import Path
from typing import Any

from .indexer_parsers import (
    _ENV_TAGS,
    _build_fx_sql,
    _compute_folder_rows,
    _finalize_item,
    _new_item_state,
    _parse_env_line,
    _parse_item_line,
    _parse_pmod_line,
    _parse_project_line,
    _parse_track_line,
)
from .schema import CACHE_VERSION, bulk_insert_tables, init_schema
from .tokens import split_rpp_tokens


def build_rpp_index(conn: sqlite3.Connection, rpp_path: Path) -> None:
    """Parse `rpp_path` in a single streaming pass and populate SQLite `conn`."""
    init_schema(conn)
    meta = {
        "rpp_path": str(rpp_path),
        "rpp_size_bytes": str(rpp_path.stat().st_size),
        "cache_version": str(CACHE_VERSION),
    }
    regions_open: dict[int, list[Any]] = {}
    regions_rows: list[tuple[Any, ...]] = []
    markers_rows: list[tuple[Any, ...]] = []
    tempo_rows: list[tuple[Any, ...]] = []
    sends_rows: list[tuple[Any, ...]] = []
    items_rows: list[tuple[Any, ...]] = []
    tracks_raw: list[dict[str, Any]] = []
    fx_rows: list[dict[str, Any]] = []
    env_rows: list[dict[str, Any]] = []
    pmod_rows: list[dict[str, Any]] = []
    stack: list[tuple[str, int]] = []
    cur_track: dict[str, Any] | None = None
    cur_fx: dict[str, Any] | None = None
    cur_item: dict[str, Any] | None = None
    cur_env: dict[str, Any] | None = None
    cur_pmod: dict[str, Any] | None = None
    last_fx_id: int | None = None
    cur_track_idx = fx_id_seq = env_depth = item_source_depth = 0
    in_master_fx = in_fxchain = in_tempo_env = in_fx_comment = in_item_source = False
    cur_ts_num, cur_ts_den, cur_ts_pat, pending_bypass = 4, 4, "", (0, 0)
    fx_comment_b64: list[str] = []
    fx_slot_counter: dict[int, int] = {}

    with open(rpp_path, "rb") as f:
        while True:
            line_start = f.tell()
            raw_line = f.readline()
            if not raw_line:
                break
            line_end, s_bytes = f.tell(), raw_line.lstrip()
            if not s_bytes:
                continue
            b0 = s_bytes[0]

            if cur_fx is not None:
                if b0 == 62:
                    cur_fx["byte_end"] = line_end
                    fx_rows.append(cur_fx)
                    last_fx_id, cur_fx = cur_fx["id"], None
                    if stack:
                        stack.pop()
                elif cur_fx["plugin_type"] == "JS" and cur_fx["js_sliders"] is None:
                    cur_fx["js_sliders"] = s_bytes.decode("utf-8", errors="replace").strip()[:300]
                continue

            if in_fx_comment:
                if b0 == 62:
                    in_fx_comment = False
                    if (
                        fx_comment_b64
                        and last_fx_id is not None
                        and fx_rows
                        and fx_rows[-1]["id"] == last_fx_id
                    ):
                        try:
                            fx_rows[-1]["fx_comment"] = (
                                base64.b64decode("".join(fx_comment_b64))
                                .decode("utf-8", errors="replace")
                                .strip()[:200]
                            )
                        except (binascii.Error, ValueError):
                            fx_rows[-1]["fx_comment"] = ""
                    fx_comment_b64 = []
                    if stack:
                        stack.pop()
                else:
                    fx_comment_b64.append(s_bytes.decode("ascii", errors="ignore").strip())
                continue

            if cur_pmod is not None:
                if b0 == 62:
                    pmod_rows.append(cur_pmod)
                    cur_pmod = None
                    if stack:
                        stack.pop()
                else:
                    _parse_pmod_line(cur_pmod, s_bytes)
                continue

            if cur_env is not None:
                if b0 == 62:
                    if len(stack) == env_depth:
                        cur_env["byte_end"] = line_end
                        if cur_env["point_count"] == 0:
                            cur_env["t_min"] = cur_env["t_max"] = cur_env["v_min"] = cur_env[
                                "v_max"
                            ] = 0.0
                        env_rows.append(cur_env)
                        cur_env = None
                    if stack:
                        stack.pop()
                elif b0 == 60:
                    stack.append(
                        (s_bytes[1:].split(None, 1)[0].decode("ascii", "replace"), line_start)
                    )
                else:
                    _parse_env_line(cur_env, s_bytes)
                continue

            if in_tempo_env:
                if b0 == 80 and s_bytes.startswith(b"PT "):
                    toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace").strip())
                    if len(toks) >= 3:
                        try:
                            packed = int(toks[4]) if len(toks) >= 5 else 0
                            if packed > 0:
                                cur_ts_num, cur_ts_den = (
                                    packed & 0xFFFF,
                                    (packed >> 16) & 0xFFFF,
                                )
                                cur_ts_pat = toks[12] if len(toks) >= 13 else ""
                            tempo_rows.append(
                                (
                                    float(toks[1]),
                                    float(toks[2]),
                                    int(toks[3]) if len(toks) >= 4 else 1,
                                    int(packed > 0),
                                    cur_ts_num,
                                    cur_ts_den,
                                    int(toks[6]) if len(toks) >= 7 else 0,
                                    cur_ts_pat,
                                )
                            )
                        except ValueError:
                            continue
                elif b0 == 62:
                    in_tempo_env = False
                    if stack:
                        stack.pop()
                continue

            if cur_item is not None:
                if in_item_source:
                    if b0 in (69, 101) and s_bytes[1:2] == b" ":
                        cur_item["midi_cnt"][-1] += 1
                    elif b0 == 70 and s_bytes.startswith(b"FILE "):
                        toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace"))
                        if len(toks) >= 2 and not cur_item["files"][-1]:
                            cur_item["files"][-1] = toks[1]
                    elif b0 == 60:
                        tag = s_bytes[1:].split(None, 1)[0].decode("ascii", "replace")
                        stack.append((tag, line_start))
                        if tag == "SOURCE":
                            toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace"))
                            if len(toks) >= 2 and toks[1] != "SECTION":
                                cur_item["types"][-1] = toks[1]
                    elif b0 == 62:
                        in_item_source = len(stack) != item_source_depth
                        if stack:
                            stack.pop()
                elif b0 == 60:
                    tag = s_bytes[1:].split(None, 1)[0].decode("ascii", "replace")
                    stack.append((tag, line_start))
                    if tag == "SOURCE":
                        in_item_source, item_source_depth = True, len(stack)
                        toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace"))
                        cur_item["types"][-1] = toks[1] if len(toks) >= 2 else "UNKNOWN"
                elif b0 == 62:
                    if stack and stack[-1][0] == "ITEM":
                        items_rows.append(_finalize_item(cur_item, line_end))
                        cur_item = None
                    if stack:
                        stack.pop()
                else:
                    _parse_item_line(cur_item, s_bytes)
                continue

            line = s_bytes.decode("utf-8", errors="replace").strip()
            if b0 == 60:
                toks = split_rpp_tokens(line)
                tag = toks[0][1:]
                stack.append((tag, line_start))
                if tag == "MASTERFXLIST":
                    in_master_fx, cur_track_idx, last_fx_id, pending_bypass = (
                        True,
                        0,
                        None,
                        (0, 0),
                    )
                elif tag == "TEMPOENVEX":
                    in_tempo_env = True
                elif tag == "TRACK":
                    in_master_fx, in_fxchain, cur_track_idx = False, False, len(tracks_raw) + 1
                    cur_track = {
                        "idx": cur_track_idx,
                        "guid": toks[1] if len(toks) >= 2 else "",
                        "name": "",
                        "isbus_type": 0,
                        "isbus_delta": 0,
                        "vol_lin": 1.0,
                        "vol_db": 0.0,
                        "pan": 0.0,
                        "width": 1.0,
                        "muted": 0,
                        "solo": 0,
                        "mainsend": 1,
                        "fx_enabled": 1,
                        "fixed_lanes": 0,
                        "nchan": 2,
                        "fxchain_byte_end": 0,
                        "byte_start": line_start,
                        "byte_end": line_end,
                    }
                    tracks_raw.append(cur_track)
                elif tag == "FXCHAIN":
                    in_fxchain, last_fx_id, pending_bypass = True, None, (0, 0)
                elif tag in ("VST", "AU", "JS", "CLAP") and (in_master_fx or in_fxchain):
                    fx_id_seq += 1
                    slot = fx_slot_counter.get(cur_track_idx, 0)
                    fx_slot_counter[cur_track_idx] = slot + 1
                    name = toks[1] if len(toks) >= 2 else ""
                    custom_name = (
                        (toks[2] if len(toks) >= 3 else "")
                        if tag == "JS"
                        else (toks[3] if len(toks) >= 4 else "")
                        if tag == "AU"
                        else (toks[4] if len(toks) >= 5 else "")
                    )
                    byp, off = pending_bypass
                    pending_bypass = (0, 0)
                    cur_fx = {
                        "id": fx_id_seq,
                        "track_idx": cur_track_idx,
                        "slot_idx": slot,
                        "plugin_type": "VST3"
                        if (tag == "VST" and name.startswith("VST3"))
                        else tag,
                        "name": name,
                        "custom_name": custom_name,
                        "js_path": name if tag == "JS" else "",
                        "fx_guid": "",
                        "bypassed": byp,
                        "offline": off,
                        "wet": 1.0,
                        "has_wet_env": 0,
                        "has_bypass_env": 0,
                        "js_sliders": None,
                        "fx_comment": "",
                        "preset_name": "",
                        "byte_start": line_start,
                        "byte_end": line_end,
                    }
                elif tag == "COMMENT" and (in_master_fx or in_fxchain):
                    in_fx_comment, fx_comment_b64 = True, []
                elif tag == "PROGRAMENV" and (in_master_fx or in_fxchain):
                    cur_pmod = {
                        "track_idx": cur_track_idx
                        if (cur_track is not None or in_master_fx)
                        else 0,
                        "fx_id": last_fx_id,
                        "param_idx": toks[1] if len(toks) >= 2 else "",
                        "param_name": toks[3]
                        if len(toks) >= 4
                        else (toks[-1] if len(toks) >= 2 else ""),
                        "param_base": 0.0,
                        "lfo_enabled": 0,
                        "lfo_shape": 0,
                        "lfo_speed": 0.0,
                        "lfo_strength": 0.0,
                        "audioctl_enabled": 0,
                        "audioctl_dir": 1,
                        "audioctl_chan": 0,
                        "audioctl_att_ms": 0.0,
                        "audioctl_rel_ms": 0.0,
                        "audioctl_dblo": -60.0,
                        "audioctl_dbhi": 0.0,
                    }
                elif tag == "ITEM" and cur_track is not None:
                    cur_item, in_item_source = (
                        _new_item_state(cur_track_idx, line_start, line_end),
                        False,
                    )
                elif tag in _ENV_TAGS:
                    env_depth, pidx = (
                        len(stack),
                        (toks[1] if tag == "PARMENV" and len(toks) >= 2 else ""),
                    )
                    pname = (
                        "Master Volume"
                        if tag == "MASTERVOLENV2"
                        else (toks[5] if len(toks) >= 6 else (toks[-1] if len(toks) >= 2 else tag))
                        if tag == "PARMENV"
                        else tag
                    )
                    fx_owner: int | None = (
                        last_fx_id if (tag == "PARMENV" and (in_master_fx or in_fxchain)) else None
                    )
                    if fx_owner is not None and pidx and fx_rows and fx_rows[-1]["id"] == fx_owner:
                        fx_rows[-1]["has_wet_env"] = int(
                            bool(
                                fx_rows[-1]["has_wet_env"]
                                or pidx.endswith(":wet")
                                or "wet" in pname.lower()
                            )
                        )
                        fx_rows[-1]["has_bypass_env"] = int(
                            bool(
                                fx_rows[-1]["has_bypass_env"]
                                or pidx.endswith(":bypass")
                                or "bypass" in pname.lower()
                            )
                        )
                    cur_env = {
                        "track_idx": cur_track_idx
                        if (cur_track is not None or in_master_fx)
                        else 0,
                        "fx_id": fx_owner,
                        "env_type": tag,
                        "param_idx": pidx,
                        "param_name": pname,
                        "active": 1,
                        "point_count": 0,
                        "t_min": 1e18,
                        "t_max": -1e18,
                        "v_min": 1e18,
                        "v_max": -1e18,
                        "byte_start": line_start,
                        "byte_end": line_end,
                    }
            elif b0 == 62 and stack:
                closed_tag, _ = stack.pop()
                if closed_tag == "MASTERFXLIST":
                    in_master_fx, meta["master_fx_byte_end"] = False, str(line_start)
                elif closed_tag == "FXCHAIN":
                    in_fxchain = False
                    if cur_track is not None:
                        cur_track["fxchain_byte_end"] = line_start
                elif closed_tag == "TRACK" and cur_track is not None:
                    cur_track["byte_end"], cur_track = line_end, None
            elif in_master_fx or in_fxchain:
                parts = line.split()
                if parts[0] == "BYPASS":
                    pending_bypass = (
                        int(parts[1] == "1") if len(parts) >= 2 else 0,
                        int(parts[2] == "1") if len(parts) >= 3 else 0,
                    )
                elif last_fx_id is not None and fx_rows and fx_rows[-1]["id"] == last_fx_id:
                    if parts[0] == "WET" and len(parts) >= 2:
                        try:
                            fx_rows[-1]["wet"] = float(parts[1])
                        except ValueError:
                            continue
                    elif parts[0] == "FXID" and len(parts) >= 2:
                        fx_rows[-1]["fx_guid"] = parts[1]
                    elif parts[0] == "PRESETNAME":
                        toks = split_rpp_tokens(line)
                        if len(toks) >= 2:
                            fx_rows[-1]["preset_name"] = toks[1]
            elif cur_track is not None:
                _parse_track_line(cur_track, cur_track_idx, line, sends_rows)
            else:
                _parse_project_line(line, meta, regions_open, regions_rows, markers_rows)

    bulk_insert_tables(
        conn,
        {
            "meta": list(meta.items()),
            "regions": regions_rows,
            "markers": markers_rows,
            "tempo_pts": tempo_rows,
            "tracks": _compute_folder_rows(tracks_raw),
            "sends": sends_rows,
            "items": items_rows,
            "fx": _build_fx_sql(fx_rows, tracks_raw),
            "envelopes": [
                (
                    e["track_idx"],
                    e["fx_id"],
                    e["env_type"],
                    e["param_idx"],
                    e["param_name"],
                    e["active"],
                    e["point_count"],
                    e["t_min"],
                    e["t_max"],
                    e["v_min"],
                    e["v_max"],
                    e["byte_start"],
                    e["byte_end"],
                )
                for e in env_rows
            ],
            "param_mods": [
                (
                    p["track_idx"],
                    p["fx_id"],
                    p["param_idx"],
                    p["param_name"],
                    p["param_base"],
                    p["lfo_enabled"],
                    p["lfo_shape"],
                    p["lfo_speed"],
                    p["lfo_strength"],
                    p["audioctl_enabled"],
                    p["audioctl_dir"],
                    p["audioctl_chan"],
                    p["audioctl_att_ms"],
                    p["audioctl_rel_ms"],
                    p["audioctl_dblo"],
                    p["audioctl_dbhi"],
                )
                for p in pmod_rows
            ],
        },
    )


__all__ = ["build_rpp_index"]
