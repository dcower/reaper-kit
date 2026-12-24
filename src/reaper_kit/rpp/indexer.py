"""Streaming single-pass byte-offset SQLite indexer for REAPER (.rpp) project files."""

from __future__ import annotations

import base64
import binascii
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .schema import (
    CACHE_VERSION,
    bulk_insert_tables,
    compute_cache_db_path,
    init_schema,
    open_index_connection,
    resolve_cache_dir,
)
from .tokens import lin_to_db, split_rpp_tokens

_PMOD_INT_KEYS = {"LFOSHAPE": "lfo_shape", "AUDIOCTLWT": "audioctl_dir", "CHAN": "audioctl_chan"}
_PMOD_FLOAT_KEYS = {"PARAMBASE": "param_base", "LFOSPEED": "lfo_speed", "LFOWT": "lfo_strength", "DBLO": "audioctl_dblo", "DBHI": "audioctl_dbhi"}
_ENV_TAGS = frozenset({"MASTERVOLENV2", "VOLENV2", "VOLENV", "PANENV2", "WIDTHENV2", "MUTEENV", "AUXMUTEENV", "AUXVOLENV", "PARMENV"})


def read_envelope_points(rpp_path: str | Path, byte_start: int, byte_end: int) -> list[tuple[float, float, int]]:
    """Read exact `(time_s, value, shape)` automation points from an envelope's byte span."""
    if byte_end <= byte_start:
        return []
    with open(rpp_path, "rb") as f:
        f.seek(int(byte_start))
        chunk = f.read(int(byte_end) - int(byte_start)).decode("latin-1", errors="ignore")
    pts: list[tuple[float, float, int]] = []
    for ln in chunk.splitlines():
        parts = ln.split()
        if len(parts) >= 3 and parts[0] == "PT":
            try:
                pts.append((float(parts[1]), float(parts[2]), int(parts[3]) if len(parts) >= 4 else 0))
            except ValueError:
                continue
    return pts


def _parse_pmod_line(pmod: dict[str, Any], s_bytes: bytes) -> None:
    parts = s_bytes.decode("utf-8", errors="replace").strip().split()
    if len(parts) < 2:
        return
    k = parts[0]
    try:
        if k in ("LFO", "AUDIOCTL"):
            pmod["lfo_enabled" if k == "LFO" else "audioctl_enabled"] = int(parts[1] != "0")
        elif k == "AUDIOCTLWT" and len(parts) >= 3:
            pmod["audioctl_dir"] = int(parts[2])
        elif k == "RMS" and len(parts) >= 3:
            pmod["audioctl_att_ms"], pmod["audioctl_rel_ms"] = float(parts[1]), float(parts[2])
        elif k in _PMOD_INT_KEYS:
            pmod[_PMOD_INT_KEYS[k]] = int(parts[1])
        elif k in _PMOD_FLOAT_KEYS:
            pmod[_PMOD_FLOAT_KEYS[k]] = float(parts[1])
    except ValueError:
        return


def _parse_env_line(env: dict[str, Any], s_bytes: bytes) -> None:
    parts = s_bytes.split()
    if len(parts) >= 3 and parts[0] == b"PT":
        try:
            t, v = float(parts[1]), float(parts[2])
        except ValueError:
            return
        env["point_count"] += 1
        env["t_min"], env["t_max"] = min(env["t_min"], t), max(env["t_max"], t)
        env["v_min"], env["v_max"] = min(env["v_min"], v), max(env["v_max"], v)
    elif len(parts) >= 2 and parts[0] == b"ACT":
        env["active"] = int(parts[1] == b"1")


def _new_item_state(track_idx: int, line_start: int, line_end: int) -> dict[str, Any]:
    return {
        "track_idx": track_idx, "pos_s": 0.0, "len_s": 0.0, "muted": 0, "vol_db": 0.0,
        "fadein_s": 0.0, "fadeout_s": 0.0, "byte_start": line_start, "byte_end": line_end,
        "active_take": 0, "types": [""], "files": [""], "names": [""], "midi_cnt": [0],
        "playrate": [1.0], "pres_pitch": [1], "pitch_st": [0.0], "take_vol_db": [0.0], "take_pan": [0.0], "sm_pts": [[]],
    }


def _parse_item_line(item: dict[str, Any], s_bytes: bytes) -> None:
    parts = s_bytes.split()
    if not parts:
        return
    key = parts[0]
    try:
        if key in (b"POSITION", b"LENGTH") and len(parts) >= 2:
            item["pos_s" if key == b"POSITION" else "len_s"] = float(parts[1])
        elif key == b"MUTE" and len(parts) >= 2:
            item["muted"] = int(parts[1] == b"1")
        elif key == b"VOLPAN" and len(parts) >= 2:
            item["vol_db"] = lin_to_db(float(parts[1]))
        elif key in (b"FADEIN", b"FADEOUT") and len(parts) >= 3:
            item["fadein_s" if key == b"FADEIN" else "fadeout_s"] = float(parts[2])
        elif key == b"TAKEVOLPAN" and len(parts) >= 3:
            item["take_pan"][-1], item["take_vol_db"][-1] = float(parts[1]), lin_to_db(float(parts[2]))
        elif key == b"PLAYRATE" and len(parts) >= 4:
            item["playrate"][-1], item["pres_pitch"][-1], item["pitch_st"][-1] = float(parts[1]), int(parts[2] != b"0"), float(parts[3])
        elif key == b"SM":
            toks, k = [t for t in parts[1:] if t != b"+"], 0
            while k + 1 < len(toks):
                item["sm_pts"][-1].append((float(toks[k]), float(toks[k + 1])))
                k += 2
        elif key == b"NAME":
            toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace"))
            if len(toks) >= 2:
                item["names"][-1] = toks[1]
        elif key == b"TAKE":
            for fld, val in (("types", ""), ("files", ""), ("names", ""), ("midi_cnt", 0), ("playrate", 1.0), ("pres_pitch", 1), ("pitch_st", 0.0), ("take_vol_db", 0.0), ("take_pan", 0.0), ("sm_pts", [])):
                item[fld].append(val)
            if b"SEL" in parts:
                item["active_take"] = len(item["types"]) - 1
    except ValueError:
        return


def _finalize_item(item: dict[str, Any], line_end: int) -> tuple[Any, ...]:
    at = item["active_take"] if 0 <= item["active_take"] < len(item["types"]) else 0
    sm_pts, ilen, sm_max = item["sm_pts"][at], item["len_s"], 1.0
    for (p0, s0), (p1, s1) in zip(sm_pts, sm_pts[1:]):
        dp, ds = p1 - p0, s1 - s0
        if p1 > 0.0 and p0 < ilen and dp > 0.02 and ds > 1e-4:
            ratio = ds / dp
            sm_max = max(sm_max, ratio if ratio >= 1.0 else (1.0 / ratio))
    return (
        item["track_idx"], item["pos_s"], item["pos_s"] + ilen, ilen, item["muted"],
        item["vol_db"], item["take_vol_db"][at], item["take_pan"][at], item["fadein_s"], item["fadeout_s"],
        len(item["types"]), at, item["types"][at], item["files"][at], item["names"][at], item["midi_cnt"][at],
        round(item["playrate"][at], 6), item["pres_pitch"][at], round(item["pitch_st"][at], 4),
        len(sm_pts), round(sm_max, 3), item["byte_start"], line_end,
    )


def _parse_track_line(track: dict[str, Any], track_idx: int, line: str, sends_rows: list[tuple[Any, ...]]) -> None:
    if line.startswith("NAME ") and not track["name"]:
        toks = split_rpp_tokens(line)
        track["name"] = toks[1] if len(toks) >= 2 else ""
        return
    parts = line.split()
    if len(parts) < 2:
        return
    key = parts[0]
    try:
        if key == "ISBUS" and len(parts) >= 3:
            track["isbus_type"], track["isbus_delta"] = int(parts[1]), int(parts[2])
        elif key == "VOLPAN":
            vl = float(parts[1])
            track["vol_lin"], track["vol_db"] = vl, lin_to_db(vl)
            if len(parts) >= 3:
                track["pan"] = float(parts[2])
        elif key in ("WIDTH", "NCHAN"):
            track["width" if key == "WIDTH" else "nchan"] = float(parts[1]) if key == "WIDTH" else int(parts[1])
        elif key == "MUTESOLO":
            track["muted"], track["solo"] = int(parts[1] == "1"), (int(parts[2] != "0") if len(parts) >= 3 else track["solo"])
        elif key in ("MAINSEND", "FX"):
            track["mainsend" if key == "MAINSEND" else "fx_enabled"] = int(parts[1] != "0")
        elif key == "FIXEDLANES":
            track["fixed_lanes"] = 1
        elif key == "AUXRECV" and len(parts) >= 10:
            vlin = float(parts[3])
            sends_rows.append((int(parts[1]) + 1, track_idx, int(parts[2]), vlin, lin_to_db(vlin), float(parts[4]), int(parts[5] == "1"), int(parts[6] == "1"), int(parts[8]), int(parts[9]), parts[10] if len(parts) >= 11 else ""))
    except ValueError:
        return


def _build_fx_sql(fx_rows: list[dict[str, Any]], tracks_raw: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    en = {t["idx"]: t["fx_enabled"] for t in tracks_raw}
    return [(f["id"], f["track_idx"], f["slot_idx"], f["plugin_type"], f["name"], f["custom_name"], f["js_path"], f["fx_guid"], f["bypassed"], f["offline"], f["wet"], f["has_wet_env"], f["has_bypass_env"], int(bool((1 if f["track_idx"] == 0 else en.get(f["track_idx"], 1)) and not f["bypassed"] and not f["offline"] and (f["wet"] > 1e-6 or f["has_wet_env"]))), f["js_sliders"] or "", f["fx_comment"] or "", f["preset_name"] or "", f["byte_start"], f["byte_end"]) for f in fx_rows]


class RppIndex:
    """Fast SQLite-backed query interface to a single REAPER `.rpp` project file."""

    def __init__(self, rpp_path: str | Path, cache_dir: str | Path | None = None, rebuild: bool = False):
        self.rpp_path = Path(rpp_path).expanduser().resolve()
        if not self.rpp_path.exists():
            raise FileNotFoundError(f"RPP file not found: {self.rpp_path}")
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = compute_cache_db_path(self.rpp_path, self.cache_dir, version=CACHE_VERSION)
        self.build_seconds = 0.0
        self.cache_hit = False
        if self.db_path.exists() and not rebuild:
            self.conn, self.cache_hit = open_index_connection(self.db_path), True
        else:
            if self.db_path.exists():
                self.db_path.unlink()
            t0 = time.perf_counter()
            self.conn = open_index_connection(self.db_path)
            self._build_index()
            self.build_seconds = round(time.perf_counter() - t0, 3)

    def close(self) -> None: self.conn.close()
    def __enter__(self) -> "RppIndex": return self
    def __exit__(self, *args: Any) -> None: self.close()

    def _build_index(self) -> None:
        init_schema(self.conn)
        meta = {"rpp_path": str(self.rpp_path), "rpp_size_bytes": str(self.rpp_path.stat().st_size), "cache_version": str(CACHE_VERSION)}
        regions_open: dict[int, list[Any]] = {}
        regions_rows, markers_rows, tempo_rows, sends_rows, items_rows = [], [], [], [], []
        tracks_raw, fx_rows, env_rows, pmod_rows = [], [], [], []
        stack: list[tuple[str, int]] = []
        cur_track = cur_fx = cur_item = cur_env = cur_pmod = last_fx_id = None
        cur_track_idx = fx_id_seq = env_depth = item_source_depth = 0
        in_master_fx = in_fxchain = in_tempo_env = in_fx_comment = in_item_source = False
        cur_ts_num, cur_ts_den, cur_ts_pat, pending_bypass = 4, 4, "", (0, 0)
        fx_comment_b64: list[str] = []
        fx_slot_counter: dict[int, int] = {}

        with open(self.rpp_path, "rb") as f:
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
                        if fx_comment_b64 and last_fx_id is not None and fx_rows and fx_rows[-1]["id"] == last_fx_id:
                            try:
                                fx_rows[-1]["fx_comment"] = base64.b64decode("".join(fx_comment_b64)).decode("utf-8", errors="replace").strip()[:200]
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
                                cur_env["t_min"] = cur_env["t_max"] = cur_env["v_min"] = cur_env["v_max"] = 0.0
                            env_rows.append(cur_env)
                            cur_env = None
                        if stack:
                            stack.pop()
                    elif b0 == 60:
                        stack.append((s_bytes[1:].split(None, 1)[0].decode("ascii", "replace"), line_start))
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
                                    cur_ts_num, cur_ts_den = packed & 0xFFFF, (packed >> 16) & 0xFFFF
                                    cur_ts_pat = toks[12] if len(toks) >= 13 else ""
                                tempo_rows.append((float(toks[1]), float(toks[2]), int(toks[3]) if len(toks) >= 4 else 1, int(packed > 0), cur_ts_num, cur_ts_den, int(toks[6]) if len(toks) >= 7 else 0, cur_ts_pat))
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
                        in_master_fx, cur_track_idx, last_fx_id, pending_bypass = True, 0, None, (0, 0)
                    elif tag == "TEMPOENVEX":
                        in_tempo_env = True
                    elif tag == "TRACK":
                        in_master_fx, in_fxchain, cur_track_idx = False, False, len(tracks_raw) + 1
                        cur_track = {"idx": cur_track_idx, "guid": toks[1] if len(toks) >= 2 else "", "name": "", "isbus_type": 0, "isbus_delta": 0, "vol_lin": 1.0, "vol_db": 0.0, "pan": 0.0, "width": 1.0, "muted": 0, "solo": 0, "mainsend": 1, "fx_enabled": 1, "fixed_lanes": 0, "nchan": 2, "fxchain_byte_end": 0, "byte_start": line_start, "byte_end": line_end}
                        tracks_raw.append(cur_track)
                    elif tag == "FXCHAIN":
                        in_fxchain, last_fx_id, pending_bypass = True, None, (0, 0)
                    elif tag in ("VST", "AU", "JS", "CLAP") and (in_master_fx or in_fxchain):
                        fx_id_seq += 1
                        slot = fx_slot_counter.get(cur_track_idx, 0)
                        fx_slot_counter[cur_track_idx] = slot + 1
                        name = toks[1] if len(toks) >= 2 else ""
                        custom_name = (toks[2] if len(toks) >= 3 else "") if tag == "JS" else (toks[3] if len(toks) >= 4 else "") if tag == "AU" else (toks[4] if len(toks) >= 5 else "")
                        byp, off = pending_bypass
                        pending_bypass = (0, 0)
                        cur_fx = {"id": fx_id_seq, "track_idx": cur_track_idx, "slot_idx": slot, "plugin_type": "VST3" if (tag == "VST" and name.startswith("VST3")) else tag, "name": name, "custom_name": custom_name, "js_path": name if tag == "JS" else "", "fx_guid": "", "bypassed": byp, "offline": off, "wet": 1.0, "has_wet_env": 0, "has_bypass_env": 0, "js_sliders": None, "fx_comment": "", "preset_name": "", "byte_start": line_start, "byte_end": line_end}
                    elif tag == "COMMENT" and (in_master_fx or in_fxchain):
                        in_fx_comment, fx_comment_b64 = True, []
                    elif tag == "PROGRAMENV" and (in_master_fx or in_fxchain):
                        cur_pmod = {"track_idx": cur_track_idx if (cur_track is not None or in_master_fx) else 0, "fx_id": last_fx_id, "param_idx": toks[1] if len(toks) >= 2 else "", "param_name": toks[3] if len(toks) >= 4 else (toks[-1] if len(toks) >= 2 else ""), "param_base": 0.0, "lfo_enabled": 0, "lfo_shape": 0, "lfo_speed": 0.0, "lfo_strength": 0.0, "audioctl_enabled": 0, "audioctl_dir": 1, "audioctl_chan": 0, "audioctl_att_ms": 0.0, "audioctl_rel_ms": 0.0, "audioctl_dblo": -60.0, "audioctl_dbhi": 0.0}
                    elif tag == "ITEM" and cur_track is not None:
                        cur_item, in_item_source = _new_item_state(cur_track_idx, line_start, line_end), False
                    elif tag in _ENV_TAGS:
                        env_depth, pidx = len(stack), (toks[1] if tag == "PARMENV" and len(toks) >= 2 else "")
                        pname = "Master Volume" if tag == "MASTERVOLENV2" else (toks[5] if len(toks) >= 6 else (toks[-1] if len(toks) >= 2 else tag)) if tag == "PARMENV" else tag
                        fx_owner = last_fx_id if (tag == "PARMENV" and (in_master_fx or in_fxchain)) else None
                        if fx_owner is not None and pidx and fx_rows and fx_rows[-1]["id"] == fx_owner:
                            fx_rows[-1]["has_wet_env"] = int(bool(fx_rows[-1]["has_wet_env"] or pidx.endswith(":wet") or "wet" in pname.lower()))
                            fx_rows[-1]["has_bypass_env"] = int(bool(fx_rows[-1]["has_bypass_env"] or pidx.endswith(":bypass") or "bypass" in pname.lower()))
                        cur_env = {"track_idx": cur_track_idx if (cur_track is not None or in_master_fx) else 0, "fx_id": fx_owner, "env_type": tag, "param_idx": pidx, "param_name": pname, "active": 1, "point_count": 0, "t_min": 1e18, "t_max": -1e18, "v_min": 1e18, "v_max": -1e18, "byte_start": line_start, "byte_end": line_end}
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
                        pending_bypass = (int(parts[1] == "1") if len(parts) >= 2 else 0, int(parts[2] == "1") if len(parts) >= 3 else 0)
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
                    self._parse_project_line(line, meta, regions_open, regions_rows, markers_rows)

        bulk_insert_tables(self.conn, {
            "meta": list(meta.items()), "regions": regions_rows, "markers": markers_rows, "tempo_pts": tempo_rows,
            "tracks": _compute_folder_rows(tracks_raw), "sends": sends_rows, "items": items_rows, "fx": _build_fx_sql(fx_rows, tracks_raw),
            "envelopes": [(e["track_idx"], e["fx_id"], e["env_type"], e["param_idx"], e["param_name"], e["active"], e["point_count"], e["t_min"], e["t_max"], e["v_min"], e["v_max"], e["byte_start"], e["byte_end"]) for e in env_rows],
            "param_mods": [(p["track_idx"], p["fx_id"], p["param_idx"], p["param_name"], p["param_base"], p["lfo_enabled"], p["lfo_shape"], p["lfo_speed"], p["lfo_strength"], p["audioctl_enabled"], p["audioctl_dir"], p["audioctl_chan"], p["audioctl_att_ms"], p["audioctl_rel_ms"], p["audioctl_dblo"], p["audioctl_dbhi"]) for p in pmod_rows],
        })

    @staticmethod
    def _parse_project_line(line: str, meta: dict[str, str], regions_open: dict[int, list[Any]], regions_rows: list[tuple[Any, ...]], markers_rows: list[tuple[Any, ...]]) -> None:
        if line.startswith(("TEMPO ", "SAMPLERATE ", "PANMODE ", "PANLAW ", "RENDER_")):
            k, _, v = line.partition(" ")
            meta[k.lower()] = v.strip()
        elif line.startswith("MASTER_VOLUME ") and len(line.split()) >= 2:
            try:
                mv = float(line.split()[1])
                meta["master_vol_lin"], meta["master_vol_db"] = str(round(mv, 6)), str(lin_to_db(mv))
            except ValueError:
                return
        elif line.startswith("MARKER "):
            toks = split_rpp_tokens(line)
            if len(toks) >= 5:
                try:
                    mnum, mpos, mname, mflags, mcolor = int(toks[1]), float(toks[2]), toks[3], int(toks[4]), (int(toks[5]) if len(toks) >= 6 else 0)
                except ValueError:
                    return
                if mflags & 1:
                    if mnum not in regions_open:
                        regions_open[mnum] = [mnum, mname, mpos, None, mcolor]
                    else:
                        reg = regions_open.pop(mnum)
                        dur = max(0.0, mpos - reg[2])
                        regions_rows.append((reg[0], reg[1], reg[2], mpos, dur, reg[4], int(dur >= 45.0 and bool(reg[1].strip()))))
                else:
                    markers_rows.append((mnum, mpos, mname, mcolor))

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]: return [dict(r) for r in self.conn.execute(sql, tuple(params))]
    def get_meta(self) -> dict[str, str]: return {r["key"]: r["value"] for r in self.conn.execute("SELECT key, value FROM meta")}
    def get_regions(self, songs_only: bool = False) -> list[dict[str, Any]]: return self._query("SELECT * FROM regions WHERE is_song = 1 ORDER BY start_s" if songs_only else "SELECT * FROM regions ORDER BY start_s")

    def find_song(self, query: str) -> dict[str, Any]:
        """Resolve a song/region by case-insensitive name substring or `R<num>`."""
        q_clean = query.strip()
        if re.match(r"^R\d+$", q_clean, re.I):
            row = self.conn.execute("SELECT * FROM regions WHERE region_num = ?", (int(q_clean[1:]),)).fetchone()
            if row:
                return dict(row)
        rows, ql = self.get_regions(songs_only=False), q_clean.lower()
        exact = [r for r in rows if r["name"].lower() == ql]
        if exact:
            return exact[0]
        partial = [r for r in rows if ql in r["name"].lower()]
        if partial:
            return sorted(partial, key=lambda r: -r["duration_s"])[0]
        raise KeyError(f"Song/region {query!r} not found. Available songs: {', '.join(r['name'] for r in self.get_regions(songs_only=True))}")

    def get_tracks(self) -> list[dict[str, Any]]: return self._query("SELECT * FROM tracks ORDER BY idx")
    def get_track_map(self) -> dict[int, dict[str, Any]]: return {r["idx"]: r for r in self.get_tracks()}
    def get_fx(self, track_idx: int | None = None, active_only: bool = False) -> list[dict[str, Any]]:
        clauses = (["track_idx = ?"] if track_idx is not None else []) + (["is_active = 1"] if active_only else [])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._query(f"SELECT * FROM fx {where} ORDER BY track_idx, slot_idx", [track_idx] if track_idx is not None else [])
    def get_sends(self) -> list[dict[str, Any]]: return self._query("SELECT * FROM sends ORDER BY src_idx, dst_idx")
    def get_markers_in_range(self, start_s: float, end_s: float) -> list[dict[str, Any]]: return self._query("SELECT * FROM markers WHERE pos_s >= ? AND pos_s <= ? ORDER BY pos_s", (start_s - 0.5, end_s + 0.5))
    def get_tempo_points(self, start_s: float | None = None, end_s: float | None = None) -> list[dict[str, Any]]: return self._query("SELECT * FROM tempo_pts ORDER BY pos_s") if start_s is None else self._query("SELECT * FROM tempo_pts WHERE pos_s >= ? AND pos_s <= ? ORDER BY pos_s", (start_s, end_s))
    def get_items_in_range(self, start_s: float, end_s: float, unmuted_only: bool = True) -> list[dict[str, Any]]: return self._query(f"SELECT * FROM items WHERE end_s > ? AND pos_s < ? {'AND muted = 0' if unmuted_only else ''} ORDER BY track_idx, pos_s", (start_s, end_s))
    def get_envelopes_in_range(self, start_s: float, end_s: float) -> list[dict[str, Any]]: return self._query("SELECT * FROM envelopes WHERE active = 1 AND point_count > 0 AND t_max >= ? AND t_min <= ? ORDER BY track_idx, env_type", (start_s, end_s))
    def get_all_envelopes(self, active_only: bool = True) -> list[dict[str, Any]]: return self._query(f"SELECT * FROM envelopes {'WHERE active = 1 AND point_count > 0' if active_only else ''} ORDER BY track_idx, env_type")

    def get_envelopes_for_tracks(self, track_idxs: Iterable[int], active_only: bool = True) -> list[dict[str, Any]]:
        tlist = sorted(set(track_idxs))
        if not tlist:
            return []
        return self._query(f"SELECT * FROM envelopes WHERE track_idx IN ({','.join('?' for _ in tlist)}) {'AND active = 1 AND point_count > 0' if active_only else ''} ORDER BY track_idx, env_type", tlist)

    def get_param_mods(self, track_idxs: Iterable[int] | None = None) -> list[dict[str, Any]]:
        if track_idxs is None:
            return self._query("SELECT * FROM param_mods ORDER BY track_idx, fx_id")
        tlist = sorted(set(track_idxs))
        return [] if not tlist else self._query(f"SELECT * FROM param_mods WHERE track_idx IN ({','.join('?' for _ in tlist)}) ORDER BY track_idx, fx_id", tlist)


def _compute_folder_rows(tracks_raw: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    stack, out = [], []
    for t in tracks_raw:
        path = " / ".join([p["name"] or f"Track {p['idx']}" for p in stack] + [t["name"] or f"Track {t['idx']}"])
        out.append((t["idx"], t["guid"], t["name"], stack[-1]["idx"] if stack else 0, len(stack), path, t["isbus_type"], t["isbus_delta"], t["vol_lin"], t["vol_db"], t["pan"], t["width"], t["muted"], t["solo"], int(bool(t["muted"] or any(p["muted"] for p in stack))), t["mainsend"], t["fx_enabled"], t["fixed_lanes"], t["nchan"], t["fxchain_byte_end"], t["byte_start"], t["byte_end"]))
        if t["isbus_type"] == 1:
            stack.append(t)
        elif t["isbus_type"] == 2:
            del stack[max(0, len(stack) - (abs(t["isbus_delta"]) if t["isbus_delta"] < 0 else 1)) :]
    return out


__all__ = ["CACHE_VERSION", "RppIndex", "read_envelope_points"]
