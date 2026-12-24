"""Pure-stdlib line/block parsers and folder hierarchy helpers for RppIndex."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from .tokens import lin_to_db, split_rpp_tokens

_PMOD_INT_KEYS = {"LFOSHAPE": "lfo_shape", "AUDIOCTLWT": "audioctl_dir", "CHAN": "audioctl_chan"}
_PMOD_FLOAT_KEYS = {
    "PARAMBASE": "param_base",
    "LFOSPEED": "lfo_speed",
    "LFOWT": "lfo_strength",
    "DBLO": "audioctl_dblo",
    "DBHI": "audioctl_dbhi",
}
_ENV_TAGS = frozenset(
    {
        "MASTERVOLENV2",
        "VOLENV2",
        "VOLENV",
        "PANENV2",
        "WIDTHENV2",
        "MUTEENV",
        "AUXMUTEENV",
        "AUXVOLENV",
        "PARMENV",
    }
)


def read_envelope_points(
    rpp_path: str | Path, byte_start: int, byte_end: int
) -> list[tuple[float, float, int]]:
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
                pts.append(
                    (float(parts[1]), float(parts[2]), int(parts[3]) if len(parts) >= 4 else 0)
                )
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
        "track_idx": track_idx,
        "pos_s": 0.0,
        "len_s": 0.0,
        "muted": 0,
        "vol_db": 0.0,
        "fadein_s": 0.0,
        "fadeout_s": 0.0,
        "byte_start": line_start,
        "byte_end": line_end,
        "active_take": 0,
        "types": [""],
        "files": [""],
        "names": [""],
        "midi_cnt": [0],
        "playrate": [1.0],
        "pres_pitch": [1],
        "pitch_st": [0.0],
        "take_vol_db": [0.0],
        "take_pan": [0.0],
        "sm_pts": [[]],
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
            item["take_pan"][-1], item["take_vol_db"][-1] = (
                float(parts[1]),
                lin_to_db(float(parts[2])),
            )
        elif key == b"PLAYRATE" and len(parts) >= 4:
            item["playrate"][-1], item["pres_pitch"][-1], item["pitch_st"][-1] = (
                float(parts[1]),
                int(parts[2] != b"0"),
                float(parts[3]),
            )
        elif key == b"SM":
            toks, k = [t for t in parts[1:] if t != b"+"], 0
            while k + 1 < len(toks):
                item["sm_pts"][-1].append((float(toks[k]), float(toks[k + 1])))
                k += 2
        elif key == b"NAME":
            name_toks = split_rpp_tokens(s_bytes.decode("utf-8", errors="replace"))
            if len(name_toks) >= 2:
                item["names"][-1] = name_toks[1]
        elif key == b"TAKE":
            for fld, val in (
                ("types", ""),
                ("files", ""),
                ("names", ""),
                ("midi_cnt", 0),
                ("playrate", 1.0),
                ("pres_pitch", 1),
                ("pitch_st", 0.0),
                ("take_vol_db", 0.0),
                ("take_pan", 0.0),
                ("sm_pts", []),
            ):
                item[fld].append(val)
            if b"SEL" in parts:
                item["active_take"] = len(item["types"]) - 1
    except ValueError:
        return


def _finalize_item(item: dict[str, Any], line_end: int) -> tuple[Any, ...]:
    at = item["active_take"] if 0 <= item["active_take"] < len(item["types"]) else 0
    sm_pts, ilen, sm_max = item["sm_pts"][at], item["len_s"], 1.0
    for (p0, s0), (p1, s1) in itertools.pairwise(sm_pts):
        dp, ds = p1 - p0, s1 - s0
        if p1 > 0.0 and p0 < ilen and dp > 0.02 and ds > 1e-4:
            ratio = ds / dp
            sm_max = max(sm_max, ratio if ratio >= 1.0 else (1.0 / ratio))
    return (
        item["track_idx"],
        item["pos_s"],
        item["pos_s"] + ilen,
        ilen,
        item["muted"],
        item["vol_db"],
        item["take_vol_db"][at],
        item["take_pan"][at],
        item["fadein_s"],
        item["fadeout_s"],
        len(item["types"]),
        at,
        item["types"][at],
        item["files"][at],
        item["names"][at],
        item["midi_cnt"][at],
        round(item["playrate"][at], 6),
        item["pres_pitch"][at],
        round(item["pitch_st"][at], 4),
        len(sm_pts),
        round(sm_max, 3),
        item["byte_start"],
        line_end,
    )


def _parse_track_line(
    track: dict[str, Any], track_idx: int, line: str, sends_rows: list[tuple[Any, ...]]
) -> None:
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
            track["width" if key == "WIDTH" else "nchan"] = (
                float(parts[1]) if key == "WIDTH" else int(parts[1])
            )
        elif key == "MUTESOLO":
            track["muted"], track["solo"] = (
                int(parts[1] == "1"),
                (int(parts[2] != "0") if len(parts) >= 3 else track["solo"]),
            )
        elif key in ("MAINSEND", "FX"):
            track["mainsend" if key == "MAINSEND" else "fx_enabled"] = int(parts[1] != "0")
        elif key == "FIXEDLANES":
            track["fixed_lanes"] = 1
        elif key == "AUXRECV" and len(parts) >= 10:
            vlin = float(parts[3])
            sends_rows.append(
                (
                    int(parts[1]) + 1,
                    track_idx,
                    int(parts[2]),
                    vlin,
                    lin_to_db(vlin),
                    float(parts[4]),
                    int(parts[5] == "1"),
                    int(parts[6] == "1"),
                    int(parts[8]),
                    int(parts[9]),
                    parts[10] if len(parts) >= 11 else "",
                )
            )
    except ValueError:
        return


def _build_fx_sql(
    fx_rows: list[dict[str, Any]], tracks_raw: list[dict[str, Any]]
) -> list[tuple[Any, ...]]:
    en = {t["idx"]: t["fx_enabled"] for t in tracks_raw}
    return [
        (
            f["id"],
            f["track_idx"],
            f["slot_idx"],
            f["plugin_type"],
            f["name"],
            f["custom_name"],
            f["js_path"],
            f["fx_guid"],
            f["bypassed"],
            f["offline"],
            f["wet"],
            f["has_wet_env"],
            f["has_bypass_env"],
            int(
                bool(
                    (1 if f["track_idx"] == 0 else en.get(f["track_idx"], 1))
                    and not f["bypassed"]
                    and not f["offline"]
                    and (f["wet"] > 1e-6 or f["has_wet_env"])
                )
            ),
            f["js_sliders"] or "",
            f["fx_comment"] or "",
            f["preset_name"] or "",
            f["byte_start"],
            f["byte_end"],
        )
        for f in fx_rows
    ]


def _compute_folder_rows(tracks_raw: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    stack: list[dict[str, Any]] = []
    out: list[tuple[Any, ...]] = []
    for t in tracks_raw:
        path = " / ".join(
            [p["name"] or f"Track {p['idx']}" for p in stack] + [t["name"] or f"Track {t['idx']}"]
        )
        out.append(
            (
                t["idx"],
                t["guid"],
                t["name"],
                stack[-1]["idx"] if stack else 0,
                len(stack),
                path,
                t["isbus_type"],
                t["isbus_delta"],
                t["vol_lin"],
                t["vol_db"],
                t["pan"],
                t["width"],
                t["muted"],
                t["solo"],
                int(bool(t["muted"] or any(p["muted"] for p in stack))),
                t["mainsend"],
                t["fx_enabled"],
                t["fixed_lanes"],
                t["nchan"],
                t["fxchain_byte_end"],
                t["byte_start"],
                t["byte_end"],
            )
        )
        if t["isbus_type"] == 1:
            stack.append(t)
        elif t["isbus_type"] == 2:
            del stack[max(0, len(stack) - (abs(t["isbus_delta"]) if t["isbus_delta"] < 0 else 1)) :]
    return out


def _parse_project_line(
    line: str,
    meta: dict[str, str],
    regions_open: dict[int, list[Any]],
    regions_rows: list[tuple[Any, ...]],
    markers_rows: list[tuple[Any, ...]],
) -> None:
    if line.startswith(("TEMPO ", "SAMPLERATE ", "PANMODE ", "PANLAW ", "RENDER_")):
        k, _, v = line.partition(" ")
        meta[k.lower()] = v.strip()
    elif line.startswith("MASTER_VOLUME ") and len(line.split()) >= 2:
        try:
            mv = float(line.split()[1])
            meta["master_vol_lin"], meta["master_vol_db"] = (
                str(round(mv, 6)),
                str(lin_to_db(mv)),
            )
        except ValueError:
            return
    elif line.startswith("MARKER "):
        toks = split_rpp_tokens(line)
        if len(toks) >= 5:
            try:
                mnum, mpos, mname, mflags, mcolor = (
                    int(toks[1]),
                    float(toks[2]),
                    toks[3],
                    int(toks[4]),
                    (int(toks[5]) if len(toks) >= 6 else 0),
                )
            except ValueError:
                return
            if mflags & 1:
                if mnum not in regions_open:
                    regions_open[mnum] = [mnum, mname, mpos, None, mcolor]
                else:
                    reg = regions_open.pop(mnum)
                    dur = max(0.0, mpos - reg[2])
                    regions_rows.append(
                        (
                            reg[0],
                            reg[1],
                            reg[2],
                            mpos,
                            dur,
                            reg[4],
                            int(dur >= 45.0 and bool(reg[1].strip())),
                        )
                    )
            else:
                markers_rows.append((mnum, mpos, mname, mcolor))


__all__ = [
    "_ENV_TAGS",
    "_PMOD_FLOAT_KEYS",
    "_PMOD_INT_KEYS",
    "_build_fx_sql",
    "_compute_folder_rows",
    "_finalize_item",
    "_new_item_state",
    "_parse_env_line",
    "_parse_item_line",
    "_parse_pmod_line",
    "_parse_project_line",
    "_parse_track_line",
    "read_envelope_points",
]
