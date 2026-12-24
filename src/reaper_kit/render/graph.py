"""Mutable, deep-copyable mix graph IR loaded from any REAPER .rpp project."""

from __future__ import annotations

import copy
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reaper_kit.rpp.decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk
from reaper_kit.rpp.indexer import RppIndex, read_envelope_points
from reaper_kit.rpp.schema import EnvelopeDict, FxDict
from reaper_kit.rpp.tokens import read_fx_b64_blocks, read_fx_b64_concat

from .jsfx_host import parse_js_sliders

_EQ_TYPE_MAP = {
    "ls": "LowShelf",
    "lowshelf": "LowShelf",
    "low_shelf": "LowShelf",
    "hs": "HighShelf",
    "highshelf": "HighShelf",
    "high_shelf": "HighShelf",
    "lpf": "LPF",
    "lowpass": "LPF",
    "hpf": "HPF",
    "highpass": "HPF",
    "notch": "Notch",
    "bandpass": "BandPass",
    "band": "Band",
    "bell": "Band",
    "peak": "Band",
}


def _vst_state_size(rpp_path: Path, byte_start: int, byte_end: int) -> int | None:
    """State-chunk size declared in a `<VST ...>` header (13th little-endian int32), or None."""
    blocks = read_fx_b64_blocks(rpp_path, byte_start, byte_end, max_bytes=4096)
    if not blocks or len(blocks[0]) < 52:
        return None
    return int(struct.unpack_from("<i", blocks[0], 48)[0])


def _decode_reaeq_gain(rpp_path: Path, byte_start: int, byte_end: int) -> float:
    """Extract ReaEQ global linear gain (<2id tail after nb*33-byte band structs), else 1.0."""
    raw = read_fx_b64_concat(rpp_path, byte_start, byte_end, max_bytes=32768)
    for off in range(0, min(160, len(raw) - 8), 4):
        ver, nb = struct.unpack_from("<2i", raw, off)
        if ver == 33 and 1 <= nb <= 64 and off + 8 + nb * 33 <= len(raw):
            tail = raw[off + 8 + nb * 33 :]
            if len(tail) >= 16:
                gg = float(struct.unpack_from("<d", tail, 8)[0])
                if 1e-6 < gg < 100.0:
                    return gg
            return 1.0
    return 1.0


def _read_env_voltype(rpp_path: Path, byte_start: int, byte_end: int) -> int:
    with open(rpp_path, "rb") as f:
        f.seek(byte_start)
        chunk = f.read(min(512, max(0, byte_end - byte_start))).decode("latin-1", errors="ignore")
    for ln in chunk.splitlines():
        if ln.strip().startswith("VOLTYPE 1"):
            return 1
    return 0


class Graph:
    """Mutable, deep-copyable description of a mix graph (tracks, FX, sends, envelopes)."""

    def __init__(self) -> None:
        self.sr: int = 44100
        self.song_t0: float = 0.0
        self.song_len: float = 0.0
        self.tracks: dict[int, dict[str, Any]] = {}
        self.sends: list[dict[str, Any]] = []
        self.master: dict[str, Any] = {"vol": 1.0, "volenv": None, "fx": []}
        self.envs: dict[str, list[tuple[float, float, int]]] = {}
        self.env_voltypes: dict[str, int] = {}
        self.orig_to_tid: dict[int, int] = {}

    @classmethod
    def from_rpp(
        cls,
        rpp_path: str | Path,
        cache_dir: str | Path | None = None,
        track_id_map: Mapping[str, int] | None = None,
    ) -> Graph:
        """Load a `Graph` from any `.rpp` project.

        `track_id_map` optionally maps track names to external/original track IDs. When omitted,
        addressing defaults to identity (`track_idx -> track_idx`).
        """
        rpp_path = Path(rpp_path)
        g = cls()
        with RppIndex(rpp_path, cache_dir=cache_dir) as ix:
            meta = ix.get_meta()
            g.sr = int(str(meta.get("samplerate", "44100")).split()[0])
            rr = str(meta.get("render_range", "")).split()
            tracks = ix.get_tracks()
            fx_rows = ix.get_fx()
            sends = ix.get_sends()
            envs = ix.get_all_envelopes(active_only=True)
            items = ix.get_items_in_range(0.0, 1e12)

        if len(rr) >= 3:
            g.song_t0, g.song_len = float(rr[1]), float(rr[2]) - float(rr[1])

        def _env_id(e: EnvelopeDict) -> str:
            eid = f"env{e['id']}"
            if eid not in g.envs:
                g.envs[eid] = read_envelope_points(rpp_path, e["byte_start"], e["byte_end"])
                g.env_voltypes[eid] = _read_env_voltype(rpp_path, e["byte_start"], e["byte_end"])
            return eid

        fx_envs: dict[int, list[EnvelopeDict]] = {}
        trk_envs: dict[int, dict[str, str]] = {}
        for e in envs:
            if e["fx_id"] is not None:
                fx_envs.setdefault(e["fx_id"], []).append(e)
            else:
                trk_envs.setdefault(e["track_idx"], {})[e["env_type"]] = _env_id(e)

        def _build_fx(row: FxDict) -> dict[str, Any]:
            fx: dict[str, Any] = {
                "name": row["custom_name"] or row["js_path"] or row["name"],
                "bypassed": bool(row["bypassed"]),
                "offline": bool(row["offline"]),
                "wet": float(row["wet"]) if row["wet"] is not None else 1.0,
                "wet_env": None,
                "byp_env": None,
                "param_envs": {},
            }
            if row["plugin_type"] == "JS":
                fx["kind"] = "js"
                fx["path"] = row["js_path"]
                fx["sliders"] = parse_js_sliders(row["js_sliders"])
            elif "ReaEQ" in (row["name"] or ""):
                fx["kind"] = "reaeq"
                fx["bands"] = decode_reaeq_chunk(rpp_path, row["byte_start"], row["byte_end"])
                fx["eq_gain"] = _decode_reaeq_gain(rpp_path, row["byte_start"], row["byte_end"])
                fx["inert"] = _vst_state_size(rpp_path, row["byte_start"], row["byte_end"]) == 0
            elif "ReaComp" in (row["name"] or ""):
                fx["kind"] = "reacomp"
                fx["comp"] = decode_reacomp_chunk(rpp_path, row["byte_start"], row["byte_end"])
            else:
                fx["kind"] = "unsupported"
                fx["plugin"] = row["name"]
            for e in fx_envs.get(row["id"], []):
                pidx = str(e["param_idx"])
                if pidx.endswith(":wet"):
                    fx["wet_env"] = _env_id(e)
                elif pidx.endswith(":bypass"):
                    fx["byp_env"] = _env_id(e)
                else:
                    fx["param_envs"][pidx.split(":", 1)[0]] = _env_id(e)
            return fx

        item_by_track = {it["track_idx"]: it for it in items}
        for t in tracks:
            tid = t["idx"]
            it = item_by_track.get(tid)
            te = trk_envs.get(tid, {})
            fxs = [_build_fx(r) for r in fx_rows if r["track_idx"] == tid]
            g.tracks[tid] = {
                "name": t["name"],
                "parent": t["parent_idx"] or 0,
                "vol": float(t["vol_lin"]),
                "pan": float(t["pan"] or 0.0),
                "muted": bool(t["muted"]),
                "mainsend": bool(t["mainsend"]),
                "nchan": int(t["nchan"] or 2),
                "stem": it["active_file"] if it else None,
                "stem_pos": float(it["pos_s"]) if it else 0.0,
                "volenv": te.get("VOLENV2"),
                "panenv": te.get("PANENV2"),
                "fx": fxs,
            }
            if track_id_map is None:
                g.orig_to_tid[tid] = tid
            elif t["name"] in track_id_map:
                g.orig_to_tid[int(track_id_map[t["name"]])] = tid

        g.sends = [
            {
                "src": s["src_idx"],
                "dst": s["dst_idx"],
                "mode": int(s["mode"]),
                "vol": float(s["vol_lin"]),
                "src_chan": int(s["src_chan"]),
                "dst_chan": int(s["dst_chan"]),
                "muted": bool(s["muted"]),
            }
            for s in sends
        ]
        g.master = {
            "vol": float(meta.get("master_vol_lin", 1.0)),
            "volenv": trk_envs.get(0, {}).get("MASTERVOLENV2"),
            "fx": [_build_fx(r) for r in fx_rows if r["track_idx"] == 0],
        }
        return g

    def clone(self) -> Graph:
        g = Graph()
        g.sr, g.song_t0, g.song_len = self.sr, self.song_t0, self.song_len
        g.tracks = copy.deepcopy(self.tracks)
        g.sends = copy.deepcopy(self.sends)
        g.master = copy.deepcopy(self.master)
        g.envs = self.envs
        g.env_voltypes = self.env_voltypes
        g.orig_to_tid = dict(self.orig_to_tid)
        return g

    def tid(self, orig_track: int) -> int:
        """Resolve an external track id (0 = master) to this graph's track index."""
        if orig_track == 0:
            return 0
        return self.orig_to_tid[orig_track]

    def fx_list(self, orig_track: int) -> list[dict[str, Any]]:
        return self.master["fx"] if orig_track == 0 else self.tracks[self.tid(orig_track)]["fx"]

    def find_fx(self, orig_track: int, match: str, nth: int = 0) -> int:
        q = match.lower()
        hits = [
            i
            for i, f in enumerate(self.fx_list(orig_track))
            if q in f["name"].lower() or q in str(f.get("path", "")).lower()
        ]
        if len(hits) <= nth:
            raise KeyError(f"No FX matching {match!r} (nth={nth}) on T{orig_track}")
        return hits[nth]

    def set_sliders(
        self,
        orig_track: int,
        match: str,
        sliders: dict[int, float] | list[float],
        nth: int = 0,
    ) -> Graph:
        fx = self.fx_list(orig_track)[self.find_fx(orig_track, match, nth)]
        if fx["kind"] != "js":
            raise TypeError(f"{fx['name']} is not a JSFX")
        cur = list(fx["sliders"])
        if isinstance(sliders, dict):
            for i, v in sliders.items():
                while len(cur) < i:
                    cur.append(None)
                cur[i - 1] = float(v)
        else:
            cur = [float(v) for v in sliders]
        fx["sliders"] = cur
        return self

    def insert_js(
        self,
        orig_track: int,
        js_path: str,
        sliders: list[float],
        name: str,
        before: str | None = None,
        after: str | None = None,
        wet: float = 1.0,
    ) -> Graph:
        fx = {
            "name": name,
            "kind": "js",
            "path": js_path,
            "sliders": [float(v) for v in sliders],
            "bypassed": False,
            "offline": False,
            "wet": float(wet),
            "wet_env": None,
            "byp_env": None,
            "param_envs": {},
        }
        lst = self.fx_list(orig_track)
        if before is not None:
            lst.insert(self.find_fx(orig_track, before), fx)
        elif after is not None:
            lst.insert(self.find_fx(orig_track, after) + 1, fx)
        else:
            lst.append(fx)
        return self

    def insert_reaeq(
        self,
        orig_track: int,
        bands: list[dict[str, Any]],
        name: str,
        before: str | None = None,
        after: str | None = None,
    ) -> Graph:
        full = [
            {
                "type": b["type"],
                "freq_hz": float(b["freq_hz"]),
                "gain_db": float(b.get("gain_db", 0.0)),
                "bw_oct": float(b.get("bw_oct", 1.0)),
                "enabled": True,
            }
            for b in bands
        ]
        fx = {
            "name": name,
            "kind": "reaeq",
            "bands": full,
            "inert": False,
            "bypassed": False,
            "offline": False,
            "wet": 1.0,
            "wet_env": None,
            "byp_env": None,
            "param_envs": {},
        }
        lst = self.fx_list(orig_track)
        if before is not None:
            lst.insert(self.find_fx(orig_track, before), fx)
        elif after is not None:
            lst.insert(self.find_fx(orig_track, after) + 1, fx)
        else:
            lst.append(fx)
        return self

    def revive_inert_reaeq(self) -> Graph:
        """Mark every inert ReaEQ chunk active."""
        for lst in [self.master["fx"], *(t["fx"] for t in self.tracks.values())]:
            for fx in lst:
                if fx.get("inert"):
                    fx["inert"] = False
        return self

    def remove_fx(self, orig_track: int, match: str, nth: int = 0) -> Graph:
        del self.fx_list(orig_track)[self.find_fx(orig_track, match, nth)]
        return self

    def bypass_fx(self, orig_track: int, match: str, bypassed: bool = True, nth: int = 0) -> Graph:
        fx = self.fx_list(orig_track)[self.find_fx(orig_track, match, nth)]
        fx["bypassed"] = bool(bypassed)
        fx["byp_env"] = None
        return self

    def trim_track_db(self, orig_track: int, delta_db: float) -> Graph:
        self.tracks[self.tid(orig_track)]["vol"] *= 10.0 ** (delta_db / 20.0)
        return self

    def add_send(
        self,
        src_orig: int,
        dst_orig: int,
        vol_db: float = 0.0,
        mode: int = 0,
        dst_chan: int = 0,
    ) -> Graph:
        dst = self.tid(dst_orig)
        self.tracks[dst]["nchan"] = max(self.tracks[dst]["nchan"], dst_chan + 2)
        self.sends.append(
            {
                "src": self.tid(src_orig),
                "dst": dst,
                "mode": int(mode),
                "vol": 10.0 ** (vol_db / 20.0),
                "src_chan": 0,
                "dst_chan": int(dst_chan),
                "muted": False,
            }
        )
        return self

    def _put_env(self, prefix: str, pts: list[tuple[float, float, int]], voltype: int = 0) -> str:
        self.envs, self.env_voltypes = dict(self.envs), dict(self.env_voltypes)
        eid = f"{prefix}_{len(self.envs)}"
        while eid in self.envs:
            eid += "_"
        self.envs[eid] = [(float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0) for p in pts]
        self.env_voltypes[eid] = int(voltype)
        return eid

    def _attach_wet_range(self, fx: dict[str, Any], op: Mapping[str, Any]) -> None:
        wr = op.get("wet_range")
        if wr is None:
            return
        t0, t1 = float(wr[0]), float(wr[1])
        ramp, wv = max(0.005, float(op.get("wet_ramp_s", 0.05))), float(op.get("wet", 1.0))
        pts = [(t0, wv, 0), (t1, wv, 0), (t1 + ramp, 0.0, 0)]
        if t0 > 0.0:
            pts.insert(0, (max(0.0, t0 - ramp), 0.0, 0))
        fx["wet_env"] = self._put_env("wet", pts, 0)

    def insert_parmenv(
        self,
        orig_track: int,
        match: str,
        param_idx: int | str,
        points: list[tuple[float, float, int]],
        *,
        nth: int = 0,
        voltype: int = 0,
    ) -> Graph:
        fx = self.fx_list(orig_track)[self.find_fx(orig_track, match, nth=nth)]
        pidx_str = str(param_idx).strip()
        eid = self._put_env("parmenv", points, voltype)
        if pidx_str.endswith(":wet"):
            fx["wet_env"] = eid
        elif pidx_str.endswith(":bypass"):
            fx["byp_env"] = eid
        else:
            fx["param_envs"][pidx_str.split(":", 1)[0]] = eid
        return self

    def apply_ops(self, ops: list[dict[str, Any]]) -> Graph:
        """Apply recipe-format ops to this graph in order."""
        for op in ops:
            kind = op["op"]
            raw_t = op.get("track", 0)
            trk = 0 if str(raw_t).upper() in ("MASTER", "0", "#0") else int(raw_t)
            if kind == "insert_jsfx":
                if op.get("bypassed"):
                    continue
                self.insert_js(
                    trk,
                    str(op["js_path"]),
                    list(op.get("sliders", [])),
                    str(op.get("custom_name") or op.get("name") or op["js_path"]),
                    wet=float(op.get("wet", 1.0)),
                )
                self._attach_wet_range(self.fx_list(trk)[-1], op)
            elif kind == "insert_reaeq":
                if op.get("bypassed"):
                    continue
                bands = [
                    dict(b, type=_EQ_TYPE_MAP[str(b.get("type", "band")).lower()])
                    for b in op["bands"]
                    if b.get("enabled", True)
                ]
                self.insert_reaeq(trk, bands, str(op.get("custom_name") or op.get("name") or "EQ"))
                self._attach_wet_range(self.fx_list(trk)[-1], op)
            elif kind == "insert_vol_automation":
                eid = self._put_env(
                    "volenv", list(op.get("points") or []), int(op.get("voltype", 0))
                )
                if trk == 0:
                    self.master["volenv"] = eid
                else:
                    self.tracks[self.tid(trk)]["volenv"] = eid
            elif kind == "insert_parmenv":
                fx_q = op.get("fx_match") if op.get("fx_match") is not None else op.get("fx")
                if fx_q is None or str(fx_q).strip() == "":
                    raise ValueError("insert_parmenv requires 'fx_match' (or 'fx')")
                if op.get("param_idx") is None:
                    raise ValueError("insert_parmenv requires 'param_idx'")
                self.insert_parmenv(
                    trk,
                    str(fx_q),
                    op["param_idx"],
                    list(op.get("points") or []),
                    nth=int(op.get("nth", 0) or 0),
                    voltype=int(op.get("voltype", 0)),
                )
            elif kind == "set_jsfx_slider":
                self.set_sliders(trk, str(op["fx"]), {int(op["slider"]): float(op["value"])})
            elif kind == "set_jsfx_sliders":
                sl_map = {int(k): float(v) for k, v in dict(op["sliders"]).items()}
                self.set_sliders(trk, str(op["fx"]), sl_map, nth=int(op.get("nth", 0) or 0))
            elif kind == "set_track_vol":
                lin = 10.0 ** (float(op["vol_db"]) / 20.0)
                if trk == 0:
                    self.master["vol"] = lin
                else:
                    self.tracks[self.tid(trk)]["vol"] = lin
            elif kind == "set_fx_bypass":
                self.bypass_fx(trk, str(op["fx"]), bool(op.get("bypassed", True)))
            elif kind == "add_send":
                if int(op.get("src_chan", 0)) != 0:
                    raise NotImplementedError("add_send with src_chan != 0")
                self.add_send(
                    int(op["src_track"]),
                    trk,
                    float(op.get("vol_db", 0.0)),
                    int(op.get("mode", 0)),
                    int(op.get("dst_chan", 0)),
                )
            elif kind == "edit_send":
                if op.get("muted") is not None or op.get("mode") is not None:
                    raise NotImplementedError("edit_send: only vol_db is supported")
                self.set_send_db(int(op["src_track"]), trk, float(op["vol_db"]))
            elif kind == "edit_reacomp":
                fx = self.fx_list(trk)[self.find_fx(trk, str(op.get("fx", "ReaComp")))]
                if fx["kind"] != "reacomp":
                    raise TypeError(f"{fx['name']} is not a ReaComp")
                for k in ("thresh_db", "ratio", "attack_ms", "release_ms", "knee_db"):
                    if op.get(k) is not None:
                        fx["comp"][k] = float(op[k])
            else:
                raise NotImplementedError(f"recipe op {kind!r} is not supported by headless Graph")
        return self

    def track_vol_db(self, orig_track: int) -> float:
        return 20.0 * math.log10(max(self.tracks[self.tid(orig_track)]["vol"], 1e-9))

    def set_send_db(self, src_orig: int, dst_orig: int, vol_db: float) -> Graph:
        s_, d_ = self.tid(src_orig), self.tid(dst_orig)
        hits = [s for s in self.sends if s["src"] == s_ and s["dst"] == d_ and not s["muted"]]
        if len(hits) != 1:
            raise KeyError(
                f"Expected exactly 1 live send T{src_orig}->T{dst_orig}, found {len(hits)}"
            )
        hits[0]["vol"] = 10.0 ** (vol_db / 20.0)
        return self


__all__ = ["Graph"]
