"""Pure-stdlib deep REAPER project snapshot diffing."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry
from .decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk, decode_reagate_chunk
from .decoders_jsfx import decode_jsfx_named
from .indexer import RppIndex
from .routing import fmt_mmss
from .schema import FxDict


def _read_raw_span(rpp_path: Path, byte_start: int, byte_end: int) -> bytes:
    if byte_end <= byte_start:
        return b""
    with open(rpp_path, "rb") as f:
        f.seek(byte_start)
        return f.read(byte_end - byte_start)


def _diff_fx_params(
    old_rpp: Path,
    old_fx: dict[str, Any],
    new_rpp: Path,
    new_fx: dict[str, Any],
    codecs: ChunkCodecRegistry | None = None,
) -> list[str]:
    low = new_fx["name"].lower()
    if new_fx["plugin_type"] == "JS":
        d_old = decode_jsfx_named(old_fx["js_path"] or old_fx["name"], old_fx["js_sliders"]).get(
            "params", {}
        )
        d_new = decode_jsfx_named(new_fx["js_path"] or new_fx["name"], new_fx["js_sliders"]).get(
            "params", {}
        )
        return [
            f"{k}: {d_old.get(k)}->{d_new.get(k)}"
            for k in sorted(set(d_old) | set(d_new))
            if d_old.get(k) != d_new.get(k)
        ]
    if "reaeq" in low:
        m_old = {
            b["band"]: b
            for b in decode_reaeq_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"])
        }
        m_new = {
            b["band"]: b
            for b in decode_reaeq_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"])
        }
        diffs: list[str] = []
        for bn in sorted(set(m_old) | set(m_new)):
            bo, bn_ = m_old.get(bn), m_new.get(bn)
            if bo is None and bn_ is not None:
                diffs.append(f"+B{bn} {bn_['type']} {bn_['freq_hz']}Hz {bn_['gain_db']:+.1f}dB")
            elif bn_ is None and bo is not None:
                diffs.append(f"-B{bn} {bo['type']} {bo['freq_hz']}Hz")
            elif bo and bn_:
                ch = [
                    x
                    for x in (
                        f"en:{bo['enabled']}->{bn_['enabled']}"
                        if bo["enabled"] != bn_["enabled"]
                        else "",
                        f"{bo['type']}->{bn_['type']}" if bo["type"] != bn_["type"] else "",
                        f"{bo['freq_hz']}->{bn_['freq_hz']}Hz"
                        if abs(bo["freq_hz"] - bn_["freq_hz"]) >= 0.5
                        else "",
                        f"{bo['gain_db']:+.1f}->{bn_['gain_db']:+.1f}dB"
                        if abs(bo["gain_db"] - bn_["gain_db"]) >= 0.05
                        else "",
                        f"bw:{bo['bw_oct']}->{bn_['bw_oct']}"
                        if abs(bo["bw_oct"] - bn_["bw_oct"]) >= 0.02
                        else "",
                    )
                    if x
                ]
                if ch:
                    diffs.append(f"B{bn}({', '.join(ch)})")
        return diffs
    if "reacomp" in low:
        co, cn = (
            decode_reacomp_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"]),
            decode_reacomp_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"]),
        )
        return [
            f"{k}:{co.get(k)}->{cn.get(k)}"
            for k in ("thresh_db", "ratio", "attack_ms", "release_ms", "detector_input", "wet_db")
            if co.get(k) != cn.get(k)
        ]
    if "reagate" in low:
        go, gn = (
            decode_reagate_chunk(old_rpp, old_fx["byte_start"], old_fx["byte_end"]),
            decode_reagate_chunk(new_rpp, new_fx["byte_start"], new_fx["byte_end"]),
        )
        return [
            f"{k}:{go.get(k)}->{gn.get(k)}"
            for k in ("thresh_db", "attack_ms", "release_ms", "detector_input")
            if go.get(k) != gn.get(k)
        ]
    if codecs is not None:
        do, dn = codecs.decode(old_rpp, old_fx) or {}, codecs.decode(new_rpp, new_fx) or {}
        return [
            f"{k}:{do.get(k)}->{dn.get(k)}"
            for k in sorted(set(do) | set(dn))
            if k != "decoder" and do.get(k) != dn.get(k)
        ]
    return []


def diff_projects(
    idx_old: RppIndex, idx_new: RppIndex, *, codecs: ChunkCodecRegistry | None = None
) -> dict[str, Any]:
    """Compare two .rpp snapshots (regions, tracks, deep FX diffs, markers)."""
    old_reg, new_reg = (
        {r["name"]: r for r in idx_old.get_regions(songs_only=True)},
        {r["name"]: r for r in idx_new.get_regions(songs_only=True)},
    )
    reg_resized = [
        {
            "name": nm,
            "old_s": round(old_reg[nm]["duration_s"], 1),
            "new_s": round(new_reg[nm]["duration_s"], 1),
            "delta_s": round(new_reg[nm]["duration_s"] - old_reg[nm]["duration_s"], 2),
        }
        for nm in sorted(set(old_reg) & set(new_reg))
        if abs(new_reg[nm]["duration_s"] - old_reg[nm]["duration_s"]) >= 0.5
    ]
    old_tr, new_tr = (
        {t["guid"] or t["path"]: t for t in idx_old.get_tracks()},
        {t["guid"] or t["path"]: t for t in idx_new.get_tracks()},
    )
    tr_added, tr_removed = (
        [new_tr[g]["path"] for g in sorted(set(new_tr) - set(old_tr))],
        [old_tr[g]["path"] for g in sorted(set(old_tr) - set(new_tr))],
    )
    tr_changed = [
        {"track": new_tr[g]["path"], "changes": ch}
        for g in set(old_tr) & set(new_tr)
        if (
            ch := [
                x
                for x in (
                    f"mute:{old_tr[g]['muted']}->{new_tr[g]['muted']}"
                    if old_tr[g]["muted"] != new_tr[g]["muted"]
                    else "",
                    f"vol:{old_tr[g]['vol_db']:+.1f}->{new_tr[g]['vol_db']:+.1f}dB"
                    if abs(old_tr[g]["vol_db"] - new_tr[g]["vol_db"]) >= 0.3
                    else "",
                    f"pan:{old_tr[g]['pan']:+.2f}->{new_tr[g]['pan']:+.2f}"
                    if abs(old_tr[g]["pan"] - new_tr[g]["pan"]) >= 0.05
                    else "",
                )
                if x
            ]
        )
    ]
    old_fx_by_t: dict[int, list[FxDict]] = defaultdict(list)
    new_fx_by_t: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx_old.get_fx():
        old_fx_by_t[f["track_idx"]].append(f)
    for f in idx_new.get_fx():
        new_fx_by_t[f["track_idx"]].append(f)

    fx_diffs: list[dict[str, Any]] = []
    for label, old_ti, new_ti in [("MASTER", 0, 0)] + [
        (f"#{new_tr[g]['idx']} {new_tr[g]['path']}", old_tr[g]["idx"], new_tr[g]["idx"])
        for g in sorted(set(old_tr) & set(new_tr), key=lambda x: new_tr[x]["idx"])
    ]:
        ofxs, nfxs = old_fx_by_t.get(old_ti, []), new_fx_by_t.get(new_ti, [])
        if not ofxs and not nfxs:
            continue
        o_by_id, n_by_id = (
            {f["fx_guid"]: f for f in ofxs if f.get("fx_guid")},
            {f["fx_guid"]: f for f in nfxs if f.get("fx_guid")},
        )
        matched_old, matched_new, pairs = set(), set(), []
        for fid, nf in n_by_id.items():
            if fid in o_by_id:
                pairs.append((o_by_id[fid], nf))
                matched_old.add(o_by_id[fid]["id"])
                matched_new.add(nf["id"])
        for nf in nfxs:
            if nf["id"] not in matched_new:
                for of in ofxs:
                    if (
                        of["id"] not in matched_old
                        and of["name"] == nf["name"]
                        and of["slot_idx"] == nf["slot_idx"]
                    ):
                        pairs.append((of, nf))
                        matched_old.add(of["id"])
                        matched_new.add(nf["id"])
                        break
        t_changes = [
            f"+FX #{nf['slot_idx'] + 1} {nf['name']}"
            + (f" ({nf['custom_name']})" if nf["custom_name"] else "")
            + f" [{'ACT' if nf['is_active'] else ('BYP' if nf['bypassed'] else 'OFF')}]"
            for nf in nfxs
            if nf["id"] not in matched_new
        ]
        t_changes.extend(
            f"-FX #{of['slot_idx'] + 1} {of['name']}" for of in ofxs if of["id"] not in matched_old
        )
        for of, nf in pairs:
            cb = [
                x
                for x in (
                    f"bypass:{of['bypassed']}->{nf['bypassed']}"
                    if of["bypassed"] != nf["bypassed"]
                    else "",
                    f"offline:{of['offline']}->{nf['offline']}"
                    if of["offline"] != nf["offline"]
                    else "",
                    f"wet:{of['wet']:.2f}->{nf['wet']:.2f}"
                    if abs(of["wet"] - nf["wet"]) >= 0.02
                    else "",
                    f"preset:{of.get('preset_name')!r}->{nf.get('preset_name')!r}"
                    if (of.get("preset_name") or "") != (nf.get("preset_name") or "")
                    else "",
                )
                if x
            ]
            same = (of["byte_end"] - of["byte_start"]) == (nf["byte_end"] - nf["byte_start"]) and (
                _read_raw_span(idx_old.rpp_path, of["byte_start"], of["byte_end"])
                == _read_raw_span(idx_new.rpp_path, nf["byte_start"], nf["byte_end"])
            )
            if not same and (of["is_active"] or nf["is_active"]):
                pd = _diff_fx_params(
                    idx_old.rpp_path, dict(of), idx_new.rpp_path, dict(nf), codecs=codecs
                )
                cb.extend(pd[:6] if pd else ["chunk_modified"])
            if cb:
                t_changes.append(f"~FX #{nf['slot_idx'] + 1} {nf['name']}: {'; '.join(cb)}")
        if t_changes:
            fx_diffs.append({"track": label, "track_idx": new_ti, "changes": t_changes})

    master_fx_diff: list[str] = next((d["changes"] for d in fx_diffs if d["track_idx"] == 0), [])
    old_mk = {
        (round(m["pos_s"], 1), m["name"])
        for m in idx_old.get_markers_in_range(0, 1e9)
        if m["name"].strip()
    }
    new_mk = {
        (round(m["pos_s"], 1), m["name"])
        for m in idx_new.get_markers_in_range(0, 1e9)
        if m["name"].strip()
    }
    return {
        "old_rpp": str(idx_old.rpp_path.name),
        "new_rpp": str(idx_new.rpp_path.name),
        "songs_added": sorted(set(new_reg) - set(old_reg)),
        "songs_removed": sorted(set(old_reg) - set(new_reg)),
        "songs_resized": reg_resized,
        "tracks_added_count": len(tr_added),
        "tracks_added_sample": tr_added[:20],
        "tracks_removed_count": len(tr_removed),
        "tracks_removed_sample": tr_removed[:20],
        "tracks_mix_changed_count": len(tr_changed),
        "tracks_mix_changed_sample": tr_changed[:25],
        "master_fx_changed": bool(master_fx_diff),
        "master_fx_diff": master_fx_diff,
        "fx_tracks_changed_count": len(fx_diffs),
        "fx_diffs": fx_diffs[:40],
        "markers_added": sorted(f"{fmt_mmss(p)} {n}" for p, n in (new_mk - old_mk))[:25],
        "markers_removed": sorted(f"{fmt_mmss(p)} {n}" for p, n in (old_mk - new_mk))[:25],
    }


__all__ = ["diff_projects"]
