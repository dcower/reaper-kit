"""Pure-stdlib cumulative serial EQ-stack and Bode curve analyzer."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from ..config import ChunkCodecRegistry
from .decoders_cockos import BODE_FREQS_HZ, decode_reaeq_chunk, eval_reaeq_band_db
from .indexer import RppIndex
from .routing import active_track_closure, fmt_mmss, resolve_track, trace_signal_path
from .schema import FxDict, ParamModDict, SendDict


def _vol_to_db(v: float) -> float:
    return -150.0 if v <= 1e-6 else round(20.0 * math.log10(v), 2)


def _spark_bode(vals_db: list[float]) -> str:
    chars = "▁▂▃▄▅▆▇█"
    out = []
    for db in vals_db:
        clamped = max(-12.0, min(12.0, db))
        out.append(chars[round((clamped + 12.0) / 24.0 * (len(chars) - 1))])
    return "".join(out)


def analyze_eq_stack(
    idx: RppIndex,
    song_query: str,
    track_query: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Compute cumulative serial EQ transfer function H(f) along leaf -> buses -> Master."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    active_set, items_by_track, _ = active_track_closure(idx, st, en)

    sends_by_src: dict[int, list[SendDict]] = defaultdict(list)
    for s in idx.get_sends():
        if not s["muted"]:
            sends_by_src[s["src_idx"]].append(s)

    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        fx_by_track[f["track_idx"]].append(f)

    pmods_by_fx: dict[int, list[ParamModDict]] = defaultdict(list)
    for pm in idx.get_param_mods():
        if pm["fx_id"] is not None:
            pmods_by_fx[pm["fx_id"]].append(pm)

    def _is_supported_eq(fx: FxDict) -> bool:
        if "reaeq" in fx["name"].lower():
            return True
        if codecs is not None and "equalizer" in fx["name"].lower():
            return codecs.find(fx) is not None
        return False

    if track_query:
        targets = [resolve_track(tmap, active_set, track_query)]
    else:
        candidates: list[tuple[int, int]] = []
        for tidx in sorted(active_set):
            chain = trace_signal_path(idx, tidx, tmap, sends_by_src)
            eq_cnt = sum(1 for n in chain for f in fx_by_track.get(n, []) if _is_supported_eq(f))
            name_l = tmap[tidx]["name"].lower()
            is_key = name_l in (
                "di",
                "bass amp",
                "all bass",
                "distorted guitars",
                "master drum bus",
                "kick",
                "snare",
                "synths: leads",
            )
            if is_key or (tidx in items_by_track and eq_cnt >= 3):
                candidates.append((eq_cnt + (5 if is_key else 0), tidx))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        targets = []
        seen_sigs: set[tuple[int, ...]] = set()
        for _, tidx in candidates:
            chain = trace_signal_path(idx, tidx, tmap, sends_by_src)
            eq_sig = tuple(
                n for n in chain if any(_is_supported_eq(f) for f in fx_by_track.get(n, []))
            )
            if eq_sig in seen_sigs:
                continue
            seen_sigs.add(eq_sig)
            targets.append(tidx)
            if len(targets) >= 8:
                break
        if 0 not in targets:
            targets.append(0)

    stacks: list[dict[str, Any]] = []
    for target_idx in targets:
        chain_idxs = trace_signal_path(idx, target_idx, tmap, sends_by_src)
        cum_db = [0.0] * len(BODE_FREQS_HZ)
        eq_instances: list[dict[str, Any]] = []
        wet_env_eqs: list[dict[str, Any]] = []
        dynamic_eq_mods: list[str] = []
        all_active_bands: list[dict[str, Any]] = []
        other_eqs: list[str] = []

        for nidx in chain_idxs:
            node_name = "MASTER" if nidx == 0 else tmap[nidx]["name"]
            for fx in fx_by_track.get(nidx, []):
                low = fx["name"].lower()
                is_reaeq = "reaeq" in low
                codec_eq = (
                    None
                    if is_reaeq or codecs is None
                    else (codecs.decode(idx.rpp_path, fx) if "equalizer" in low else None)
                )
                if "equalizer" in low and not is_reaeq and codec_eq is None:
                    other_eqs.append(f"{node_name}: {fx['name']}")
                    continue
                if not is_reaeq and codec_eq is None:
                    continue

                if is_reaeq:
                    bands = decode_reaeq_chunk(idx.rpp_path, fx["byte_start"], fx["byte_end"])
                    active_b = [
                        b
                        for b in bands
                        if b["enabled"]
                        and (
                            abs(b["gain_db"]) >= 0.05
                            or b["type"] in ("HPF", "LPF", "Notch", "BandPass")
                        )
                    ]
                    plugin_tag = "ReaEQ"
                else:
                    assert codec_eq is not None
                    if codec_eq.get("internal_bypass"):
                        continue
                    active_b = list(codec_eq.get("active_bands", []))
                    plugin_tag = (
                        f"{codec_eq.get('decoder', 'CodecEQ')}({codec_eq.get('mode', 'Stereo')})"
                    )

                for pm in pmods_by_fx.get(fx["id"], []):
                    if pm["audioctl_enabled"]:
                        d_lbl = "DUCK" if pm["audioctl_dir"] < 0 else "BOOST"
                        dynamic_eq_mods.append(
                            f"{node_name}#S{fx['slot_idx'] + 1} {pm['param_name']} [SIDECHAIN ch {pm['audioctl_chan'] + 1}/{pm['audioctl_chan'] + 2} {d_lbl}]"
                        )
                    elif pm["lfo_enabled"]:
                        dynamic_eq_mods.append(
                            f"{node_name}#S{fx['slot_idx'] + 1} {pm['param_name']} [LFO {pm['lfo_strength'] * 100:.0f}%]"
                        )

                if not active_b:
                    continue
                inst = {
                    "track_idx": nidx,
                    "track": node_name,
                    "slot": fx["slot_idx"] + 1,
                    "plugin": plugin_tag,
                    "wet": round(fx["wet"], 3),
                    "wet_env": bool(fx["has_wet_env"]),
                    "bands": active_b,
                }
                if fx["wet"] <= 1e-6 and fx["has_wet_env"]:
                    wet_env_eqs.append(inst)
                    continue

                eq_instances.append(inst)
                wet_scale = max(0.0, min(1.0, float(fx["wet"])))
                for b in active_b:
                    resp = eval_reaeq_band_db(b, BODE_FREQS_HZ)
                    for i, val in enumerate(resp):
                        cum_db[i] += val * wet_scale
                    all_active_bands.append(
                        {
                            "inst_key": (nidx, fx["slot_idx"]),
                            "node": node_name,
                            "slot": fx["slot_idx"] + 1,
                            **b,
                        }
                    )

        fights: list[dict[str, Any]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for i, a in enumerate(all_active_bands):
            if a["type"] in ("HPF", "LPF", "Notch", "BandPass") or abs(a["gain_db"]) < 1.5:
                continue
            for j in range(i + 1, len(all_active_bands)):
                b = all_active_bands[j]
                if (
                    a["inst_key"] == b["inst_key"]
                    or b["type"] in ("HPF", "LPF", "Notch", "BandPass")
                    or abs(b["gain_db"]) < 1.5
                ):
                    continue
                if (a["gain_db"] > 0) == (b["gain_db"] > 0):
                    continue
                oct_dist = abs(math.log2(max(a["freq_hz"], 1.0) / max(b["freq_hz"], 1.0)))
                if oct_dist <= 0.45 and (i, j) not in seen_pairs:
                    seen_pairs.add((i, j))
                    fights.append(
                        {
                            "a": f"{a['node']}#S{a['slot']} {a['type']} {a['freq_hz']}Hz ({a['gain_db']:+.1f}dB)",
                            "b": f"{b['node']}#S{b['slot']} {b['type']} {b['freq_hz']}Hz ({b['gain_db']:+.1f}dB)",
                            "oct_dist": round(oct_dist, 2),
                        }
                    )

        hpfs = [b for b in all_active_bands if b["type"] == "HPF"]
        lpfs = [b for b in all_active_bands if b["type"] == "LPF"]
        rounded_curve = [round(v, 1) for v in cum_db]
        mid_slice = list(zip(BODE_FREQS_HZ[1:15], rounded_curve[1:15], strict=True))
        peak_f, peak_db = max(mid_slice, key=lambda x: x[1])
        cut_f, cut_db = min(mid_slice, key=lambda x: x[1])
        stacks.append(
            {
                "target_idx": target_idx,
                "target_name": "MASTER" if target_idx == 0 else tmap[target_idx]["path"],
                "signal_path": [
                    "MASTER" if n == 0 else f"#{n} {tmap[n]['name']}" for n in chain_idxs
                ],
                "active_reaeq_count": len(eq_instances),
                "total_active_bands": len(all_active_bands),
                "wet_env_reaeq_count": len(wet_env_eqs),
                "wet_env_reaeqs": [
                    f"{w['track']}#S{w['slot']} ({', '.join(b['type'] + ' ' + str(b['freq_hz']) + 'Hz' for b in w['bands'])})"
                    for w in wet_env_eqs
                ],
                "dynamic_eq_mods": dynamic_eq_mods,
                "other_non_reaeq_eqs": other_eqs,
                "peak_boost": {"freq_hz": peak_f, "db": peak_db},
                "deepest_cut": {"freq_hz": cut_f, "db": cut_db},
                "fighting_bands": fights[:10],
                "redundant_hpfs": [f"{h['node']}#S{h['slot']} {h['freq_hz']}Hz" for h in hpfs]
                if len(hpfs) >= 2
                else [],
                "redundant_lpfs": [
                    f"{flt['node']}#S{flt['slot']} {flt['freq_hz']}Hz" for flt in lpfs
                ]
                if len(lpfs) >= 2
                else [],
                "bode_freqs_hz": BODE_FREQS_HZ,
                "bode_db": rounded_curve,
                "bode_spark": _spark_bode(rounded_curve),
                "instances": eq_instances if track_query else [],
            }
        )

    return {"song": song["name"], "duration_mmss": fmt_mmss(song["duration_s"]), "stacks": stacks}


__all__ = ["analyze_eq_stack"]
