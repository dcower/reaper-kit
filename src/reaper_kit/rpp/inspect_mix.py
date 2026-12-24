"""Pure-stdlib signal path tracing, cumulative serial EQ-stack analysis, and gain-staging trace."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..config import ChunkCodecRegistry
from .decoders_cockos import decode_reacomp_chunk
from .decoders_jsfx import decode_jsfx_named
from .indexer import RppIndex, read_envelope_points
from .inspect_eq import _vol_to_db, analyze_eq_stack
from .routing import active_track_closure, fmt_mmss, resolve_track, trace_signal_path
from .routing import eval_env_simple as _eval_env_at
from .schema import EnvelopeDict, FxDict, SendDict

# Re-export track resolver aliases for API compatibility.
_resolve_track = resolve_track
_trace_signal_path = trace_signal_path


def analyze_gain_staging(
    idx: RppIndex,
    song_query: str,
    track_query: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Trace end-to-end serial gain staging (items -> FX -> faders -> sends -> buses -> Master)."""
    song = idx.find_song(song_query)
    st, en = song["start_s"], song["end_s"]
    tmap = idx.get_track_map()
    meta = idx.get_meta()
    master_vol_db = float(meta["master_vol_db"]) if "master_vol_db" in meta else 0.0
    active_set, items_by_track, _ = active_track_closure(idx, st, en)

    sends_by_src: dict[int, list[SendDict]] = defaultdict(list)
    send_lookup: dict[tuple[int, int], SendDict] = {}
    for s in idx.get_sends():
        if not s["muted"]:
            sends_by_src[s["src_idx"]].append(s)
            send_lookup.setdefault((s["src_idx"], s["dst_idx"]), s)

    fx_by_track: dict[int, list[FxDict]] = defaultdict(list)
    for f in idx.get_fx(active_only=True):
        fx_by_track[f["track_idx"]].append(f)

    mute_envs_pts: dict[int, list[tuple[float, float, int]]] = {}
    vol_env_rows: list[EnvelopeDict] = []
    for e in idx.get_envelopes_for_tracks([0, *sorted(active_set)], active_only=True):
        if e["env_type"] == "MUTEENV":
            mute_envs_pts[e["track_idx"]] = read_envelope_points(
                idx.rpp_path, e["byte_start"], e["byte_end"]
            )
        elif e["env_type"] in ("VOLENV2", "VOLENV", "MASTERVOLENV2"):
            vol_env_rows.append(e)

    vol_envs: dict[int, dict[str, Any]] = {}
    for e in vol_env_rows:
        pts = read_envelope_points(idx.rpp_path, e["byte_start"], e["byte_end"])
        if not pts:
            continue
        ti = e["track_idx"]
        mpts = mute_envs_pts.get(ti)
        samples = [(st, _eval_env_at(pts, st)), (en, _eval_env_at(pts, en))] + [
            (t_p, v) for t_p, v, _ in pts if st < t_p < en
        ]
        active_vals = [
            v for t_p, v in samples if v > 1e-4 and (not mpts or _eval_env_at(mpts, t_p) >= 0.5)
        ]
        has_gated_off = any(v <= 1e-4 for _, v in samples) or bool(
            mpts and any(_eval_env_at(mpts, t_p) < 0.5 for t_p, _ in samples)
        )
        vol_envs[ti] = (
            {
                "min_db": _vol_to_db(min(active_vals)),
                "max_db": _vol_to_db(max(active_vals)),
                "gated_off": has_gated_off,
            }
            if active_vals
            else {"min_db": -150.0, "max_db": -150.0, "gated_off": True}
        )

    def _trace_one(target_idx: int) -> dict[str, Any]:
        chain = trace_signal_path(idx, target_idx, tmap, sends_by_src)
        stages: list[dict[str, Any]] = []
        cum_db = min_cum = max_cum = 0.0
        hard_clips: list[dict[str, Any]] = []

        for ci, nidx in enumerate(chain):
            node_lbl = "MASTER" if nidx == 0 else f"#{nidx} {tmap[nidx]['name']}"
            if ci == 0 and nidx in items_by_track:
                audio_its = [it for it in items_by_track[nidx] if it["active_type"] != "MIDI"]
                if audio_its:
                    gains = [
                        (it.get("vol_db") or 0.0) + (it.get("take_vol_db") or 0.0)
                        for it in audio_its
                    ]
                    avg_g = round(sum(gains) / len(gains), 2)
                    if abs(avg_g) >= 0.1 or max(abs(g) for g in gains) >= 0.5:
                        cum_db = round(cum_db + avg_g, 2)
                        min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                        rng = (
                            f" ({min(gains):+.1f}..{max(gains):+.1f})"
                            if abs(max(gains) - min(gains)) >= 0.2
                            else ""
                        )
                        stages.append(
                            {
                                "node": node_lbl,
                                "stage": f"Item+Take Gain ({len(audio_its)} items){rng}",
                                "delta_db": avg_g,
                                "cum_db": cum_db,
                                "flag": "TAKE-OFFSET" if abs(avg_g) >= 3.0 else "",
                            }
                        )

            for f in fx_by_track.get(nidx, []):
                low = (f["name"] + " " + f["js_path"]).lower()
                if f["plugin_type"] == "JS" and any(
                    k in low for k in ("utility/volume", "volume_pan")
                ):
                    dec = decode_jsfx_named(f["js_path"] or f["name"], f["js_sliders"])
                    adj = dec.get("params", {}).get("Adjustment (dB)", 0.0)
                    adj_f = float(adj) if isinstance(adj, (int, float)) else 0.0
                    ceil_db = dec.get("hard_clip_ceiling_db")
                    pre_cum = cum_db
                    cum_db = round(cum_db + adj_f, 2)
                    min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                    flag = ""
                    if ceil_db is not None and ceil_db <= 6.0:
                        flag = f"HARD-CLIP@{ceil_db:+.1f}dBFS"
                        hard_clips.append(
                            {
                                "node": node_lbl,
                                "slot": f["slot_idx"] + 1,
                                "plugin": f["name"],
                                "adj_db": adj_f,
                                "ceiling_db": ceil_db,
                                "pre_clip_cum_db": pre_cum,
                                "post_adj_cum_db": cum_db,
                            }
                        )
                    stages.append(
                        {
                            "node": node_lbl,
                            "stage": f"FX#S{f['slot_idx'] + 1} {f['name']}",
                            "delta_db": round(adj_f, 2),
                            "cum_db": cum_db,
                            "flag": flag,
                        }
                    )
                elif "reacomp" in low:
                    wdb = decode_reacomp_chunk(idx.rpp_path, f["byte_start"], f["byte_end"]).get(
                        "wet_db"
                    )
                    if isinstance(wdb, (int, float)) and wdb > -100.0 and abs(wdb) >= 0.5:
                        cum_db = round(cum_db + wdb, 2)
                        min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                        stages.append(
                            {
                                "node": node_lbl,
                                "stage": f"FX#S{f['slot_idx'] + 1} ReaComp Wet/Makeup",
                                "delta_db": round(wdb, 2),
                                "cum_db": cum_db,
                                "flag": "",
                            }
                        )
                elif codecs is not None:
                    cd = codecs.decode(idx.rpp_path, f)
                    mout = cd.get("master_out_db") if isinstance(cd, dict) else None
                    if isinstance(mout, (int, float)) and abs(mout) >= 0.1:
                        cum_db = round(cum_db + mout, 2)
                        min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                        stages.append(
                            {
                                "node": node_lbl,
                                "stage": f"FX#S{f['slot_idx'] + 1} {f['name']} out_level",
                                "delta_db": round(mout, 2),
                                "cum_db": cum_db,
                                "flag": "",
                            }
                        )

            next_nidx = chain[ci + 1] if ci + 1 < len(chain) else None
            send_used = None
            if next_nidx is not None and nidx != 0:
                t = tmap[nidx]
                if not (t["mainsend"] and t["parent_idx"] == next_nidx):
                    send_used = send_lookup.get((nidx, next_nidx))

            if not bool(send_used and send_used["mode"] == 3):
                fader_db = master_vol_db if nidx == 0 else float(tmap[nidx]["vol_db"])
                env_note = ""
                if nidx in vol_envs:
                    ve = vol_envs[nidx]
                    gtag = ", gated-off" if ve["gated_off"] else ""
                    if ve["max_db"] <= -140.0:
                        env_note = " [ENV muted/gated-off]"
                    elif abs(ve["max_db"] - ve["min_db"]) >= 0.5:
                        env_note = f" [ENV {ve['min_db']:+.1f}..{ve['max_db']:+.1f}dB{gtag}]"
                    elif abs(ve["min_db"] - fader_db) >= 0.5 or ve["gated_off"]:
                        env_note = f" [ENV held {ve['min_db']:+.1f}dB{gtag}]"
                if abs(fader_db) >= 0.05 or nidx == 0 or env_note:
                    cum_db = round(cum_db + fader_db, 2)
                    min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                    stages.append(
                        {
                            "node": node_lbl,
                            "stage": ("Master Fader" if nidx == 0 else "Track Fader") + env_note,
                            "delta_db": round(fader_db, 2),
                            "cum_db": cum_db,
                            "flag": "MASTER-PULLDOWN" if (nidx == 0 and fader_db <= -6.0) else "",
                        }
                    )

            if send_used is not None:
                sdb = float(send_used["vol_db"])
                tap = (
                    "PRE-FADER"
                    if send_used["mode"] == 3
                    else ("PRE-FX" if send_used["mode"] == 1 else "POST-FADER")
                )
                cum_db = round(cum_db + sdb, 2)
                min_cum, max_cum = min(min_cum, cum_db), max(max_cum, cum_db)
                stages.append(
                    {
                        "node": node_lbl,
                        "stage": f"AUXRECV Send -> #{next_nidx} [{tap}]",
                        "delta_db": round(sdb, 2),
                        "cum_db": cum_db,
                        "flag": tap if tap != "POST-FADER" else "",
                    }
                )

        pinch_flags: list[str] = []
        if hard_clips:
            pinch_flags.append(f"{len(hard_clips)} hard-clip ceiling(s) in path")
        if max_cum - min_cum >= 18.0:
            pinch_flags.append(f"wide gain swing ({min_cum:+.1f}..{max_cum:+.1f} dB)")
        if abs(cum_db) >= 18.0:
            pinch_flags.append(f"extreme net static gain ({cum_db:+.1f} dB)")
        return {
            "target_idx": target_idx,
            "target_name": "MASTER" if target_idx == 0 else tmap[target_idx]["path"],
            "signal_path": ["MASTER" if n == 0 else f"#{n} {tmap[n]['name']}" for n in chain],
            "net_static_db": cum_db,
            "min_cum_db": round(min_cum, 2),
            "max_cum_db": round(max_cum, 2),
            "hard_clip_hazards": hard_clips,
            "pinch_flags": pinch_flags,
            "stages": stages,
        }

    if track_query:
        targets = [resolve_track(tmap, active_set, track_query)]
    else:
        scored: list[tuple[int, int]] = []
        for tidx in sorted(active_set):
            t = tmap[tidx]
            nl = t["name"].lower()
            has_items = tidx in items_by_track
            is_key = nl in (
                "kick",
                "snare",
                "overheads",
                "di",
                "bass amp",
                "all bass",
                "distorted guitars",
                "guitar",
                "synths: leads",
                "synths: pads",
            )
            has_clip = any(
                f["plugin_type"] == "JS" and "utility/volume" in (f["js_path"] or f["name"]).lower()
                for f in fx_by_track.get(tidx, [])
            )
            has_take_off = any(
                abs(it.get("take_vol_db") or 0.0) >= 2.0 for it in items_by_track.get(tidx, [])
            )
            score = (
                (10 if is_key else 0)
                + (8 if has_clip else 0)
                + (6 if has_take_off else 0)
                + (2 if has_items else 0)
            )
            if score >= 6 or (has_items and abs(t["vol_db"]) >= 8.0):
                scored.append((score, tidx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        targets = []
        seen_names: set[str] = set()
        for _, tidx in scored:
            if tmap[tidx]["path"] in seen_names:
                continue
            seen_names.add(tmap[tidx]["path"])
            targets.append(tidx)
            if len(targets) >= 12:
                break

    traces = [_trace_one(ti) for ti in targets]
    return {
        "song": song["name"],
        "duration_mmss": fmt_mmss(song["duration_s"]),
        "master_vol_db": master_vol_db,
        "traces": traces,
        "hard_clip_count": sum(len(tr["hard_clip_hazards"]) for tr in traces),
    }


__all__ = ["analyze_eq_stack", "analyze_gain_staging"]
