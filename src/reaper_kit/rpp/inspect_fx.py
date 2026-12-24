"""Pure-stdlib deep FX plugin inspection across Cockos native, JSFX, and custom codecs."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from ..config import ChunkCodecRegistry
from .decoders_jsfx import decode_jsfx_named, decode_plugin_deep
from .indexer import RppIndex
from .routing import active_track_closure, resolve_track
from .schema import FxDict


def _decode_plugin_generic(
    idx: RppIndex,
    fx: FxDict,
    codecs: ChunkCodecRegistry | None,
) -> dict[str, Any]:
    if codecs is not None:
        dec = codecs.decode(idx.rpp_path, dict(fx))
        if dec:
            return dec
    res = decode_plugin_deep(idx.rpp_path, dict(fx))
    if res:
        return res
    if fx["plugin_type"] == "JS":
        js = decode_jsfx_named(fx["js_path"] or fx["name"], fx["js_sliders"])
        if js:
            return {"decoder": "JSFX", **js}
    return {}


def inspect_fx(
    idx: RppIndex,
    song_query: str | None = None,
    track_query: str | None = None,
    plugin_filter: str | None = None,
    *,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Deep plugin inspection across Cockos, JSFX, and any registered ChunkCodecRegistry codecs."""
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        active_set, _, _ = active_track_closure(idx, song["start_s"], song["end_s"])
        scope_tracks = {0} | active_set
        scope_label = f"Song: {song['name']}"
    else:
        scope_tracks = {0} | {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        scope_label = "Full Album (All Unmuted Tracks)"

    if track_query:
        ti = resolve_track(tmap, scope_tracks - {0}, track_query)
        scope_tracks = {ti}
        scope_label += f" | Track: {'MASTER' if ti == 0 else tmap[ti]['path']}"

    pf_low = plugin_filter.lower() if plugin_filter else None
    decoded_entries: list[dict[str, Any]] = []
    decoder_counts: Counter[str] = Counter()
    reafir_pdc: list[dict[str, Any]] = []
    reatune_list: list[dict[str, Any]] = []
    jsfx_clippers: list[dict[str, Any]] = []
    codec_summaries: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for fx in idx.get_fx(active_only=True):
        tidx = fx["track_idx"]
        if tidx not in scope_tracks:
            continue
        if pf_low and pf_low not in fx["name"].lower() and pf_low not in fx["custom_name"].lower():
            continue
        decoded = _decode_plugin_generic(idx, fx, codecs)
        if not decoded and not pf_low:
            continue

        tpath = "MASTER" if tidx == 0 else tmap[tidx]["path"]
        decoded_entries.append(
            {
                "track_idx": tidx,
                "track": tpath,
                "slot": fx["slot_idx"] + 1,
                "plugin": fx["name"],
                "comment": fx.get("fx_comment", ""),
                "wet": round(fx["wet"], 3),
                "wet_env": bool(fx["has_wet_env"]),
                "decoded": decoded,
            }
        )
        dec_name = str(decoded.get("decoder", "Opaque"))
        decoder_counts[dec_name] += 1

        if dec_name == "ReaFir" and decoded.get("pdc_ms"):
            reafir_pdc.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "fft_size": decoded["fft_size"],
                    "pdc_ms": decoded["pdc_ms"],
                    "mode": decoded.get("mode", ""),
                }
            )
        elif dec_name == "ReaTune":
            reatune_list.append({"track_idx": tidx, "track": tpath, **decoded})
        elif dec_name == "JSFX" and "hard_clip_ceiling_db" in decoded:
            jsfx_clippers.append(
                {
                    "track_idx": tidx,
                    "track": tpath,
                    "plugin": fx["name"],
                    "params": decoded.get("params", {}),
                    "ceiling_db": decoded["hard_clip_ceiling_db"],
                }
            )
        elif dec_name not in ("Opaque", "ReaEQ", "ReaComp", "ReaGate", "ReaXcomp", "JSFX"):
            codec_summaries[dec_name].append(
                {"track_idx": tidx, "track": tpath, "plugin": fx["name"], **decoded}
            )

    return {
        "scope": scope_label,
        "plugin_filter": plugin_filter,
        "total_decoded": len(decoded_entries),
        "by_decoder": dict(decoder_counts.most_common()),
        "summary": {
            "reafir_pdc": reafir_pdc,
            "reatune": reatune_list,
            "jsfx_clippers": jsfx_clippers,
            "codecs": dict(codec_summaries),
        },
        "entries": decoded_entries,
    }


__all__ = ["inspect_fx"]
