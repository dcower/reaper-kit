"""Typed recipe schema validation, op expansion, and blast-radius-guarded runner (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, ProtectionPolicy
from .indexer import RppIndex
from .inspect_stereo import analyze_album_matrix
from .patcher import BlastRadiusError, RppPatcher
from .recipe_ops import _apply_single_op, resolve_fx_on_track
from .recipe_schema import (
    SUPPORTED_RECIPE_OPS,
    EditEnvelopeRegionOp,
    EditSendOp,
    InsertJsfxOp,
    InsertReaEqOp,
    PatchRecipe,
    RecipeOp,
    SetJsfxSlidersOp,
    SetTrackVolOp,
    build_reaper_cli_hint,
    expand_recipe_ops,
    validate_recipe,
)
from .routing import active_track_closure, resolve_track


def _compute_blast_map(idx: RppIndex, policy: ProtectionPolicy) -> dict[int, dict[str, Any]]:
    mat = analyze_album_matrix(idx)
    songs = idx.get_regions(songs_only=True)
    track_songs: dict[int, list[str]] = {0: [s["name"] for s in songs]}
    for s in songs:
        act, _, _ = active_track_closure(idx, s["start_s"], s["end_s"])
        for ti in act:
            track_songs.setdefault(ti, []).append(s["name"])
    out: dict[int, dict[str, Any]] = {}
    for ti, slist in track_songs.items():
        n = len(slist)
        tier = (
            "MASTER"
            if ti == 0
            else (
                "ALBUM-WIDE"
                if n >= policy.blast_radius_album_wide_threshold
                else (
                    "MULTI-SONG"
                    if n >= policy.blast_radius_multi_song_threshold
                    else "SONG-EXCLUSIVE"
                )
            )
        )
        out[ti] = {"tier": tier, "song_count": n, "total_songs": mat["total_songs"], "songs": slist}
    return out


def apply_patch_recipe(
    rpp_path: str | Path,
    out_path: str | Path,
    recipe: Mapping[str, Any],
    allow_shared: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
    *,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Apply a declarative JSON mix/mastering/render recipe safely with blast-radius protection."""
    eff_policy = policy if policy is not None else ProtectionPolicy()
    src, dst = Path(rpp_path).expanduser().resolve(), Path(out_path).expanduser().resolve()
    if eff_policy.no_overwrite_source and dst == src:
        raise ValueError(
            "Refusing to overwrite original .rpp in place — specify a new output path."
        )
    if eff_policy.is_path_protected(dst):
        raise ValueError(f"Refusing to write to protected path: {dst}")

    with RppIndex(src) as idx:
        tmap, all_tids = idx.get_track_map(), set(idx.get_track_map().keys())
        default_song = idx.find_song(recipe["song"]) if recipe.get("song") else None
        ops = expand_recipe_ops(recipe.get("ops", []))
        blast_map = _compute_blast_map(idx, eff_policy) if ops else {}
        patcher = RppPatcher(
            src,
            policy=eff_policy,
            codecs=codecs,
            search_path=plugins.search_path if plugins is not None else None,
        )
        applied_ops: list[dict[str, Any]] = []
        blast_checks: list[dict[str, Any]] = []
        artist_fx_touches: list[dict[str, Any]] = []
        inserted_fxs: list[dict[str, Any]] = []

        def _record_touch(
            t_idx: int,
            t_name: str,
            op_i: int,
            op_kind: str,
            fx_obj: dict[str, Any],
            op_dict: dict[str, Any],
        ) -> None:
            envs = [
                e
                for e in idx.get_envelopes_for_tracks([t_idx], active_only=False)
                if e.get("fx_id") == fx_obj.get("id") and e.get("env_type") == "PARMENV"
            ]
            tail = patcher._read_span(fx_obj["byte_end"], fx_obj["byte_end"] + 4096)
            nb = tail.find(b"BYPASS ")
            artist_fx_touches.append(
                {
                    "op_index": op_i,
                    "op": op_kind,
                    "track_idx": t_idx,
                    "track": t_name,
                    "fx_slot": fx_obj["slot_idx"] + 1,
                    "fx_name": fx_obj["name"],
                    "custom_name": fx_obj.get("custom_name") or "",
                    "has_parmenv": bool(envs),
                    "has_programenv": b"<PROGRAMENV " in (tail[:nb] if nb != -1 else tail),
                    "parmenvs": [
                        {
                            "param": e.get("param_name") or e.get("param_idx") or "",
                            "points": int(e.get("point_count", 0)),
                            "v_min": e.get("v_min"),
                            "v_max": e.get("v_max"),
                        }
                        for e in envs
                    ],
                    "note": str(op_dict.get("note", "")),
                }
            )

        for oi, op in enumerate(ops):
            kind, raw_t = op["op"], op.get("track", 0)
            tidx, tname = (
                (0, "MASTER")
                if str(raw_t).upper() in ("MASTER", "0", "#0")
                else (
                    (ti := resolve_track(tmap, all_tids, str(raw_t))),
                    f"#{ti} {tmap[ti]['path']}",
                )
            )
            wet_range: tuple[float, float] | None = None
            if op.get("wet_range"):
                wet_range = (float(op["wet_range"][0]), float(op["wet_range"][1]))
            elif op.get("song_scoped") or op.get("song"):
                s_obj = idx.find_song(op["song"]) if op.get("song") else default_song
                if not s_obj:
                    raise ValueError(
                        f"Op #{oi} ({kind}) requested song_scoped=True but no song was specified."
                    )
                wet_range = (float(s_obj["start_s"]), float(s_obj["end_s"]))
            is_scoped = (
                kind in ("insert_reaeq", "insert_jsfx") and wet_range is not None
            ) or kind in (
                "insert_vol_automation",
                "insert_parmenv",
                "edit_envelope_region",
                "set_zero_fades",
                "set_item_take_vol",
                "mute_with_fade",
                "bypass_with_fade",
            )
            binfo = blast_map.get(
                tidx, {"tier": "SONG-EXCLUSIVE", "song_count": 0, "total_songs": 0, "songs": []}
            )
            is_shared = binfo["tier"] in ("MASTER", "ALBUM-WIDE", "MULTI-SONG")
            if is_shared and not is_scoped and not allow_shared:
                raise BlastRadiusError(
                    f"BLOCKED op #{oi} ({kind}) on {tname}: track is {binfo['tier']} ({binfo['song_count']}/{binfo['total_songs']} songs). Use region-scoped automation or pass --allow-shared."
                )
            blast_checks.append(
                {
                    "op_index": oi,
                    "op": kind,
                    "track_idx": tidx,
                    "track": tname,
                    "tier": binfo["tier"],
                    "affected_songs": binfo["song_count"],
                    "guard_status": "SCOPED-SAFE"
                    if (is_shared and is_scoped)
                    else ("SAFE" if not is_shared else "SHARED-OVERRIDE"),
                }
            )
            _apply_single_op(
                idx,
                patcher,
                tmap,
                all_tids,
                oi,
                op,  # type: ignore[arg-type]
                tidx,
                tname,
                wet_range,
                default_song,
                inserted_fxs,
                applied_ops,
                _record_touch,
                plugins,
            )

        render_summary = None
        if recipe.get("render"):
            rcfg = recipe["render"]
            r_song = idx.find_song(rcfg["song"]) if rcfg.get("song") else default_song
            start_s = (
                float(rcfg["start_s"])
                if "start_s" in rcfg
                else (float(r_song["start_s"]) if r_song else 0.0)
            )
            end_s = (
                float(rcfg["end_s"])
                if "end_s" in rcfg
                else (float(r_song["end_s"]) if r_song else 0.0)
            )
            mode = str(rcfg.get("mode", "master"))
            sel_idxs = (
                [resolve_track(tmap, all_tids, str(x)) for x in rcfg["tracks"]]
                if rcfg.get("tracks") is not None
                else None
            )
            default_pat = (
                "$tracknumber_$track"
                if mode in ("stems", "via-master")
                else (r_song["name"] if r_song else "$project")
            )
            render_summary = patcher.configure_render(
                idx=idx,
                out_dir=str(rcfg["out_dir"]),
                pattern=str(rcfg.get("pattern", default_pat)),
                start_s=start_s,
                end_s=end_s,
                mode=mode,
                tail_ms=int(rcfg.get("tail_ms", 2000)),
                fmt=str(rcfg.get("fmt", "wav24")),
                selected_track_idxs=sel_idxs,
            )

        media_stats = (
            patcher.remap_media_paths(
                prefix_map=dict(recipe.get("remap_media") or {}),
                relative_media_root=recipe.get("remote_media_root"),
            )
            if (recipe.get("remap_media") or recipe.get("remote_media_root"))
            else {"remapped_absolute": 0, "absolutized_relative": 0}
        )
        written_path = str(patcher.save_copy(dst)) if not dry_run else None
        if dry_run and artist_fx_touches and not quiet:
            print(
                f"[artist_fx_touches] {len(artist_fx_touches)} pre-existing FX modified: "
                + ", ".join(
                    f"T{t['track_idx']}#{t['fx_slot']}:{t['fx_name']}({t['op']})"
                    for t in artist_fx_touches
                )
            )

    return {
        "src_rpp": str(src),
        "out_rpp": written_path or str(dst),
        "dry_run": dry_run,
        "edit_spans": len(patcher._edits),
        "ops_applied": applied_ops,
        "blast_checks": blast_checks,
        "artist_fx_touches": artist_fx_touches,
        "render_config": render_summary,
        "remapped_media_lines": media_stats["remapped_absolute"],
        "absolutized_relative_media_lines": media_stats["absolutized_relative"],
        "reaper_cli_command": build_reaper_cli_hint(dst),
    }


__all__ = [
    "SUPPORTED_RECIPE_OPS",
    "EditEnvelopeRegionOp",
    "EditSendOp",
    "InsertJsfxOp",
    "InsertReaEqOp",
    "PatchRecipe",
    "RecipeOp",
    "SetJsfxSlidersOp",
    "SetTrackVolOp",
    "apply_patch_recipe",
    "build_reaper_cli_hint",
    "expand_recipe_ops",
    "resolve_fx_on_track",
    "validate_recipe",
]
