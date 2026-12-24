"""Parameterized REAPER stem-freeze `.rpp` builder, manifest recorder, and frozen-mix assembler."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, ProtectionPolicy
from ..rpp import (
    RppIndex,
    RppPatcher,
    apply_patch_recipe,
    build_slim_clone,
    validate_rpp_balance,
)
from .fingerprint import StaleFreezeError, check_freeze_status, compute_stem_fingerprints
from .freeze_blocks import (
    _build_wav_item_block,
    _compute_isbus_flags,
    _group_fx_envs,
    _remap_recipe_ops,
    _rewrite_live_track,
    build_stem_track_block,
    build_tap_track_block,
    strip_fx_matching,
    strip_fx_slots_from_block,
)
from .freeze_local import render_local_from_frozen
from .freeze_plan import (
    AutoDagPartitionStrategy,
    FreezePlan,
    FreezeStemTap,
    PartitionStrategy,
    is_fx_emulatable,
)


def build_freeze_rpp(
    rpp_path: str | Path,
    out_rpp: str | Path,
    *,
    out_dir: str | Path,
    song_query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None,
    freeze_dir: str | Path | None = None,
    only_stale: bool = False,
    stem_ids: Sequence[str] | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    slim: bool = False,
    remote_media_root: str | None = None,
    strip_predicate: Callable[[dict[str, Any]], bool] | None = None,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Build a valid balanced `RENDER_STEMS=3` 32-bit float WAV stem export `.rpp`."""
    rpp_p = Path(rpp_path).expanduser().resolve()
    out_p, out_d = Path(out_rpp).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hygiene = [dict(op) for op in (hygiene_ops or ())]

    if only_stale:
        st = check_freeze_status(
            rpp_p,
            freeze_dir=freeze_dir or out_d.parent,
            song_query=song_query,
            start_s=start_s,
            end_s=end_s,
            plan=plan,
            strategy=strategy,
            hygiene_ops=hygiene,
            plugins=plugins,
        )
        live, target_ids = st["live_fingerprints"], list(st["stale_or_missing_ids"])
    else:
        live = compute_stem_fingerprints(
            rpp_p,
            song_query=song_query,
            start_s=start_s,
            end_s=end_s,
            plan=plan,
            strategy=strategy,
            hygiene_ops=hygiene,
            plugins=plugins,
        )
        target_ids = [
            sid
            for sid in (stem_ids or live["stems"].keys())
            if sid in live["stems"] and live["stems"][sid]["is_active_in_song"]
        ]

    if not target_ids:
        return {
            "song_name": live["song_name"],
            "skipped": True,
            "reason": "All active stems are already FRESH",
            "target_stems": [],
        }

    work_rpp, tmps = rpp_p, []
    if slim:
        slim_tmp = out_p.parent / f".{out_p.stem}_slim_tmp.rpp"
        build_slim_clone(
            rpp_p,
            slim_tmp,
            song_query=song_query,
            strip_inactive_fx=True,
            strip_out_of_range_items=True,
            dry_run=False,
            policy=policy,
            codecs=codecs,
        )
        work_rpp = slim_tmp
        tmps.append(slim_tmp)
    if hygiene or remote_media_root:
        hyg_tmp = out_p.parent / f".{out_p.stem}_hyg_tmp.rpp"
        recipe: dict[str, Any] = {"ops": hygiene}
        if song_query:
            recipe["song"] = live["song_name"]
        if remote_media_root:
            recipe["remote_media_root"] = remote_media_root
        apply_patch_recipe(
            work_rpp,
            hyg_tmp,
            recipe,
            allow_shared=True,
            dry_run=False,
            policy=policy,
            plugins=plugins,
            codecs=codecs,
        )
        work_rpp = hyg_tmp
        tmps.append(hyg_tmp)
    stripped_fx: list[str] = []
    if strip_predicate is not None:
        clean_tmp = out_p.parent / f".{out_p.stem}_clean_tmp.rpp"
        stripped_fx = strip_fx_matching(
            work_rpp,
            clean_tmp,
            lambda fx: strip_predicate(dict(fx)),
            policy=policy,
            codecs=codecs,
        )
        work_rpp = clean_tmp
        tmps.append(clean_tmp)

    with RppIndex(work_rpp) as idx:
        patcher = RppPatcher(work_rpp, policy=policy, codecs=codecs)
        patcher.configure_render(
            idx,
            out_dir=str(out_d),
            pattern="$track",
            start_s=float(live["start_s"]),
            end_s=float(live["end_s"]),
            mode="stems",
            tail_ms=0,
            fmt="wav32",
            selected_track_idxs=[999999],
        )
        if (close_pos := work_rpp.read_bytes().rfind(b">")) < 0:
            raise ValueError(f"Invalid RPP missing closing '>': {work_rpp}")
        patcher.insert_at(
            close_pos, b"".join(build_tap_track_block(live["stems"][sid]) for sid in target_ids)
        )
        patcher.save_copy(out_p)
    for tmp in tmps:
        if tmp.exists():
            tmp.unlink()

    validate_rpp_balance(out_p)
    pending_path = out_p.parent / f"{out_p.stem}_pending_manifest.json"
    pending_path.write_text(json.dumps(live, indent=2), encoding="utf-8")
    return {
        "song_name": live["song_name"],
        "out_rpp": str(out_p),
        "out_dir": str(out_d),
        "pending_manifest": str(pending_path),
        "num_stems": len(target_ids),
        "stem_ids": target_ids,
        "stripped_fx": stripped_fx,
        "start_s": live["start_s"],
        "end_s": live["end_s"],
    }


def record_freeze_manifest(
    rpp_path: str | Path,
    *,
    freeze_dir: str | Path,
    song_query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    only_stems: Sequence[str] | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Validate rendered stem WAVs on disk and write/update content-addressed `manifest.json`."""
    live = compute_stem_fingerprints(
        rpp_path,
        song_query=song_query,
        start_s=start_s,
        end_s=end_s,
        plan=plan,
        strategy=strategy,
        hygiene_ops=hygiene_ops,
        plugins=plugins,
    )
    fdir = Path(freeze_dir).expanduser().resolve()
    mp = fdir / "manifest.json"
    merged = dict(
        (json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}).get("stems", {})
    )
    target_set = set(only_stems) if only_stems else set(live["stems"].keys())
    recorded, missing = [], []
    for sid, sinfo in live["stems"].items():
        if sid not in target_set:
            continue
        if not sinfo["is_active_in_song"]:
            merged[sid] = {**sinfo, "wav_path": None, "wav_size_bytes": 0}
            continue
        wp = fdir / "stems" / f"{sid}.wav"
        if not wp.exists():
            missing.append(sid)
            continue
        wst = wp.stat()
        merged[sid] = {
            **sinfo,
            "wav_path": str(wp),
            "wav_size_bytes": int(wst.st_size),
            "wav_mtime_ns": int(wst.st_mtime_ns),
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        recorded.append(sid)
    manifest = {
        "schema_version": 1,
        "source_rpp": live["source_rpp"],
        "song_name": live["song_name"],
        "song_slug": live["song_slug"],
        "start_s": live["start_s"],
        "end_s": live["end_s"],
        "duration_s": live["duration_s"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stems": merged,
    }
    fdir.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest_path": str(mp), "recorded_stems": recorded, "missing_stems": missing}


def build_frozen_mix_rpp(
    rpp_path: str | Path,
    out_rpp: str | Path,
    *,
    stems_dir: str | Path | None = None,
    song_query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None,
    freeze_dir: str | Path | None = None,
    recipe: Mapping[str, Any] | None = None,
    recipe_path: str | Path | None = None,
    allow_stale: bool = False,
    drop_non_emulatable: bool = True,
    frozen_post_fx_hosts: set[int] | frozenset[int] | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    render_out_dir: str | None = None,
    render_pattern: str | None = None,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Assemble a clean native frozen-mix `.rpp` from rendered pre-bus stems and live bus chains."""
    rpp_p, out_p = Path(rpp_path).expanduser().resolve(), Path(out_rpp).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hygiene = [dict(op) for op in (hygiene_ops or ())]
    eff_fdir = Path(freeze_dir).expanduser().resolve() if freeze_dir is not None else None
    sdir = (
        Path(stems_dir).expanduser().resolve()
        if stems_dir is not None
        else ((eff_fdir / "stems") if eff_fdir else None)
    )
    if sdir is None:
        raise ValueError("Either stems_dir or freeze_dir must be provided.")
    if eff_fdir is not None and not allow_stale:
        st = check_freeze_status(
            rpp_p,
            freeze_dir=eff_fdir,
            song_query=song_query,
            start_s=start_s,
            end_s=end_s,
            plan=plan,
            strategy=strategy,
            hygiene_ops=hygiene,
            plugins=plugins,
        )
        if not st["all_fresh"]:
            bad = [
                f"{r['stem_id']}: {r['status']} ({', '.join(r['reasons'])})"
                for r in st["rows"]
                if r["status"] in ("STALE", "MISSING")
            ]
            raise StaleFreezeError(
                f"Refusing to build frozen mix: {len(bad)} stem(s) STALE/MISSING:\n  - "
                + "\n  - ".join(bad)
            )
    if plan is None:
        plan = (
            strategy if strategy is not None else AutoDagPartitionStrategy(plugins=plugins)
        ).plan(rpp_p, start_s=start_s, end_s=end_s, song_query=song_query, plugins=plugins)

    raw = rpp_p.read_bytes()
    with RppIndex(rpp_p) as idx:
        tmap, fx_rows, envs = (
            idx.get_track_map(),
            idx.get_fx(),
            idx.get_all_envelopes(active_only=True),
        )
    drop_by_t: dict[int, set[int]] = defaultdict(set)
    if drop_non_emulatable:
        fx_envs = _group_fx_envs(envs)
        for fx in fx_rows:
            if not is_fx_emulatable(fx, fx_envs.get(int(fx["id"]), ()), plugins=plugins)[0]:
                drop_by_t[int(fx["track_idx"])].add(int(fx["slot_idx"]))

    header = strip_fx_slots_from_block(
        raw[: min(int(tr["byte_start"]) for tr in tmap.values()) if tmap else raw.rfind(b">")],
        drop_by_t.get(0, set()),
    )
    rr_ln = f"  RENDER_RANGE 0 {plan.start_s:.6f} {plan.end_s:.6f} 0 0\n".encode("ascii")
    header = (
        re.sub(rb"[ \t]*RENDER_RANGE [^\r\n]*\r?\n", rr_ln, header, count=1)
        if b"RENDER_RANGE " in header
        else (header[: (nl := header.find(b"\n") + 1)] + rr_ln + header[nl:])
    )

    live_set, post_fx_strip = set(plan.live_buses), set(frozen_post_fx_hosts or ())
    direct_by_host: dict[int, FreezeStemTap] = {}
    child_stems: dict[int, list[FreezeStemTap]] = defaultdict(list)
    sc_stems: list[FreezeStemTap] = []
    for st_obj in plan.stems:
        if st_obj.is_active_in_song:
            if st_obj.dst_chan >= 2 or st_obj.mount_mode == "sidechain_send":
                sc_stems.append(st_obj)
            elif st_obj.mount_mode == "direct_on_host":
                direct_by_host[st_obj.target_bus] = st_obj
            else:
                child_stems[st_obj.target_bus].append(st_obj)

    def _eff_depth(ti: int) -> int:
        d, cur = 0, int(tmap[ti]["parent_idx"] or 0)
        while cur:
            d += 1 if cur in live_set else 0
            cur = int(tmap[cur]["parent_idx"] or 0)
        return d

    entries: list[dict[str, Any]] = []
    for ti in sorted(plan.live_buses):
        if ti in tmap:
            dh = _eff_depth(ti)
            entries.append({"kind": "live", "orig_idx": ti, "depth": dh})
            entries.extend(
                {"kind": "stem", "stem": s, "depth": dh + 1, "mainsend": 1}
                for s in child_stems.get(ti, ())
            )
    entries.extend(
        {"kind": "stem", "stem": s, "depth": 0, "mainsend": 1} for s in child_stems.get(0, ())
    )
    entries.extend({"kind": "stem", "stem": s, "depth": 0, "mainsend": 0} for s in sc_stems)

    orig_to_new: dict[int, int] = {0: 0}
    sc_by_dst: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ni, ent in enumerate(entries, start=1):
        if ent["kind"] == "live":
            orig_to_new[ent["orig_idx"]] = ni
        elif ent["stem"].dst_chan >= 2:
            sc_by_dst[ent["stem"].target_bus].append((ni, ent["stem"].dst_chan))

    blocks, iid = [], 1
    for ent, ib in zip(entries, _compute_isbus_flags(entries), strict=True):
        if ent["kind"] == "live":
            ti = int(ent["orig_idx"])
            tr = tmap[ti]
            drop_set = set(drop_by_t.get(ti, set())) | (
                {int(f["slot_idx"]) for f in fx_rows if int(f["track_idx"]) == ti}
                if ti in post_fx_strip
                else set()
            )
            blk = _rewrite_live_track(
                raw[int(tr["byte_start"]) : int(tr["byte_end"])],
                ib,
                orig_to_new,
                drop_set,
                sc_by_dst.get(ti, ()),
            )
            if ti in direct_by_host:
                cp = blk.rfind(b">")
                blk = (
                    blk[:cp]
                    + _build_wav_item_block(
                        str(sdir / f"{direct_by_host[ti].stem_id}.wav"),
                        plan.start_s,
                        plan.duration_s,
                        iid,
                    )
                    + blk[cp:]
                )
                iid += 1
            blocks.append(blk)
        else:
            st_obj = ent["stem"]
            blocks.append(
                build_stem_track_block(
                    st_obj.stem_id,
                    str(sdir / f"{st_obj.stem_id}.wav"),
                    plan.start_s,
                    plan.duration_s,
                    ib,
                    ent["mainsend"],
                    iid,
                )
            )
            iid += 1

    raw_recipe = (
        dict(recipe)
        if recipe is not None
        else (json.loads(Path(recipe_path).read_text(encoding="utf-8")) if recipe_path else None)
    )
    base_out = out_p.parent / f".{out_p.stem}_base_tmp.rpp" if raw_recipe is not None else out_p
    base_out.write_bytes(header + b"".join(blocks) + b">\n")

    remapped_ops_applied, skipped_baked = 0, 0
    promoted_ops: list[dict[str, Any]] = []
    if raw_recipe is not None:
        parent_map = {int(ti): int(tr["parent_idx"] or 0) for ti, tr in tmap.items()}
        new_ops, skipped_baked, promoted_ops = _remap_recipe_ops(
            raw_recipe, orig_to_new, parent_map, hygiene, post_fx_strip
        )
        remapped = {k: v for k, v in raw_recipe.items() if k != "remote_media_root"}
        remapped["ops"] = new_ops
        if render_out_dir or render_pattern:
            remapped["render"] = {
                "mode": "master",
                "out_dir": render_out_dir or str(out_p.parent / "renders"),
                "pattern": render_pattern or out_p.stem,
                "start_s": plan.start_s,
                "end_s": plan.end_s,
                "fmt": "wav24",
                "tail_ms": 2000,
            }
        apply_patch_recipe(
            base_out,
            out_p,
            remapped,
            allow_shared=True,
            dry_run=False,
            policy=policy,
            plugins=plugins,
            codecs=codecs,
        )
        remapped_ops_applied = len(new_ops)
        if base_out.exists():
            base_out.unlink()

    validate_rpp_balance(out_p)
    return {
        "out_rpp": str(out_p),
        "track_count": len(entries),
        "live_bus_count": len(plan.live_buses),
        "stem_count": sum(1 for e in entries if e["kind"] == "stem"),
        "orig_to_new": {str(k): v for k, v in sorted(orig_to_new.items())},
        "remapped_ops_applied": remapped_ops_applied,
        "skipped_baked_ops": skipped_baked,
        "promoted_child_ops": promoted_ops,
        "native_ready": bool(drop_non_emulatable),
    }


__all__ = [
    "build_freeze_rpp",
    "build_frozen_mix_rpp",
    "build_stem_track_block",
    "build_tap_track_block",
    "record_freeze_manifest",
    "render_local_from_frozen",
    "strip_fx_matching",
    "strip_fx_slots_from_block",
]
