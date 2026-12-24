"""Parameterized REAPER stem-freeze `.rpp` builder, manifest recorder, and frozen-mix assembler."""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, ProtectionPolicy
from ..rpp import RppIndex, RppPatcher, apply_patch_recipe, build_slim_clone, split_rpp_tokens, validate_rpp_balance
from .fingerprint import HygieneMismatchError, StaleFreezeError, check_freeze_status, compute_stem_fingerprints
from .freeze_plan import AutoDagPartitionStrategy, FreezePlan, FreezeStemTap, PartitionStrategy, is_fx_emulatable, new_guid


def strip_fx_matching(
    rpp_path: str | Path, out_path: str | Path, predicate: Callable[[dict[str, Any]], bool], *,
    policy: ProtectionPolicy | None = None, codecs: ChunkCodecRegistry | None = None,
) -> list[str]:
    """Remove FX slots matching `predicate(fx_row)` using exact BYPASS..next-slot byte spans."""
    rpp_p, stripped = Path(rpp_path).expanduser().resolve(), []
    with RppIndex(rpp_p) as idx:
        patcher = RppPatcher(rpp_p, policy=policy, codecs=codecs)
        meta, tmap = idx.get_meta(), idx.get_track_map()
        fx_by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for f in idx.get_fx():
            fx_by_t[int(f["track_idx"])].append(f)

        def _find_byp(fx_bs: int) -> int | None:
            ws = max(0, fx_bs - 180)
            pre = patcher._read_span(ws, fx_bs)
            if (pos := pre.rfind(b"BYPASS ")) < 0:
                return None
            return ws + (nl + 1 if (nl := pre.rfind(b"\n", 0, pos)) >= 0 else 0)

        for ti, flist in fx_by_t.items():
            flist.sort(key=lambda x: int(x["slot_idx"]))
            chain_end = int(meta.get("master_fx_byte_end") or 0) if ti == 0 else int(tmap[ti].get("fxchain_byte_end") or 0)
            if chain_end <= 0:
                continue
            closing_gt = patcher._line_start_of_closing_gt(chain_end)
            starts = [_find_byp(int(f["byte_start"])) for f in flist]
            for si, fx in enumerate(flist):
                if not predicate(fx) or (s_pos := starts[si]) is None:
                    continue
                e_pos = starts[si + 1] if (si + 1 < len(flist) and starts[si + 1] is not None) else closing_gt
                if e_pos > s_pos:
                    patcher.replace_span(s_pos, e_pos, b"")
                    stripped.append(f"T{ti}#{int(fx['slot_idx']) + 1} ({fx['name']})")
        patcher.save_copy(out_path)
    return stripped


def strip_fx_slots_from_block(block: bytes, drop_slots: set[int]) -> bytes:
    """Drop zero-based FX slot indices from a raw `<TRACK>` or project header byte block."""
    if not drop_slots:
        return block
    out, in_ch, depth, slot, skip = [], False, 0, -1, False
    for ln in block.splitlines(keepends=True):
        s = ln.strip()
        if not in_ch:
            out.append(ln)
            if s.startswith((b"<FXCHAIN", b"<MASTERFXLIST")):
                in_ch, depth, slot, skip = True, 1, -1, False
            continue
        if depth == 1 and s.startswith(b"BYPASS "):
            slot += 1; skip = slot in drop_slots
        if s.startswith(b"<"):
            depth += 1
            if not skip:
                out.append(ln)
        elif s == b">":
            depth -= 1
            if depth == 0:
                in_ch = skip = False; out.append(ln)
            elif not skip:
                out.append(ln)
        elif not skip:
            out.append(ln)
    return b"".join(out)


def build_tap_track_block(stem: FreezeStemTap | Mapping[str, Any], *, indent: str = "  ", eol: str = "\n") -> bytes:
    """Build a non-destructive pre-bus freeze tap `<TRACK>` block (`MAINSEND 0`, `SEL 1`)."""
    sid = stem.stem_id if isinstance(stem, FreezeStemTap) else str(stem["stem_id"])
    taps = [t.to_dict() for t in stem.taps] if isinstance(stem, FreezeStemTap) else list(stem["taps"])
    tg = new_guid()
    lines = [
        f"{indent}<TRACK {tg}", f'{indent}  NAME "{sid}"', f"{indent}  VOLPAN 1 0 -1 -1 1",
        f"{indent}  MUTESOLO 0 0 0", f"{indent}  IPHASE 0", f"{indent}  ISBUS 0 0",
        f"{indent}  SEL 1", f"{indent}  NCHAN 2", f"{indent}  FX 1", f"{indent}  TRACKID {tg}", f"{indent}  MAINSEND 0 0",
    ]
    lines.extend(
        f"{indent}  AUXRECV {int(tp['src_track']) - 1} {int(tp.get('mode', 0))} {10.0 ** (float(tp.get('vol_db', 0.0)) / 20.0):.14g} 0 0 0 0 {int(tp.get('src_chan', 0))} 0 -1:U 0 -1 ''"
        for tp in taps
    )
    lines.append(f"{indent}>")
    return (eol.join(lines) + eol).encode("utf-8")


def _build_wav_item_block(wav_path: str, pos_s: float, length_s: float, iid: int, *, indent: str = "    ", eol: str = "\n") -> bytes:
    ig, tkg = new_guid(), new_guid()
    lines = [
        f"{indent}<ITEM", f"{indent}  POSITION {pos_s:.6f}", f"{indent}  SNAPOFFS 0",
        f"{indent}  LENGTH {length_s:.6f}", f"{indent}  LOOP 0", f"{indent}  ALLTAKES 0",
        f"{indent}  FADEIN 1 0 0 1 0 0 0", f"{indent}  FADEOUT 1 0 0 1 0 0 0",
        f"{indent}  MUTE 0 0", f"{indent}  SEL 0", f"{indent}  IGUID {ig}", f"{indent}  IID {iid}",
        f'{indent}  NAME "{Path(wav_path).name}"', f"{indent}  VOLPAN 1 0 1 -1", f"{indent}  SOFFS 0 0",
        f"{indent}  PLAYRATE 1 1 0 -1 0 0.0025", f"{indent}  CHANMODE 0", f"{indent}  GUID {tkg}",
        f"{indent}  <SOURCE WAVE", f'{indent}    FILE "{wav_path}"', f"{indent}  >", f"{indent}>",
    ]
    return (eol.join(lines) + eol).encode("utf-8")


def build_stem_track_block(
    stem_id: str, wav_path: str, pos_s: float, length_s: float,
    isbus: tuple[int, int], mainsend: int, iid: int, *, eol: str = "\n",
) -> bytes:
    """Build a `<TRACK>` block holding a single frozen stem WAV item."""
    tg = new_guid()
    hdr = [
        f"  <TRACK {tg}", f'    NAME "[FROZEN] {stem_id}"', "    VOLPAN 1 0 -1 -1 1",
        "    MUTESOLO 0 0 0", "    IPHASE 0", f"    ISBUS {isbus[0]} {isbus[1]}",
        "    SEL 0", "    NCHAN 2", "    FX 1", f"    TRACKID {tg}", f"    MAINSEND {int(mainsend)} 0",
    ]
    return (eol.join(hdr) + eol).encode("utf-8") + _build_wav_item_block(wav_path, pos_s, length_s, iid, eol=eol) + f"  >{eol}".encode("utf-8")


def _group_fx_envs(envs: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    out: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for e in envs:
        if e.get("fx_id") is not None:
            out[int(e["fx_id"])].append(e)
    return out


def _is_op_baked_in_hygiene(op: Mapping[str, Any], baked_ops: Sequence[Mapping[str, Any]]) -> tuple[bool, str | None]:
    t, kind = op.get("track"), op.get("op")
    for bo in baked_ops:
        if bo.get("track") != t or kind != bo.get("op"):
            continue
        if kind == "set_track_vol":
            if abs(float(op.get("vol_db", 0.0)) - float(bo.get("vol_db", 0.0))) < 0.02:
                return True, None
            return False, f"Recipe sets T{t} vol={op.get('vol_db')} dB != baked {bo.get('vol_db')} dB"
        if kind == "set_fx_bypass" and op.get("fx") == bo.get("fx"):
            if bool(op.get("bypassed")) == bool(bo.get("bypassed")):
                return True, None
            return False, f"Recipe sets T{t} {op.get('fx')} bypassed={op.get('bypassed')} != baked {bo.get('bypassed')}"
    return False, None


def _rewrite_live_track(
    track_bytes: bytes, new_isbus: tuple[int, int], orig_to_new: Mapping[int, int],
    drop_fx: set[int], extra_sc: Sequence[tuple[int, int]], *, strip_items: bool = True,
) -> bytes:
    cleaned = strip_fx_slots_from_block(track_bytes, drop_fx)
    min_nc = max([2] + [dc + 2 for _, dc in extra_sc])
    lines, out, i = cleaned.splitlines(keepends=True), [], 0
    while i < len(lines):
        ln = lines[i]; st = ln.lstrip(b" \t")
        if strip_items and st.startswith(b"<ITEM"):
            depth, i = 1, i + 1
            while i < len(lines) and depth > 0:
                s = lines[i].strip()
                depth += 1 if s.startswith(b"<") else (-1 if s == b">" else 0)
                i += 1
            continue
        ind, eol = ln[: len(ln) - len(st)], (b"\r\n" if ln.endswith(b"\r\n") else b"\n")
        if st.startswith(b"ISBUS "):
            out.append(ind + f"ISBUS {new_isbus[0]} {new_isbus[1]}".encode("ascii") + eol)
        elif st.startswith(b"NCHAN "):
            toks = st.decode("ascii", errors="ignore").split()
            out.append(ind + f"NCHAN {max(int(toks[1]) if len(toks) >= 2 and toks[1].isdigit() else 2, min_nc)}".encode("ascii") + eol)
        elif st.startswith(b"AUXRECV "):
            toks = split_rpp_tokens(st.decode("utf-8", errors="replace"))
            if len(toks) >= 2 and toks[1].lstrip("-").isdigit() and (int(toks[1]) + 1) in orig_to_new:
                toks[1] = str(orig_to_new[int(toks[1]) + 1] - 1)
                out.append(ind + " ".join(toks).encode("utf-8") + eol)
        else:
            out.append(ln)
        i += 1
    res = b"".join(out)
    if extra_sc:
        cp = res.rfind(b">")
        res = res[:cp] + "".join(f"    AUXRECV {sn - 1} 0 1 0 0 0 0 0 {dc} -1:U 0 -1 ''\n" for sn, dc in extra_sc).encode("utf-8") + res[cp:]
    return res


def _compute_isbus_flags(entries: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    n = len(entries)
    return [
        (1, 1) if (dn := int(entries[i + 1]["depth"]) if i + 1 < n else 0) > (dc := int(entries[i]["depth"]))
        else ((2, dn - dc) if dn < dc else (0, 0))
        for i in range(n)
    ]


def _remap_recipe_ops(
    raw_recipe: Mapping[str, Any], orig_to_new: Mapping[int, int], parent_map: Mapping[int, int],
    hygiene: Sequence[Mapping[str, Any]], post_fx_strip: set[int],
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    new_ops, skipped, promoted = [], 0, []
    for op in raw_recipe.get("ops", []):
        is_baked, mismatch = _is_op_baked_in_hygiene(op, hygiene)
        if mismatch:
            raise HygieneMismatchError(mismatch)
        if is_baked:
            skipped += 1; continue
        oc, t_old = dict(op), op.get("track")
        if isinstance(t_old, int):
            if t_old not in orig_to_new:
                if str(oc.get("op")) == "insert_jsfx" and str(oc.get("js_path", "")).lower() == "utility/volume" and oc.get("wet_range"):
                    anc = parent_map.get(t_old, 0)
                    while anc and anc not in orig_to_new:
                        anc = parent_map.get(anc, 0)
                    if not (anc and anc in orig_to_new):
                        continue
                    oc["track"] = orig_to_new[anc]
                    promoted.append({"orig_track": t_old, "host_orig_track": anc, "op": oc.get("custom_name") or oc.get("op")})
                else:
                    continue
            else:
                oc["track"] = orig_to_new[t_old]
        if isinstance(oc.get("src_track"), int):
            if oc["src_track"] not in orig_to_new:
                raise ValueError(f"Recipe send references frozen/removed src_track T{oc['src_track']}: {op}")
            oc["src_track"] = orig_to_new[oc["src_track"]]
        if oc.get("op") == "set_fx_bypass" and t_old in post_fx_strip:
            skipped += 1; continue
        new_ops.append(oc)
    return new_ops, skipped, promoted


def build_freeze_rpp(
    rpp_path: str | Path, out_rpp: str | Path, *, out_dir: str | Path, song_query: str | None = None,
    start_s: float | None = None, end_s: float | None = None, plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None, freeze_dir: str | Path | None = None, only_stale: bool = False,
    stem_ids: Sequence[str] | None = None, hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    slim: bool = False, remote_media_root: str | None = None,
    strip_predicate: Callable[[dict[str, Any]], bool] | None = None,
    policy: ProtectionPolicy | None = None, plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Build a valid balanced `RENDER_STEMS=3` 32-bit float WAV stem export `.rpp`."""
    rpp_p = Path(rpp_path).expanduser().resolve()
    out_p, out_d = Path(out_rpp).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hygiene = [dict(op) for op in (hygiene_ops or ())]

    if only_stale:
        st = check_freeze_status(
            rpp_p, freeze_dir=freeze_dir or out_d.parent, song_query=song_query,
            start_s=start_s, end_s=end_s, plan=plan, strategy=strategy, hygiene_ops=hygiene, plugins=plugins,
        )
        live, target_ids = st["live_fingerprints"], list(st["stale_or_missing_ids"])
    else:
        live = compute_stem_fingerprints(
            rpp_p, song_query=song_query, start_s=start_s, end_s=end_s, plan=plan,
            strategy=strategy, hygiene_ops=hygiene, plugins=plugins,
        )
        target_ids = [sid for sid in (stem_ids or live["stems"].keys()) if sid in live["stems"] and live["stems"][sid]["is_active_in_song"]]

    if not target_ids:
        return {"song_name": live["song_name"], "skipped": True, "reason": "All active stems are already FRESH", "target_stems": []}

    work_rpp, tmps = rpp_p, []
    if slim:
        slim_tmp = out_p.parent / f".{out_p.stem}_slim_tmp.rpp"
        build_slim_clone(rpp_p, slim_tmp, song_query=song_query, strip_inactive_fx=True, strip_out_of_range_items=True, dry_run=False, policy=policy, codecs=codecs)
        work_rpp = slim_tmp; tmps.append(slim_tmp)
    if hygiene or remote_media_root:
        hyg_tmp = out_p.parent / f".{out_p.stem}_hyg_tmp.rpp"
        recipe: dict[str, Any] = {"ops": hygiene}
        if song_query:
            recipe["song"] = live["song_name"]
        if remote_media_root:
            recipe["remote_media_root"] = remote_media_root
        apply_patch_recipe(work_rpp, hyg_tmp, recipe, allow_shared=True, dry_run=False, policy=policy, plugins=plugins, codecs=codecs)
        work_rpp = hyg_tmp; tmps.append(hyg_tmp)
    stripped_fx: list[str] = []
    if strip_predicate is not None:
        clean_tmp = out_p.parent / f".{out_p.stem}_clean_tmp.rpp"
        stripped_fx = strip_fx_matching(work_rpp, clean_tmp, strip_predicate, policy=policy, codecs=codecs)
        work_rpp = clean_tmp; tmps.append(clean_tmp)

    with RppIndex(work_rpp) as idx:
        patcher = RppPatcher(work_rpp, policy=policy, codecs=codecs)
        patcher.configure_render(idx, out_dir=str(out_d), pattern="$track", start_s=float(live["start_s"]), end_s=float(live["end_s"]), mode="stems", tail_ms=0, fmt="wav32", selected_track_idxs=[999999])
        if (close_pos := work_rpp.read_bytes().rfind(b">")) < 0:
            raise ValueError(f"Invalid RPP missing closing '>': {work_rpp}")
        patcher.insert_at(close_pos, b"".join(build_tap_track_block(live["stems"][sid]) for sid in target_ids))
        patcher.save_copy(out_p)
    for tmp in tmps:
        if tmp.exists():
            tmp.unlink()

    validate_rpp_balance(out_p)
    pending_path = out_p.parent / f"{out_p.stem}_pending_manifest.json"
    pending_path.write_text(json.dumps(live, indent=2), encoding="utf-8")
    return {
        "song_name": live["song_name"], "out_rpp": str(out_p), "out_dir": str(out_d),
        "pending_manifest": str(pending_path), "num_stems": len(target_ids), "stem_ids": target_ids,
        "stripped_fx": stripped_fx, "start_s": live["start_s"], "end_s": live["end_s"],
    }


def record_freeze_manifest(
    rpp_path: str | Path, *, freeze_dir: str | Path, song_query: str | None = None,
    start_s: float | None = None, end_s: float | None = None, plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None, hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    only_stems: Sequence[str] | None = None, plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Validate rendered stem WAVs on disk and write/update content-addressed `manifest.json`."""
    live = compute_stem_fingerprints(rpp_path, song_query=song_query, start_s=start_s, end_s=end_s, plan=plan, strategy=strategy, hygiene_ops=hygiene_ops, plugins=plugins)
    fdir = Path(freeze_dir).expanduser().resolve()
    mp = fdir / "manifest.json"
    merged = dict((json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}).get("stems", {}))
    target_set = set(only_stems) if only_stems else set(live["stems"].keys())
    recorded, missing = [], []
    for sid, sinfo in live["stems"].items():
        if sid not in target_set:
            continue
        if not sinfo["is_active_in_song"]:
            merged[sid] = {**sinfo, "wav_path": None, "wav_size_bytes": 0}; continue
        wp = fdir / "stems" / f"{sid}.wav"
        if not wp.exists():
            missing.append(sid); continue
        wst = wp.stat()
        merged[sid] = {**sinfo, "wav_path": str(wp), "wav_size_bytes": int(wst.st_size), "wav_mtime_ns": int(wst.st_mtime_ns), "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
        recorded.append(sid)
    manifest = {
        "schema_version": 1, "source_rpp": live["source_rpp"], "song_name": live["song_name"],
        "song_slug": live["song_slug"], "start_s": live["start_s"], "end_s": live["end_s"],
        "duration_s": live["duration_s"], "updated_at_utc": datetime.now(timezone.utc).isoformat(), "stems": merged,
    }
    fdir.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest_path": str(mp), "recorded_stems": recorded, "missing_stems": missing}


def build_frozen_mix_rpp(
    rpp_path: str | Path, out_rpp: str | Path, *, stems_dir: str | Path | None = None,
    song_query: str | None = None, start_s: float | None = None, end_s: float | None = None,
    plan: FreezePlan | None = None, strategy: PartitionStrategy | None = None,
    freeze_dir: str | Path | None = None, recipe: Mapping[str, Any] | None = None,
    recipe_path: str | Path | None = None, allow_stale: bool = False, drop_non_emulatable: bool = True,
    frozen_post_fx_hosts: set[int] | frozenset[int] | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None, render_out_dir: str | None = None,
    render_pattern: str | None = None, policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None, codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Assemble a clean native frozen-mix `.rpp` from rendered pre-bus stems and live bus chains."""
    rpp_p, out_p = Path(rpp_path).expanduser().resolve(), Path(out_rpp).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hygiene = [dict(op) for op in (hygiene_ops or ())]
    eff_fdir = Path(freeze_dir).expanduser().resolve() if freeze_dir is not None else None
    sdir = Path(stems_dir).expanduser().resolve() if stems_dir is not None else ((eff_fdir / "stems") if eff_fdir else None)
    if sdir is None:
        raise ValueError("Either stems_dir or freeze_dir must be provided.")
    if eff_fdir is not None and not allow_stale:
        st = check_freeze_status(rpp_p, freeze_dir=eff_fdir, song_query=song_query, start_s=start_s, end_s=end_s, plan=plan, strategy=strategy, hygiene_ops=hygiene, plugins=plugins)
        if not st["all_fresh"]:
            bad = [f"{r['stem_id']}: {r['status']} ({', '.join(r['reasons'])})" for r in st["rows"] if r["status"] in ("STALE", "MISSING")]
            raise StaleFreezeError(f"Refusing to build frozen mix: {len(bad)} stem(s) STALE/MISSING:\n  - " + "\n  - ".join(bad))
    if plan is None:
        plan = (strategy if strategy is not None else AutoDagPartitionStrategy(plugins=plugins)).plan(rpp_p, start_s=start_s, end_s=end_s, song_query=song_query, plugins=plugins)

    raw = rpp_p.read_bytes()
    with RppIndex(rpp_p) as idx:
        tmap, fx_rows, envs = idx.get_track_map(), idx.get_fx(), idx.get_all_envelopes(active_only=True)
    drop_by_t: dict[int, set[int]] = defaultdict(set)
    if drop_non_emulatable:
        fx_envs = _group_fx_envs(envs)
        for fx in fx_rows:
            if not is_fx_emulatable(fx, fx_envs.get(int(fx["id"]), ()), plugins=plugins)[0]:
                drop_by_t[int(fx["track_idx"])].add(int(fx["slot_idx"]))

    header = strip_fx_slots_from_block(raw[: min(int(tr["byte_start"]) for tr in tmap.values()) if tmap else raw.rfind(b">")], drop_by_t.get(0, set()))
    rr_ln = f"  RENDER_RANGE 0 {plan.start_s:.6f} {plan.end_s:.6f} 0 0\n".encode("ascii")
    header = re.sub(rb"[ \t]*RENDER_RANGE [^\r\n]*\r?\n", rr_ln, header, count=1) if b"RENDER_RANGE " in header else (header[: (nl := header.find(b"\n") + 1)] + rr_ln + header[nl:])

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
            d += 1 if cur in live_set else 0; cur = int(tmap[cur]["parent_idx"] or 0)
        return d

    entries: list[dict[str, Any]] = []
    for ti in sorted(plan.live_buses):
        if ti in tmap:
            dh = _eff_depth(ti); entries.append({"kind": "live", "orig_idx": ti, "depth": dh})
            entries.extend({"kind": "stem", "stem": s, "depth": dh + 1, "mainsend": 1} for s in child_stems.get(ti, ()))
    entries.extend({"kind": "stem", "stem": s, "depth": 0, "mainsend": 1} for s in child_stems.get(0, ()))
    entries.extend({"kind": "stem", "stem": s, "depth": 0, "mainsend": 0} for s in sc_stems)

    orig_to_new: dict[int, int] = {0: 0}
    sc_by_dst: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ni, ent in enumerate(entries, start=1):
        if ent["kind"] == "live":
            orig_to_new[ent["orig_idx"]] = ni
        elif ent["stem"].dst_chan >= 2:
            sc_by_dst[ent["stem"].target_bus].append((ni, ent["stem"].dst_chan))

    blocks, iid = [], 1
    for ent, ib in zip(entries, _compute_isbus_flags(entries)):
        if ent["kind"] == "live":
            ti = int(ent["orig_idx"]); tr = tmap[ti]
            drop_set = set(drop_by_t.get(ti, set())) | ({int(f["slot_idx"]) for f in fx_rows if int(f["track_idx"]) == ti} if ti in post_fx_strip else set())
            blk = _rewrite_live_track(raw[int(tr["byte_start"]) : int(tr["byte_end"])], ib, orig_to_new, drop_set, sc_by_dst.get(ti, ()))
            if ti in direct_by_host:
                cp = blk.rfind(b">")
                blk = blk[:cp] + _build_wav_item_block(str(sdir / f"{direct_by_host[ti].stem_id}.wav"), plan.start_s, plan.duration_s, iid) + blk[cp:]
                iid += 1
            blocks.append(blk)
        else:
            st_obj = ent["stem"]
            blocks.append(build_stem_track_block(st_obj.stem_id, str(sdir / f"{st_obj.stem_id}.wav"), plan.start_s, plan.duration_s, ib, ent["mainsend"], iid))
            iid += 1

    raw_recipe = dict(recipe) if recipe is not None else (json.loads(Path(recipe_path).read_text(encoding="utf-8")) if recipe_path else None)
    base_out = out_p.parent / f".{out_p.stem}_base_tmp.rpp" if raw_recipe is not None else out_p
    base_out.write_bytes(header + b"".join(blocks) + b">\n")

    remapped_ops_applied, skipped_baked, promoted_ops = 0, 0, []
    if raw_recipe is not None:
        parent_map = {int(ti): int(tr["parent_idx"] or 0) for ti, tr in tmap.items()}
        new_ops, skipped_baked, promoted_ops = _remap_recipe_ops(raw_recipe, orig_to_new, parent_map, hygiene, post_fx_strip)
        remapped = {k: v for k, v in raw_recipe.items() if k != "remote_media_root"}
        remapped["ops"] = new_ops
        if render_out_dir or render_pattern:
            remapped["render"] = {"mode": "master", "out_dir": render_out_dir or str(out_p.parent / "renders"), "pattern": render_pattern or out_p.stem, "start_s": plan.start_s, "end_s": plan.end_s, "fmt": "wav24", "tail_ms": 2000}
        apply_patch_recipe(base_out, out_p, remapped, allow_shared=True, dry_run=False, policy=policy, plugins=plugins, codecs=codecs)
        remapped_ops_applied = len(new_ops)
        if base_out.exists():
            base_out.unlink()

    validate_rpp_balance(out_p)
    return {
        "out_rpp": str(out_p), "track_count": len(entries), "live_bus_count": len(plan.live_buses),
        "stem_count": sum(1 for e in entries if e["kind"] == "stem"),
        "orig_to_new": {str(k): v for k, v in sorted(orig_to_new.items())},
        "remapped_ops_applied": remapped_ops_applied, "skipped_baked_ops": skipped_baked,
        "promoted_child_ops": promoted_ops, "native_ready": bool(drop_non_emulatable),
    }


def render_local_from_frozen(
    stems_dir: str | Path, out_wav: str | Path, *, stem_ids: Sequence[str] | None = None,
    start_offset_s: float = 0.0, duration_s: float | None = None,
    master_jsfx_chain: Sequence[tuple[str, Sequence[float]]] | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Fast local offline mixdown of frozen WAV stems with optional JSFX master chain."""
    import numpy as np
    import soundfile as sf

    sdir = Path(stems_dir).expanduser().resolve()
    wavs = [w for w in ([sdir / f"{sid}.wav" for sid in stem_ids] if stem_ids else sorted(p for p in sdir.glob("*.wav") if p.is_file())) if w.exists()]
    if not wavs:
        raise FileNotFoundError(f"No frozen WAV stems found in {sdir}")
    info0 = sf.info(str(wavs[0]))
    sr, start_frame = int(info0.samplerate), int(round(start_offset_s * int(info0.samplerate)))
    n_frames = max(1, min(int(round(duration_s * sr)) if duration_s is not None else (info0.frames - start_frame), info0.frames - start_frame))
    t0, mix = time.monotonic(), np.zeros((n_frames, 2), dtype=np.float64)
    for wp in wavs:
        x, _ = sf.read(str(wp), start=start_frame, frames=n_frames, dtype="float64", always_2d=True)
        mix[: len(x)] += (np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x)[:, :2]
    if master_jsfx_chain:
        from ..render.ysfx import JSFXProcessor
        reg = plugins if plugins is not None else PluginRegistry.default()
        for js_path, sliders in master_jsfx_chain:
            proc = JSFXProcessor(str(reg.resolve_jsfx(js_path)), sr=sr)
            try:
                mix = proc.set_sliders(list(sliders)).process(mix, reset=True, compensate_pdc=True)
            finally:
                proc.close()
    out_p = Path(out_wav).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), mix.astype(np.float32), sr, subtype="PCM_24")
    return {"out_wav": str(out_p), "stems_summed": len(wavs), "duration_s": round(n_frames / sr, 3),
            "peak_dbfs": round(20.0 * math.log10(max(float(np.max(np.abs(mix))), 1e-12)), 2), "elapsed_s": round(time.monotonic() - t0, 3)}
