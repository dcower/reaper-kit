"""Policy- and codec-driven slim-clone and render-clone builders (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, PluginRegistry, ProtectionPolicy
from .blocks import make_muted_track_stub
from .indexer import RppIndex
from .patcher import RppPatcher
from .recipe import apply_patch_recipe
from .routing import active_track_closure
from .schema import FxDict


def strip_fx_slots(
    idx: RppIndex,
    patcher: RppPatcher,
    track_filter: set[int] | None,
    *,
    strip_inactive_fx: bool,
    strip_noop_meters: bool,
    policy: ProtectionPolicy | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> tuple[int, int]:
    """Strip inactive FX and/or codec-flagged no-op slots on Master & filtered tracks.

    Protects every FX slot with active envelopes, parameter modulation, or an explicit
    ``ProtectionPolicy`` match. No-op detection delegates strictly to ``ChunkCodecRegistry.is_noop``.
    """
    eff_policy = policy if policy is not None else patcher.policy
    eff_codecs = codecs if codecs is not None else patcher.codecs

    tmap = idx.get_track_map()
    meta = idx.get_meta()
    active_env_fx_ids = {
        e["fx_id"] for e in idx.get_all_envelopes(active_only=True) if e["fx_id"] is not None
    }
    pmod_fx_ids = {pm["fx_id"] for pm in idx.get_param_mods() if pm["fx_id"] is not None}
    protected_fx_ids = active_env_fx_ids | pmod_fx_ids

    fx_by_t: dict[int, list[FxDict]] = {}
    for f in idx.get_fx():
        ti = f["track_idx"]
        if track_filter is None or ti == 0 or ti in track_filter:
            fx_by_t.setdefault(ti, []).append(f)

    def _find_bypass_line_start(fx_byte_start: int) -> int | None:
        win_s = max(0, fx_byte_start - 180)
        pre = patcher._read_span(win_s, fx_byte_start)
        pos = pre.rfind(b"BYPASS ")
        if pos < 0:
            return None
        nl = pre.rfind(b"\n", 0, pos)
        return win_s + (nl + 1 if nl >= 0 else 0)

    stripped_inactive = 0
    stripped_noop = 0
    for ti, flist in fx_by_t.items():
        flist.sort(key=lambda x: x["slot_idx"])
        chain_end = (
            int(meta.get("master_fx_byte_end") or 0)
            if ti == 0
            else int(tmap[ti].get("fxchain_byte_end") or 0)
        )
        if chain_end <= 0:
            continue
        closing_line_start = patcher._line_start_of_closing_gt(chain_end)
        slot_starts = [_find_bypass_line_start(f["byte_start"]) for f in flist]
        for si, fx in enumerate(flist):
            has_env = fx["id"] in protected_fx_ids
            if has_env or eff_policy.is_fx_protected(ti, fx["slot_idx"] + 1, has_parmenv=False):
                continue
            noop = strip_noop_meters and eff_codecs.is_noop(idx.rpp_path, fx)
            inact = strip_inactive_fx and (not fx["is_active"])
            if not (noop or inact):
                continue
            s_pos = slot_starts[si]
            if s_pos is None:
                continue
            e_pos = (
                slot_starts[si + 1]
                if (si + 1 < len(flist) and slot_starts[si + 1] is not None)
                else closing_line_start
            )
            if e_pos is not None and e_pos > s_pos:
                patcher.replace_span(s_pos, e_pos, b"")
                if noop and fx["is_active"]:
                    stripped_noop += 1
                else:
                    stripped_inactive += 1
    return stripped_inactive, stripped_noop


def strip_noop_fx_rpp(
    rpp_path: str | Path,
    out_path: str | Path,
    *,
    policy: ProtectionPolicy | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Strip codec-classified no-op FX slots into a new ``.rpp`` file."""
    src = Path(rpp_path).expanduser().resolve()
    dst = Path(out_path).expanduser().resolve()
    eff_policy = policy if policy is not None else ProtectionPolicy()
    if eff_policy.no_overwrite_source and dst == src:
        raise ValueError(
            "Refusing to overwrite original .rpp in place — specify a new output path."
        )
    with RppIndex(src) as idx:
        patcher = RppPatcher(src, policy=eff_policy, codecs=codecs)
        _, stripped_noop = strip_fx_slots(
            idx,
            patcher,
            None,
            strip_inactive_fx=False,
            strip_noop_meters=True,
            policy=eff_policy,
            codecs=codecs,
        )
        patcher.save_copy(dst)
    return {"src_rpp": str(src), "out_rpp": str(dst), "stripped_noop_meters": stripped_noop}


def build_slim_clone(
    rpp_path: str | Path,
    out_path: str | Path,
    song_query: str | None = None,
    strip_inactive_fx: bool = True,
    strip_out_of_range_items: bool = True,
    pad_s: float = 10.0,
    remap_media: Mapping[str, str] | None = None,
    dry_run: bool = False,
    strip_noop_meters: bool = False,
    *,
    policy: ProtectionPolicy | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Build a lossless, track-index and folder-hierarchy preserving slim ``.rpp`` clone.

    - Unused tracks outside ``song_query`` become minimal muted stubs preserving ordinals,
      ``ISBUS`` folder deltas, and ``AUXRECV`` indices.
    - Out-of-range items on kept tracks are stripped outside ``[song_start - pad_s, song_end + pad_s]``.
    - Offline/bypassed FX (and optional codec-flagged no-op slots) with no active envelopes or
      modulations are removed.
    """
    eff_policy = policy if policy is not None else ProtectionPolicy()
    src = Path(rpp_path).expanduser().resolve()
    dst = Path(out_path).expanduser().resolve()
    if eff_policy.no_overwrite_source and dst == src:
        raise ValueError(
            "Refusing to overwrite original .rpp in place — specify a new output path."
        )
    if eff_policy.is_path_protected(dst):
        raise ValueError(f"Refusing to write to protected path: {dst}")

    with RppIndex(src) as idx:
        tracks = idx.get_tracks()
        patcher = RppPatcher(src, policy=eff_policy, codecs=codecs)

        if song_query:
            song = idx.find_song(song_query)
            st, en = float(song["start_s"]), float(song["end_s"])
            keep_set, _, _ = active_track_closure(idx, st, en)
            scope = song["name"]
        else:
            st, en = 0.0, 1e9
            keep_set = {t["idx"] for t in tracks if not t["effective_muted"]}
            scope = "ALL UNMUTED TRACKS"

        stubbed_tracks = 0
        stripped_items = 0
        stripped_fx = 0
        stripped_noop = 0

        for t in tracks:
            if t["idx"] not in keep_set:
                raw_t = patcher._read_span(t["byte_start"], t["byte_end"])
                patcher.replace_span(
                    t["byte_start"], t["byte_end"], make_muted_track_stub(raw_t, patcher.eol_bytes)
                )
                stubbed_tracks += 1

        if song_query and strip_out_of_range_items:
            for it in idx.get_items_in_range(0.0, 1e9, unmuted_only=False):
                if it["track_idx"] in keep_set and (
                    it["end_s"] < st - pad_s or it["pos_s"] > en + pad_s
                ):
                    patcher.replace_span(it["byte_start"], it["byte_end"], b"")
                    stripped_items += 1

        if strip_inactive_fx or strip_noop_meters:
            stripped_fx, stripped_noop = strip_fx_slots(
                idx,
                patcher,
                keep_set,
                strip_inactive_fx=strip_inactive_fx,
                strip_noop_meters=strip_noop_meters,
                policy=eff_policy,
                codecs=codecs,
            )

        remapped = 0
        if remap_media:
            existing = sorted(patcher._edits, key=lambda e: (e[0], e[1]))
            pairs = [(k.encode("utf-8"), v.encode("utf-8")) for k, v in remap_media.items() if k]
            ex_i = 0
            with open(src, "rb") as f:
                off = 0
                for raw_ln in f:
                    ln_len = len(raw_ln)
                    while ex_i < len(existing) and existing[ex_i][1] <= off:
                        ex_i += 1
                    overlaps = (
                        ex_i < len(existing)
                        and existing[ex_i][0] < off + ln_len
                        and existing[ex_i][1] > off
                    )
                    if not overlaps and raw_ln.lstrip(b" \t").startswith(b"FILE "):
                        new_ln = raw_ln
                        for old_b, new_b in pairs:
                            if old_b in new_ln:
                                new_ln = new_ln.replace(old_b, new_b)
                        if new_ln != raw_ln:
                            patcher.replace_span(off, off + ln_len, new_ln)
                            remapped += 1
                    off += ln_len

        src_mb = round(src.stat().st_size / 1048576.0, 2)
        out_mb = src_mb
        if not dry_run:
            written = patcher.save_copy(dst)
            out_mb = round(written.stat().st_size / 1048576.0, 2)

    return {
        "src_rpp": str(src),
        "out_rpp": str(dst),
        "scope": scope,
        "dry_run": dry_run,
        "kept_tracks": len(keep_set),
        "stubbed_tracks": stubbed_tracks,
        "stripped_items": stripped_items,
        "stripped_inactive_fx": stripped_fx,
        "stripped_noop_meters": stripped_noop,
        "remapped_media_lines": remapped,
        "src_mb": src_mb,
        "out_mb": out_mb,
        "saved_mb": round(max(0.0, src_mb - out_mb), 2),
        "saved_pct": round(100.0 * max(0.0, src_mb - out_mb) / max(src_mb, 1e-6), 1),
    }


def prepare_render_clone(
    rpp_path: str | Path,
    out_path: str | Path,
    song_query: str,
    out_dir: str,
    mode: str = "master",
    tracks: Sequence[str | int] | None = None,
    pattern: str | None = None,
    fmt: str = "wav24",
    tail_ms: int = 2000,
    start_s: float | None = None,
    end_s: float | None = None,
    remap_media: Mapping[str, str] | None = None,
    remote_media_root: str | None = None,
    dry_run: bool = False,
    *,
    policy: ProtectionPolicy | None = None,
    plugins: PluginRegistry | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Create a standalone render-ready ``.rpp`` clone for local or remote REAPER rendering."""
    render_spec: dict[str, Any] = {
        "song": song_query,
        "mode": mode,
        "out_dir": out_dir,
        "fmt": fmt,
        "tail_ms": tail_ms,
    }
    if tracks is not None:
        render_spec["tracks"] = list(tracks)
    if pattern is not None:
        render_spec["pattern"] = pattern
    if start_s is not None:
        render_spec["start_s"] = start_s
    if end_s is not None:
        render_spec["end_s"] = end_s

    recipe: dict[str, Any] = {"song": song_query, "ops": [], "render": render_spec}
    if remap_media:
        recipe["remap_media"] = dict(remap_media)
    if remote_media_root:
        recipe["remote_media_root"] = remote_media_root
    return apply_patch_recipe(
        rpp_path,
        out_path,
        recipe,
        allow_shared=False,
        dry_run=dry_run,
        policy=policy,
        plugins=plugins,
        codecs=codecs,
    )


_strip_fx_slots = strip_fx_slots

__all__ = ["build_slim_clone", "prepare_render_clone", "strip_fx_slots", "strip_noop_fx_rpp"]
