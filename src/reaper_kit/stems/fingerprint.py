"""Content-addressed per-stem SHA-256 fingerprinting and staleness tracking."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import PluginRegistry
from ..rpp import EnvelopeDict, FxDict, ItemDict, RppIndex, SendDict, read_envelope_points
from .freeze_plan import AutoDagPartitionStrategy, FreezePlan, PartitionStrategy, slugify

REASON_LABELS: dict[str, str] = {
    "tempo_region": "tempo_changed",
    "routing": "send_edit",
    "fx": "fx_edit",
    "env": "env_edit",
    "items": "item_edit",
    "media": "media_file_changed",
    "profile": "profile_changed",
}

_VOLATILE_FX_RE = re.compile(rb"^[ \t]*(?:FLOATPOS|WNDRECT|SHOW)[ \t].*$", re.MULTILINE)
_VOLATILE_ITEM_SEL_RE = re.compile(rb"^[ \t]*SEL[ \t]+\d+[ \t]*$", re.MULTILINE)
_SOURCE_FILE_RE = re.compile(rb'^[ \t]*FILE[ \t]+(?:"([^"]+)"|(\S+))', re.MULTILINE)
_IPHASE_RE = re.compile(rb"^[ \t]*IPHASE[ \t]+(\d+)", re.MULTILINE)


class StaleFreezeError(RuntimeError):
    """Raised when an operation requires fresh stems but detects STALE or MISSING entries."""


class HygieneMismatchError(RuntimeError):
    """Raised when a recipe contradicts a source-hygiene op already baked into frozen stems."""


def _sha256_hex(chunks: Sequence[bytes]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def _extract_tempo_bytes(rpp_bytes: bytes) -> bytes:
    """Extract canonical project TEMPO + `<TEMPOENVEX ... >` bytes from the RPP header."""
    parts: list[bytes] = []
    first_tr = rpp_bytes.find(b"\n  <TRACK")
    hdr = rpp_bytes[: min(len(rpp_bytes), 262144) if first_tr == -1 else first_tr]
    parts.extend(
        m.group(0).strip() for m in re.finditer(rb"^[ \t]*TEMPO[ \t].*$", hdr, re.MULTILINE)
    )
    if (t0 := hdr.find(b"<TEMPOENVEX")) != -1:
        depth, blk = 0, []
        for ln in hdr[t0:].splitlines(keepends=True):
            s = ln.strip()
            depth += 1 if s.startswith(b"<") else (-1 if s == b">" else 0)
            blk.append(s)
            if depth == 0:
                break
        parts.append(b"\n".join(blk))
    return b"\n".join(parts)


def _canonicalize_item_bytes(raw: bytes) -> bytes:
    return _VOLATILE_ITEM_SEL_RE.sub(b"", raw.replace(b"\r\n", b"\n"))


def _canonicalize_fx_bytes(raw: bytes) -> bytes:
    return _VOLATILE_FX_RE.sub(b"", raw.replace(b"\r\n", b"\n"))


def _extract_track_header_phase(rpp_bytes: bytes, track_row: Mapping[str, Any]) -> int:
    head = rpp_bytes[
        int(track_row["byte_start"]) : min(
            int(track_row["byte_end"]), int(track_row["byte_start"]) + 1500
        )
    ]
    return int(m.group(1)) if (m := _IPHASE_RE.search(head)) else 0


def get_freeze_dir(song_name: str, freeze_root: str | Path) -> Path:
    """Resolve the per-song freeze directory under `freeze_root`."""
    return Path(freeze_root).expanduser().resolve() / slugify(song_name, fallback="song")


def compute_stem_fingerprints(
    rpp_path: str | Path,
    *,
    song_query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    pre_roll_s: float = 10.0,
    cache_dir: str | Path | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Compute exact 7-component SHA-256 hashes per stem using `RppIndex` byte spans."""
    t0 = time.monotonic()
    rpp_p = Path(rpp_path).expanduser().resolve()
    rpp_bytes = rpp_p.read_bytes()
    hygiene = [dict(op) for op in (hygiene_ops or ())]

    if plan is None:
        strat = strategy if strategy is not None else AutoDagPartitionStrategy(plugins=plugins)
        plan = strat.plan(
            rpp_p,
            start_s=start_s,
            end_s=end_s,
            song_query=song_query,
            cache_dir=cache_dir,
            plugins=plugins,
        )

    s0, s1 = float(plan.start_s), float(plan.end_s)
    win_start = max(0.0, s0 - float(pre_roll_s))

    with RppIndex(rpp_p, cache_dir=cache_dir) as idx:
        tmap, all_sends, all_fx = idx.get_track_map(), idx.get_sends(), idx.get_fx()
        all_items, all_envs = (
            idx.get_items_in_range(win_start, s1),
            idx.get_all_envelopes(active_only=False),
        )

    sends_by_dst: dict[int, list[SendDict]] = {}
    fx_by_track: dict[int, list[FxDict]] = {}
    items_by_track: dict[int, list[ItemDict]] = {}
    envs_by_track: dict[int, list[EnvelopeDict]] = {}
    for s in all_sends:
        sends_by_dst.setdefault(int(s["dst_idx"]), []).append(s)
    for f in all_fx:
        fx_by_track.setdefault(int(f["track_idx"]), []).append(f)
    for it in all_items:
        items_by_track.setdefault(int(it["track_idx"]), []).append(it)
    for e in all_envs:
        envs_by_track.setdefault(int(e["track_idx"]), []).append(e)

    region_tempo_hash = _sha256_hex(
        [f"{s0:.6f}:{s1:.6f}".encode("ascii"), b"\n", _extract_tempo_bytes(rpp_bytes)]
    )
    media_cache: dict[str, tuple[str, int, int]] = {}

    def _stat_media(raw_file: str) -> tuple[str, int, int]:
        if raw_file not in media_cache:
            p = Path(raw_file)
            rp = p if p.is_absolute() else (rpp_p.parent / p).resolve()
            if rp.exists():
                st = rp.stat()
                media_cache[raw_file] = (str(rp), int(st.st_size), int(st.st_mtime_ns))
            else:
                media_cache[raw_file] = (str(rp), -1, -1)
        return media_cache[raw_file]

    stems_out: dict[str, dict[str, Any]] = {}
    for sp in plan.stems:
        dep_set = set(sp.dep_tracks)
        prefader_hosts = (
            {tp.src_track for tp in sp.taps if tp.mode == 3}
            if not sp.include_tap_track_post_fx
            else set()
        )

        routing_chunks = [
            f"TAP:{tp.src_track}:{tp.mode}:{tp.src_chan}:{tp.vol_db:.4f}\n".encode("ascii")
            for tp in sp.taps
        ]
        fx_chunks: list[bytes] = []
        env_chunks: list[bytes] = []
        item_chunks: list[bytes] = []
        media_entries: dict[str, tuple[str, int, int]] = {}
        item_count = 0

        for ti in sp.dep_tracks:
            if (tr := tmap.get(ti)) is not None:
                iph = _extract_track_header_phase(rpp_bytes, tr)
                if ti in prefader_hosts:
                    routing_chunks.append(
                        f"TR:{ti}:p={tr['parent_idx']}:m={tr['muted']}:em={tr['effective_muted']}:ph={iph}:fxe={tr['fx_enabled']}\n".encode(
                            "ascii"
                        )
                    )
                else:
                    routing_chunks.append(
                        f"TR:{ti}:p={tr['parent_idx']}:ms={tr['mainsend']}:m={tr['muted']}:em={tr['effective_muted']}:"
                        f"v={tr['vol_lin']:.8g}:pan={tr['pan']:.6g}:w={tr['width']:.6g}:ph={iph}:fxe={tr['fx_enabled']}\n".encode(
                            "ascii"
                        )
                    )
                routing_chunks.extend(
                    f"SND:{s['src_idx']}->{s['dst_idx']}:m={s['mode']}:v={s['vol_lin']:.8g}:"
                    f"p={s['pan']:.6g}:mu={s['muted']}:ch={s['src_chan']}->{s['dst_chan']}\n".encode(
                        "ascii"
                    )
                    for s in sorted(
                        sends_by_dst.get(ti, []),
                        key=lambda x: (x["src_idx"], x["src_chan"], x["dst_chan"]),
                    )
                )
            for f in sorted(fx_by_track.get(ti, []), key=lambda x: x["slot_idx"]):
                fx_chunks.append(
                    f"FX:{ti}#{f['slot_idx']}:byp={f['bypassed']}:off={f['offline']}:wet={f['wet']:.6g}\n".encode(
                        "ascii"
                    )
                )
                fx_chunks.append(
                    _canonicalize_fx_bytes(rpp_bytes[int(f["byte_start"]) : int(f["byte_end"])])
                    + b"\n"
                )
            for e in sorted(
                envs_by_track.get(ti, []),
                key=lambda x: (x["env_type"], x["param_idx"] or "", x["byte_start"]),
            ):
                if ti in prefader_hosts and e["env_type"] in (
                    "VOLENV",
                    "VOLENV2",
                    "PANENV",
                    "PANENV2",
                    "WIDTHENV",
                    "WIDTHENV2",
                ):
                    continue
                pts = read_envelope_points(rpp_p, int(e["byte_start"]), int(e["byte_end"]))
                entry_pt, in_pts = None, []
                for pt in pts:
                    if pt[0] < win_start:
                        entry_pt = pt
                    elif pt[0] <= s1 + 1e-6:
                        in_pts.append(pt)
                if sel_pts := ([entry_pt] if entry_pt is not None else []) + in_pts:
                    env_chunks.append(
                        f"ENV:{ti}:{e['env_type']}:{e['param_idx']}:{e['active']}:{';'.join(f'{p[0]:.6f},{p[1]:.8g},{p[2]}' for p in sel_pts)}\n".encode(
                            "ascii"
                        )
                    )
            for it in sorted(
                items_by_track.get(ti, []), key=lambda x: (x["pos_s"], x["byte_start"])
            ):
                item_count += 1
                raw_it = rpp_bytes[int(it["byte_start"]) : int(it["byte_end"])]
                item_chunks.append(
                    f"IT:{ti}:\n".encode("ascii") + _canonicalize_item_bytes(raw_it) + b"\n"
                )
                for fm in _SOURCE_FILE_RE.finditer(raw_it):
                    if fn_b := fm.group(1) or fm.group(2):
                        fn = fn_b.decode("utf-8", errors="replace")
                        media_entries[fn] = _stat_media(fn)

        stem_hygiene = [op for op in hygiene if op.get("track") in dep_set]
        comp = {
            "tempo_region": region_tempo_hash,
            "routing": _sha256_hex(routing_chunks),
            "fx": _sha256_hex(fx_chunks),
            "env": _sha256_hex(env_chunks),
            "items": _sha256_hex(item_chunks),
            "media": _sha256_hex(
                [
                    f"MEDIA:{k}=>{v[0]}|sz={v[1]}|mt={v[2]}\n".encode()
                    for k, v in sorted(media_entries.items())
                ]
            ),
            "profile": _sha256_hex(
                [
                    json.dumps(
                        {
                            "stem_id": sp.stem_id,
                            "target_bus": sp.target_bus,
                            "dst_chan": sp.dst_chan,
                            "mount_mode": sp.mount_mode,
                            "hygiene_ops": stem_hygiene,
                        },
                        sort_keys=True,
                    ).encode("utf-8")
                ]
            ),
        }
        stems_out[sp.stem_id] = {
            "stem_id": sp.stem_id,
            "category": sp.category,
            "target_bus": sp.target_bus,
            "dst_chan": sp.dst_chan,
            "mount_mode": sp.mount_mode,
            "is_active_in_song": sp.is_active_in_song,
            "taps": [tp.to_dict() for tp in sp.taps],
            "direct_tracks": list(sp.direct_tracks),
            "dep_tracks": list(sp.dep_tracks),
            "item_count": item_count,
            "media_file_count": len(media_entries),
            "baked_hygiene_ops": stem_hygiene,
            "components": comp,
            "stem_sha256": _sha256_hex([json.dumps(comp, sort_keys=True).encode("ascii")]),
            "notes": sp.notes,
        }

    song_label = plan.song_name or song_query or rpp_p.stem
    return {
        "schema_version": 1,
        "source_rpp": str(rpp_p),
        "song_name": song_label,
        "song_slug": slugify(song_label, fallback="song"),
        "start_s": s0,
        "end_s": s1,
        "duration_s": round(s1 - s0, 6),
        "live_buses": list(plan.live_buses),
        "partition_audit": {
            "total_stems": len(plan.stems),
            "active_stems_in_song": sum(1 for s in plan.stems if s.is_active_in_song),
            "unmapped_active_tracks": list(plan.unmapped_tracks),
            "double_counted_tracks": list(plan.double_counted_tracks),
            "master_non_emulatable_fx": list(plan.master_non_emulatable_fx),
        },
        "stems": stems_out,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def diff_manifest_stems(
    live_fingerprints: Mapping[str, Any],
    saved_manifest: Mapping[str, Any] | None,
    freeze_dir: str | Path,
) -> dict[str, Any]:
    """Diff live stem fingerprints against a saved manifest and on-disk WAV files."""
    fdir = Path(freeze_dir).expanduser().resolve()
    saved_stems = (saved_manifest or {}).get("stems", {})
    rows: list[dict[str, Any]] = []
    counts = {"FRESH": 0, "EMPTY_IN_SONG": 0, "MISSING": 0, "STALE": 0}
    for sid, linfo in live_fingerprints["stems"].items():
        wav_path = fdir / "stems" / f"{sid}.wav"
        if not linfo["is_active_in_song"]:
            status, reasons = "EMPTY_IN_SONG", []
        elif sid not in saved_stems or not wav_path.exists():
            status, reasons = "MISSING", ["wav_missing" if sid in saved_stems else "not_frozen"]
        else:
            sinfo = saved_stems[sid]
            if sinfo.get("stem_sha256") == linfo["stem_sha256"]:
                if sinfo.get("wav_size_bytes") and int(wav_path.stat().st_size) != int(
                    sinfo["wav_size_bytes"]
                ):
                    status, reasons = "STALE", ["frozen_wav_modified"]
                else:
                    status, reasons = "FRESH", []
            else:
                sc, lc = sinfo.get("components", {}), linfo["components"]
                status = "STALE"
                reasons = [lbl for k, lbl in REASON_LABELS.items() if sc.get(k) != lc.get(k)] or [
                    "hash_mismatch"
                ]
        counts[status] += 1
        rows.append(
            {
                "stem_id": sid,
                "category": linfo["category"],
                "status": status,
                "reasons": reasons,
                "target_bus": linfo["target_bus"],
                "items": linfo["item_count"],
                "media_files": linfo["media_file_count"],
                "wav_path": str(wav_path),
                "stem_sha256": linfo["stem_sha256"][:12],
            }
        )
    return {
        "song_name": live_fingerprints["song_name"],
        "source_rpp": live_fingerprints["source_rpp"],
        "freeze_dir": str(fdir),
        "manifest_exists": saved_manifest is not None,
        "elapsed_s": live_fingerprints.get("elapsed_s", 0.0),
        "partition_audit": live_fingerprints["partition_audit"],
        "counts": counts,
        "all_fresh": (counts["MISSING"] == 0 and counts["STALE"] == 0),
        "stale_or_missing_ids": [r["stem_id"] for r in rows if r["status"] in ("STALE", "MISSING")],
        "rows": rows,
        "live_fingerprints": dict(live_fingerprints),
    }


def check_freeze_status(
    rpp_path: str | Path,
    *,
    freeze_dir: str | Path | None = None,
    freeze_root: str | Path | None = None,
    song_query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    plan: FreezePlan | None = None,
    strategy: PartitionStrategy | None = None,
    hygiene_ops: Sequence[Mapping[str, Any]] | None = None,
    cache_dir: str | Path | None = None,
    plugins: PluginRegistry | None = None,
) -> dict[str, Any]:
    """Compare live source `.rpp` + media fingerprints against saved `manifest.json` + WAVs."""
    live = compute_stem_fingerprints(
        rpp_path,
        song_query=song_query,
        start_s=start_s,
        end_s=end_s,
        plan=plan,
        strategy=strategy,
        hygiene_ops=hygiene_ops,
        cache_dir=cache_dir,
        plugins=plugins,
    )
    if freeze_dir is not None:
        fdir = Path(freeze_dir).expanduser().resolve()
    elif freeze_root is not None:
        fdir = get_freeze_dir(live["song_name"], freeze_root)
    else:
        raise ValueError("Either freeze_dir or freeze_root must be provided.")
    mp = fdir / "manifest.json"
    return diff_manifest_stems(
        live, json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None, fdir
    )


def format_status_table(status: Mapping[str, Any]) -> str:
    """Format a compact human-readable table summarizing stem freshness."""
    c, pa = status["counts"], status["partition_audit"]
    lines = [
        (
            f"=== Stem Freeze Status: {status['song_name']} ({status['elapsed_s']:.2f}s) | "
            f"FRESH={c['FRESH']} STALE={c['STALE']} MISSING={c['MISSING']} EMPTY={c['EMPTY_IN_SONG']} | "
            f"Unmapped={len(pa['unmapped_active_tracks'])} DoubleCount={len(pa['double_counted_tracks'])} ==="
        ),
        f"Source RPP : {status['source_rpp']}",
        f"Freeze Dir : {status['freeze_dir']}",
        f"{'Stem ID':26s} {'Cat':12s} {'Bus':>4s} {'Items':>5s} {'Media':>5s} {'SHA':12s} Status",
        "-" * 88,
    ]
    for r in status["rows"]:
        rsn = f" ({', '.join(r['reasons'])})" if r["reasons"] else ""
        lines.append(
            f"{r['stem_id'][:26]:26s} {r['category'][:12]:12s} T{r['target_bus']:<3d} {r['items']:5d} {r['media_files']:5d} {r['stem_sha256']:12s} {r['status']}{rsn}"
        )
    return "\n".join(lines)
