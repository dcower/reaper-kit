"""Pure-stdlib REAPER project (.rpp) & disk media bloat analyzer and sync manifest generator."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .indexer import RppIndex
from .schema import ItemDict, TrackDict
from .tokens import split_rpp_tokens

AUDIO_EXTS = frozenset(
    {".wav", ".wave", ".flac", ".mp3", ".aif", ".aiff", ".ogg", ".m4a", ".wv", ".opus"}
)

_STOCK_JSFX_PREFIXES = (
    "utility/",
    "guitar/",
    "sstillwell/",
    "schwa/",
    "loser/",
    "midi/",
    "delay/",
    "filters/",
    "liteon/",
)
_COCKOS_FAMILIES: tuple[tuple[str, str], ...] = (
    ("reaeq", "ReaEQ"),
    ("reacomp", "ReaComp"),
    ("reaxcomp", "ReaXcomp"),
    ("reagate", "ReaGate"),
    ("reafir", "ReaFir"),
    ("reatune", "ReaTune"),
)
_VENDOR_PAREN_RE = re.compile(r"\(([^()]+)\)\s*$")
_FMT_PREFIX_RE = re.compile(r"^(?:VST3?i?|AUi?|CLAPi?|DXi?):\s*", re.IGNORECASE)


def _mb(nbytes: int) -> float:
    return round(nbytes / 1048576.0, 2)


def _plugin_family(name: str) -> str:
    """Classify a plugin into a generic family label without commercial vendor tables."""
    clean = (name or "").strip()
    low = clean.lower()
    for key, label in _COCKOS_FAMILIES:
        if key in low:
            return label
    if clean.startswith(_STOCK_JSFX_PREFIXES) or low.startswith("js:"):
        return "JSFX"
    vm = _VENDOR_PAREN_RE.search(clean)
    if vm:
        vendor = vm.group(1).strip()
        if vendor:
            return vendor[:32]
    stripped = _FMT_PREFIX_RE.sub("", clean)
    return stripped[:32] if stripped else "Unknown"


def _scan_all_rpp_file_refs(rpp_path: Path) -> set[str]:
    """Stream the .rpp for every FILE reference across all takes (active and inactive)."""
    refs: set[str] = set()
    rpp_dir = rpp_path.parent
    with open(rpp_path, "rb") as f:
        for raw_ln in f:
            s = raw_ln.lstrip(b" \t")
            if not s.startswith(b"FILE "):
                continue
            toks = split_rpp_tokens(s.decode("utf-8", errors="replace").strip())
            if len(toks) >= 2 and toks[1]:
                fn = toks[1]
                fp = Path(fn) if os.path.isabs(fn) else (rpp_dir / fn)
                try:
                    refs.add(str(fp.resolve()))
                except OSError:
                    refs.add(str(fp))
    return refs


def _compute_active_closure(
    idx: RppIndex,
    start_s: float,
    end_s: float,
) -> tuple[set[int], dict[int, list[ItemDict]]]:
    """Self-contained pure-stdlib active track + folder/send routing closure."""
    tmap = idx.get_track_map()
    items = idx.get_items_in_range(start_s, end_s, unmuted_only=True)
    items_by_track: dict[int, list[ItemDict]] = defaultdict(list)
    active: set[int] = set()
    for it in items:
        ti = int(it["track_idx"])
        t = tmap.get(ti)
        if t and not t["effective_muted"]:
            items_by_track[ti].append(it)
            active.add(ti)

    sends_by_src: dict[int, list[int]] = defaultdict(list)
    for s in idx.get_sends():
        if not s["muted"]:
            sends_by_src[int(s["src_idx"])].append(int(s["dst_idx"]))

    queue = list(active)
    seen: set[int] = set()
    while queue:
        ti = queue.pop()
        if ti <= 0 or ti in seen or ti not in tmap:
            continue
        seen.add(ti)
        t = tmap[ti]
        if t["effective_muted"]:
            continue
        active.add(ti)
        p = int(t["parent_idx"] or 0)
        if p > 0 and p not in seen:
            queue.append(p)
        queue.extend(
            dst
            for dst in sends_by_src.get(ti, ())
            if dst in tmap and not tmap[dst]["effective_muted"] and dst not in seen
        )
    return active, items_by_track


def analyze_bloat(
    idx: RppIndex,
    song_query: str | None = None,
    scan_media_dir: bool = True,
) -> dict[str, Any]:
    """Quantify `.rpp` internal bloat and (optionally) orphaned media files on disk."""
    total_bytes = idx.rpp_path.stat().st_size
    tracks = idx.get_tracks()
    tmap = {t["idx"]: t for t in tracks}
    all_fx = idx.get_fx()
    all_envs = idx.get_all_envelopes(active_only=False)
    all_items = idx.get_items_in_range(0.0, 1e9, unmuted_only=False)

    fx_bytes_active = fx_bytes_bypassed = fx_bytes_offline = 0
    fx_count_active = fx_count_bypassed = fx_count_offline = 0
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"active": 0, "inactive": 0, "count_act": 0, "count_inact": 0}
    )
    largest_fx: list[dict[str, Any]] = []

    for f in all_fx:
        sz = max(0, int(f["byte_end"]) - int(f["byte_start"]))
        fam = _plugin_family(f["name"])
        if f["offline"]:
            fx_bytes_offline += sz
            fx_count_offline += 1
            by_family[fam]["inactive"] += sz
            by_family[fam]["count_inact"] += 1
            st = "OFFLINE"
        elif f["bypassed"] or not f["is_active"]:
            fx_bytes_bypassed += sz
            fx_count_bypassed += 1
            by_family[fam]["inactive"] += sz
            by_family[fam]["count_inact"] += 1
            st = "BYPASSED" if f["bypassed"] else "INACTIVE"
        else:
            fx_bytes_active += sz
            fx_count_active += 1
            by_family[fam]["active"] += sz
            by_family[fam]["count_act"] += 1
            st = "ACTIVE"
        t_row = tmap.get(f["track_idx"])
        tname = (
            "MASTER"
            if f["track_idx"] == 0
            else (t_row["path"] if t_row is not None else f"#{f['track_idx']}")
        )
        largest_fx.append(
            {
                "track_idx": f["track_idx"],
                "track": tname,
                "slot": f["slot_idx"] + 1,
                "plugin": f["name"],
                "status": st,
                "mb": _mb(sz),
                "kb": round(sz / 1024.0, 1),
                "bytes": sz,
            }
        )

    largest_fx.sort(key=lambda x: -x["bytes"])
    family_rows: list[dict[str, Any]] = sorted(
        [
            {
                "family": fam,
                "total_mb": _mb(d["active"] + d["inactive"]),
                "active_mb": _mb(d["active"]),
                "inactive_mb": _mb(d["inactive"]),
                "active_count": d["count_act"],
                "inactive_count": d["count_inact"],
            }
            for fam, d in by_family.items()
        ],
        key=lambda x: -(float(x["active_mb"]) + float(x["inactive_mb"])),
    )

    muted_track_bytes = unmuted_track_bytes = muted_track_count = 0
    track_sizes: list[dict[str, Any]] = []
    for t in tracks:
        sz = max(0, int(t["byte_end"]) - int(t["byte_start"]))
        if t["effective_muted"]:
            muted_track_bytes += sz
            muted_track_count += 1
        else:
            unmuted_track_bytes += sz
        track_sizes.append(
            {
                "idx": t["idx"],
                "path": t["path"],
                "muted": bool(t["effective_muted"]),
                "mb": _mb(sz),
                "bytes": sz,
            }
        )
    track_sizes.sort(key=lambda x: -x["bytes"])

    midi_item_bytes = audio_item_bytes = muted_item_bytes = 0
    multi_take_items = extra_inactive_takes = 0
    for it in all_items:
        sz = max(0, int(it["byte_end"]) - int(it["byte_start"]))
        if it["active_type"] == "MIDI":
            midi_item_bytes += sz
        else:
            audio_item_bytes += sz
        if it["muted"]:
            muted_item_bytes += sz
        tc = int(it.get("take_count") or 1)
        if tc > 1:
            multi_take_items += 1
            extra_inactive_takes += tc - 1

    env_active_bytes = sum(max(0, e["byte_end"] - e["byte_start"]) for e in all_envs if e["active"])
    env_inactive_bytes = sum(
        max(0, e["byte_end"] - e["byte_start"]) for e in all_envs if not e["active"]
    )
    env_total_points = sum(int(e["point_count"] or 0) for e in all_envs)

    song_slim_est: dict[str, Any] | None = None
    if song_query:
        song = idx.find_song(song_query)
        s_start, s_end = song["start_s"], song["end_s"]
        active_set, _ = _compute_active_closure(idx, s_start, s_end)
        kept_track_bytes = sum(
            max(0, t["byte_end"] - t["byte_start"]) for t in tracks if t["idx"] in active_set
        )
        dropped_inactive_fx = sum(
            max(0, f["byte_end"] - f["byte_start"])
            for f in all_fx
            if (f["track_idx"] == 0 or f["track_idx"] in active_set)
            and bool(f["offline"] or f["bypassed"] or not f["is_active"])
        )
        out_of_range_items = sum(
            max(0, it["byte_end"] - it["byte_start"])
            for it in all_items
            if it["track_idx"] in active_set
            and (it["end_s"] < s_start - 10.0 or it["pos_s"] > s_end + 10.0)
        )
        master_and_hdr = tracks[0]["byte_start"] if tracks else 0
        est_slim = max(
            65536, master_and_hdr + kept_track_bytes - dropped_inactive_fx - out_of_range_items
        )
        song_slim_est = {
            "song": song["name"],
            "kept_tracks": len(active_set),
            "stubbed_tracks": len(tracks) - len(active_set),
            "estimated_slim_mb": _mb(est_slim),
            "estimated_savings_mb": _mb(max(0, total_bytes - est_slim)),
            "estimated_savings_pct": round(
                100.0 * max(0, total_bytes - est_slim) / max(total_bytes, 1), 1
            ),
        }

    media_audit = _scan_media_dir(idx.rpp_path, all_items, tmap) if scan_media_dir else None
    total_fx_bytes = fx_bytes_active + fx_bytes_bypassed + fx_bytes_offline

    return {
        "rpp_path": str(idx.rpp_path),
        "total_mb": _mb(total_bytes),
        "fx_summary": {
            "total_mb": _mb(total_fx_bytes),
            "pct_of_rpp": round(100.0 * total_fx_bytes / max(total_bytes, 1), 1),
            "active_mb": _mb(fx_bytes_active),
            "active_count": fx_count_active,
            "bypassed_mb": _mb(fx_bytes_bypassed),
            "bypassed_count": fx_count_bypassed,
            "offline_mb": _mb(fx_bytes_offline),
            "offline_count": fx_count_offline,
            "reclaimable_inactive_fx_mb": _mb(fx_bytes_offline + fx_bytes_bypassed),
        },
        "fx_by_family": family_rows[:14],
        "tracks_summary": {
            "total_tracks": len(tracks),
            "muted_tracks": muted_track_count,
            "muted_tracks_mb": _mb(muted_track_bytes),
            "unmuted_tracks_mb": _mb(unmuted_track_bytes),
        },
        "items_summary": {
            "total_items": len(all_items),
            "audio_items_mb": _mb(audio_item_bytes),
            "midi_items_mb": _mb(midi_item_bytes),
            "muted_items_mb": _mb(muted_item_bytes),
            "multi_take_items": multi_take_items,
            "extra_inactive_takes": extra_inactive_takes,
        },
        "envelopes_summary": {
            "total_envelopes": len(all_envs),
            "total_points": env_total_points,
            "active_mb": _mb(env_active_bytes),
            "inactive_mb": _mb(env_inactive_bytes),
        },
        "largest_fx": [{k: v for k, v in x.items() if k != "bytes"} for x in largest_fx[:12]],
        "largest_tracks": [{k: v for k, v in x.items() if k != "bytes"} for x in track_sizes[:12]],
        "song_slim_estimate": song_slim_est,
        "media_disk_audit": media_audit,
    }


def _scan_media_dir(
    rpp_path: Path,
    all_items: list[ItemDict],
    tmap: dict[int, TrackDict],
) -> dict[str, Any]:
    rpp_dir = rpp_path.parent
    all_refs = _scan_all_rpp_file_refs(rpp_path)
    active_unmuted_refs: set[str] = set()
    for it in all_items:
        fn = it.get("active_file") or ""
        if not fn:
            continue
        t = tmap.get(it["track_idx"])
        if not it["muted"] and t and not t["effective_muted"]:
            fp = Path(fn) if os.path.isabs(fn) else (rpp_dir / fn)
            try:
                active_unmuted_refs.add(str(fp.resolve()))
            except OSError:
                active_unmuted_refs.add(str(fp))

    disk_active_n = disk_active_b = 0
    disk_inactive_n = disk_inactive_b = 0
    disk_orphan_n = disk_orphan_b = 0
    peak_files_n = peak_files_b = 0
    orphan_samples: list[dict[str, Any]] = []

    for root, dirs, files in os.walk(rpp_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in files:
            p = Path(root) / fn
            ext = p.suffix.lower()
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if ext == ".reapeaks":
                peak_files_n += 1
                peak_files_b += sz
                continue
            if ext not in AUDIO_EXTS:
                continue
            try:
                rp = str(p.resolve())
            except OSError:
                rp = str(p)
            if rp in active_unmuted_refs:
                disk_active_n += 1
                disk_active_b += sz
            elif rp in all_refs:
                disk_inactive_n += 1
                disk_inactive_b += sz
            else:
                disk_orphan_n += 1
                disk_orphan_b += sz
                orphan_samples.append(
                    {"rel_path": str(p.relative_to(rpp_dir)), "mb": _mb(sz), "bytes": sz}
                )

    orphan_samples.sort(key=lambda x: -x["bytes"])
    return {
        "media_root": str(rpp_dir),
        "active_audio_files": disk_active_n,
        "active_audio_mb": _mb(disk_active_b),
        "inactive_take_or_muted_files": disk_inactive_n,
        "inactive_take_or_muted_mb": _mb(disk_inactive_b),
        "orphaned_audio_files": disk_orphan_n,
        "orphaned_audio_mb": _mb(disk_orphan_b),
        "reapeaks_files": peak_files_n,
        "reapeaks_mb": _mb(peak_files_b),
        "largest_orphans": [
            {"rel_path": x["rel_path"], "mb": x["mb"]} for x in orphan_samples[:12]
        ],
    }


def generate_sync_manifest(
    idx: RppIndex,
    song_query: str | None = None,
    ssh_host: str = "renderbox",
    remote_media_root: str | None = None,
) -> dict[str, Any]:
    """Build an active-only audio file manifest for `rsync --files-from`."""
    rpp_dir = idx.rpp_path.parent.resolve()
    tmap = idx.get_track_map()
    if song_query:
        song = idx.find_song(song_query)
        active_set, items_by_track = _compute_active_closure(idx, song["start_s"], song["end_s"])
        items = [it for ti in active_set for it in items_by_track.get(ti, [])]
        scope = song["name"]
    else:
        active_set = {t["idx"] for t in tmap.values() if not t["effective_muted"]}
        items = [
            it
            for it in idx.get_items_in_range(0.0, 1e9, unmuted_only=True)
            if it["track_idx"] in active_set
        ]
        scope = "Full Project (All Unmuted Active Takes)"

    rel_files: dict[str, int] = {}
    ext_files: dict[str, int] = {}
    missing_files: list[str] = []

    for it in items:
        fn = it.get("active_file") or ""
        if not fn:
            continue
        fp = (Path(fn) if os.path.isabs(fn) else (rpp_dir / fn)).resolve()
        if not fp.exists():
            if fn not in missing_files:
                missing_files.append(fn)
            continue
        sz = fp.stat().st_size
        try:
            rel_files[fp.relative_to(rpp_dir).as_posix()] = sz
        except ValueError:
            ext_files[str(fp)] = sz

    rel_sorted = sorted(rel_files)
    ext_sorted = sorted(ext_files)
    rem_root = (remote_media_root or str(rpp_dir)).rstrip("/")

    return {
        "scope": scope,
        "local_media_root": str(rpp_dir),
        "remote_media_root": rem_root,
        "relative_file_count": len(rel_sorted),
        "relative_total_mb": _mb(sum(rel_files.values())),
        "external_file_count": len(ext_sorted),
        "external_total_mb": _mb(sum(ext_files.values())),
        "missing_file_count": len(missing_files),
        "relative_files": rel_sorted,
        "external_files": ext_sorted,
        "missing_files": missing_files[:20],
        "rsync_command_template": (
            f'rsync -avh --progress --files-from="<manifest.txt>" "{rpp_dir}/" "{ssh_host}:{rem_root}/"'
        ),
    }


__all__ = ["AUDIO_EXTS", "analyze_bloat", "generate_sync_manifest"]
