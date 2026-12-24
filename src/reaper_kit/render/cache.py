"""Two-tier RAM LRU + disk memoization and section stem pinning for headless rendering."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_DISK_CACHE_DIR = Path(tempfile.gettempdir()) / "reaper_kit_cache"
DISK_CACHE_PREFIXES = ("pre:", "premaster:")
_UNSET = object()


def _sec_t0_dur(v: dict[str, Any]) -> tuple[float, float]:
    t0 = float(v["t0_s"] if "t0_s" in v else v["start_s"] if "start_s" in v else v["start"])
    dur = float(
        v["dur_s"] if "dur_s" in v else v["dur"] if "dur" in v else (float(v["end_s"]) - t0)
    )
    return t0, dur


def normalize_sections(sections: Any) -> list[tuple[str, float, float]]:
    """Normalize section specs into `[(sec_id, t0_s, dur_s), ...]`."""
    out: list[tuple[str, float, float]] = []
    if isinstance(sections, dict):
        for k, v in sections.items():
            t0, dur = _sec_t0_dur(v) if isinstance(v, dict) else (float(v[0]), float(v[1]))
            out.append((str(k), t0, dur))
        return out
    for idx, item in enumerate(sections):
        if isinstance(item, dict):
            sid = str(item.get("id", item.get("sec_id", item.get("name", f"sec_{idx}"))))
            out.append((sid, *_sec_t0_dur(item)))
        elif isinstance(item, (tuple, list)):
            if len(item) >= 3 and isinstance(item[0], str):
                out.append((str(item[0]), float(item[1]), float(item[2])))
            elif len(item) >= 2:
                out.append((f"sec_{idx}", float(item[0]), float(item[1])))
            else:
                raise ValueError(f"Unsupported section tuple: {item!r}")
        else:
            raise TypeError(f"Unsupported section entry type: {type(item)}")
    return out


class RenderCache:
    """Thread-safe RAM cost-aware LRU + persistent disk cache (`v2/`) + RAM stem pinning."""

    def __init__(
        self,
        *,
        cache_mb: float = 128.0,
        disk_cache_dir: str | Path | None = DEFAULT_DISK_CACHE_DIR,
        disk_cache_max_mb: float = 4096.0,
        min_disk_cache_cost_s: float = 0.15,
    ) -> None:
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_bytes = 0
        self.budget = max(0, int(cache_mb * 1024 * 1024))
        self.disk_cache_max_mb = float(disk_cache_max_mb)
        self.min_disk_cost_s = float(min_disk_cache_cost_s)
        base_dir = (
            Path(disk_cache_dir)
            if (disk_cache_dir is not None and self.disk_cache_max_mb > 0.0)
            else None
        )
        self.disk_dir: Path | None = (base_dir / "v2") if base_dir is not None else None
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._disk_evict_lock = threading.Lock()
        self._disk_put_count = 0
        self._pinned_lock = threading.Lock()
        self._pinned_exact: dict[tuple[str, int, int], np.ndarray | None] = {}
        self._pinned_spans: dict[str, list[tuple[int, int, np.ndarray | None]]] = {}
        self._pinned_stats: dict[str, tuple[int, int] | None] = {}
        self._pinned_bytes = 0
        self._stats: dict[str, int] = dict.fromkeys(
            (
                "ram_hits",
                "ram_misses",
                "fxp_ram_hits",
                "fxp_ram_misses",
                "fxp_ram_puts",
                "disk_hits",
                "disk_misses",
                "disk_puts",
                "disk_evictions",
                "pinned_stem_hits",
                "pinned_stem_misses",
                "io_errors",
            ),
            0,
        )
        if base_dir is not None and self.disk_dir is not None and not self.disk_dir.exists():
            self._cleanup_legacy_v1_fxp(base_dir)

    @staticmethod
    def hash_obj(obj: Any) -> str:
        """Compute deterministic 128-bit BLAKE2b hex digest for a JSON-serializable object."""
        return hashlib.blake2b(
            json.dumps(obj, sort_keys=True, default=str).encode(), digest_size=16
        ).hexdigest()

    @staticmethod
    def _nbytes(res: dict[str, Any]) -> int:
        a = res.get("a")
        return (a.nbytes if a is not None else 0) + 64

    def inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    @staticmethod
    def load_stem_disk(path: str, start: int, n: int) -> np.ndarray | None:
        """Exact windowed float32 disk read; returns None when the slice is digital silence."""
        with sf.SoundFile(path) as f:
            if start >= f.frames or n <= 0:
                return None
            f.seek(max(0, start))
            x = f.read(n, dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        if not np.any(x):
            return None
        if len(x) < n:
            x = np.pad(x, ((0, n - len(x)), (0, 0)))
        return x[:, :2]

    def load_stem(self, path: str, start: int, n: int) -> np.ndarray | None:
        """Serve stem slice from pinned RAM when available, else windowed float32 disk read."""
        exact = self._pinned_exact
        if exact:
            hit = exact.get((path, start, n), _UNSET)
            if hit is not _UNSET:
                self.inc_stat("pinned_stem_hits")
                return hit  # type: ignore[return-value]
            spans = self._pinned_spans.get(path)
            if spans:
                req_end = start + n
                for p_start, p_len, arr in spans:
                    if p_start <= start and req_end <= p_start + p_len:
                        self.inc_stat("pinned_stem_hits")
                        if arr is None:
                            return None
                        sub = arr[start - p_start : start - p_start + n]
                        return sub if np.any(sub) else None
            self.inc_stat("pinned_stem_misses")
        return self.load_stem_disk(path, start, n)

    def pinned_stat(self, path: str) -> Any:
        """Return cached `(mtime_ns, size)` for a pinned stem path, or `_UNSET`."""
        return self._pinned_stats.get(path, _UNSET)

    def pin_sections(
        self,
        g: Any,
        sections: Any,
        preroll_s: float = 3.0,
        *,
        max_mb: float = 2560.0,
        workers: int | None = None,
    ) -> dict[str, Any]:
        """Pin active stem slices for `sections` in RAM for zero disk-I/O sweeps."""
        norm, sr, max_bytes = (
            normalize_sections(sections),
            g.sr,
            max(0, int(float(max_mb) * 1024 * 1024)),
        )
        req_set: set[tuple[str, int, int]] = set()
        stem_paths: set[str] = set()
        for _sid, t0_s, dur_s in norm:
            pre_s = min(float(preroll_s), t0_s)
            start, n = round((t0_s - pre_s) * sr), round((dur_s + pre_s) * sr)
            if n <= 0:
                continue
            for tr in g.tracks.values():
                stem = tr.get("stem")
                if stem:
                    stem_paths.add(stem)
                    req_set.add((stem, start + round((g.song_t0 - tr["stem_pos"]) * sr), n))
        reqs = sorted(req_set)
        io_workers = min(8, max(1, len(reqs))) if workers is None else max(1, int(workers))
        if not reqs:
            loaded: list[tuple[tuple[str, int, int], np.ndarray | None]] = []
        elif io_workers <= 1 or len(reqs) == 1:
            loaded = [(r, self.load_stem_disk(r[0], r[1], r[2])) for r in reqs]
        else:
            with ThreadPoolExecutor(max_workers=io_workers) as pool:
                loaded = [
                    (r, fut.result())
                    for r, fut in [(r, pool.submit(self.load_stem_disk, *r)) for r in reqs]
                ]

        def _safe_stat(path: str) -> tuple[int, int] | None:
            try:
                st = os.stat(path)
                return (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                return None

        new_stats: dict[str, tuple[int, int] | None] = {p: _safe_stat(p) for p in stem_paths}
        with self._pinned_lock:
            new_exact = dict(self._pinned_exact)
            new_spans = {k: list(v) for k, v in self._pinned_spans.items()}
            cur_bytes, slices_pinned, silent_slices, truncated = self._pinned_bytes, 0, 0, False
            for (path, s_start, n), arr in loaded:
                key = (path, s_start, n)
                if key in new_exact:
                    continue
                if arr is None:
                    new_exact[key] = None
                    new_spans.setdefault(path, []).append((s_start, n, None))
                    silent_slices += 1
                    continue
                arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                if cur_bytes + arr_c.nbytes > max_bytes:
                    truncated = True
                    continue
                arr_c.setflags(write=False)
                new_exact[key] = arr_c
                new_spans.setdefault(path, []).append((s_start, n, arr_c))
                cur_bytes += arr_c.nbytes
                slices_pinned += 1
            self._pinned_exact, self._pinned_spans, self._pinned_bytes = (
                new_exact,
                new_spans,
                cur_bytes,
            )
            self._pinned_stats.update(new_stats)
        return {
            "sections": len(norm),
            "slices_pinned": slices_pinned,
            "silent_slices": silent_slices,
            "total_pinned_slices": len(self._pinned_exact),
            "pinned_mb": round(self._pinned_bytes / (1024 * 1024), 2),
            "truncated": truncated,
        }

    def unpin_sections(self) -> None:
        with self._pinned_lock:
            self._pinned_exact = {}
            self._pinned_spans = {}
            self._pinned_stats = {}
            self._pinned_bytes = 0

    def _cleanup_legacy_v1_fxp(self, base_disk_dir: Path) -> None:
        v1_dir = base_disk_dir / "v1"
        if not v1_dir.is_dir():
            return
        try:
            with os.scandir(v1_dir) as it:
                for entry in it:
                    if entry.name.startswith("fxp_") and entry.name.endswith(".npy"):
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            self.inc_stat("io_errors")
        except OSError:
            self.inc_stat("io_errors")

    def get(self, k: str) -> dict[str, Any] | None:
        if self.budget <= 0:
            return None
        with self._lock:
            hit = self._cache.get(k)
        is_fxp = k.startswith("fxp:")
        self.inc_stat(
            ("fxp_ram_hits" if is_fxp else "ram_hits")
            if hit is not None
            else ("fxp_ram_misses" if is_fxp else "ram_misses")
        )
        return hit

    def put(self, k: str, res: dict[str, Any], cost_s: float) -> None:
        if self.budget <= 0:
            return
        res["cost"] = float(cost_s)
        nb = self._nbytes(res)
        if nb > self.budget:
            return
        with self._lock:
            old = self._cache.pop(k, None)
            if old is not None:
                self._cache_bytes -= self._nbytes(old)
            self._cache[k] = res
            self._cache_bytes += nb
            if self._cache_bytes > self.budget:
                for kk, ev in sorted(
                    self._cache.items(), key=lambda kv: kv[1]["cost"] / self._nbytes(kv[1])
                ):
                    if self._cache_bytes <= self.budget:
                        break
                    if self._nbytes(ev) <= 64:
                        continue
                    del self._cache[kk]
                    self._cache_bytes -= self._nbytes(ev)
        if k.startswith("fxp:"):
            self.inc_stat("fxp_ram_puts")

    def _disk_path(self, k: str) -> Path:
        assert self.disk_dir is not None
        return self.disk_dir / f"{k.replace(':', '_')}.npy"

    def disk_get(self, k: str) -> dict[str, Any] | None:
        if self.disk_dir is None or not k.startswith(DISK_CACHE_PREFIXES):
            return None
        p = self._disk_path(k)
        try:
            with open(p, "rb") as f:
                arr = np.load(f, allow_pickle=False)
        except (OSError, ValueError):
            self.inc_stat("disk_misses")
            return None
        try:
            os.utime(p, None)
        except OSError:
            self.inc_stat("io_errors")
        out = (
            None
            if (arr.ndim == 2 and arr.shape == (0, 0))
            else np.ascontiguousarray(arr, dtype=np.float32)
        )
        cost_s = max(self.min_disk_cost_s, 0.25)
        res = {"a": out, "cost": cost_s}
        self.inc_stat("disk_hits")
        self.put(k, res, cost_s)
        return res

    def disk_put(self, k: str, a: np.ndarray | None, cost_s: float) -> None:
        if (
            self.disk_dir is None
            or cost_s < self.min_disk_cost_s
            or not k.startswith(DISK_CACHE_PREFIXES)
        ):
            return
        try:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            dst = self._disk_path(k)
            if dst.exists():
                try:
                    os.utime(dst, None)
                except OSError:
                    self.inc_stat("io_errors")
                return
            arr = (
                np.zeros((0, 0), dtype=np.float32)
                if a is None
                else np.ascontiguousarray(a, dtype=np.float32)
            )
            tmp = (
                self.disk_dir
                / f".{k.replace(':', '_')}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
            )
            try:
                with open(tmp, "wb") as f:
                    np.save(f, arr, allow_pickle=False)
                os.replace(tmp, dst)
            except OSError:
                self.inc_stat("io_errors")
                tmp.unlink(missing_ok=True)
                return
            self.inc_stat("disk_puts")
            with self._disk_evict_lock:
                self._disk_put_count += 1
                do_evict = (self._disk_put_count % 32) == 0
            if do_evict:
                self._disk_evict()
        except OSError:
            self.inc_stat("io_errors")
            return

    def _disk_evict(self) -> None:
        if self.disk_dir is None or not self._disk_evict_lock.acquire(blocking=False):
            return
        try:
            cap_bytes = int(self.disk_cache_max_mb * 1024 * 1024)
            target_bytes = int(cap_bytes * 0.80)
            entries: list[tuple[int, int, str]] = []
            total = 0
            with os.scandir(self.disk_dir) as it:
                for entry in it:
                    if not entry.name.endswith(".npy") or entry.name.startswith("."):
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    entries.append((st.st_mtime_ns, st.st_size, entry.path))
                    total += st.st_size
            if total <= cap_bytes:
                return
            entries.sort(key=lambda x: x[0])
            evicted = 0
            for _, sz, path in entries:
                if total <= target_bytes:
                    break
                try:
                    os.unlink(path)
                    total -= sz
                    evicted += 1
                except OSError:
                    self.inc_stat("io_errors")
            if evicted:
                self.inc_stat("disk_evictions", evicted)
        finally:
            self._disk_evict_lock.release()

    def get_any(self, k: str) -> dict[str, Any] | None:
        hit = self.get(k)
        return hit if hit is not None else self.disk_get(k)

    def put_any(
        self, k: str, res: dict[str, Any], cost_s: float, *, ram_cost_s: float | None = None
    ) -> None:
        self.put(k, res, cost_s if ram_cost_s is None else ram_cost_s)
        self.disk_put(k, res.get("a"), cost_s)

    def ram_mb(self) -> float:
        with self._lock:
            return round(self._cache_bytes / (1024 * 1024), 1)

    def stats(self) -> dict[str, Any]:
        """Return RAM, pinned-stem, and disk cache telemetry."""
        with self._lock:
            ram_mb, ram_entries = round(self._cache_bytes / (1024 * 1024), 2), len(self._cache)
        with self._stats_lock:
            out: dict[str, Any] = dict(self._stats)
        out["ram_mb"], out["ram_entries"] = ram_mb, ram_entries
        with self._pinned_lock:
            out["pinned_mb"], out["pinned_slices"] = (
                round(self._pinned_bytes / (1024 * 1024), 2),
                len(self._pinned_exact),
            )
        out["disk_dir"] = str(self.disk_dir) if self.disk_dir is not None else None
        disk_files = disk_bytes = 0
        by_prefix: dict[str, dict[str, Any]] = {}
        if self.disk_dir is not None and self.disk_dir.is_dir():
            try:
                with os.scandir(self.disk_dir) as it:
                    for entry in it:
                        if not entry.name.endswith(".npy") or entry.name.startswith("."):
                            continue
                        try:
                            sz = entry.stat().st_size
                        except OSError:
                            continue
                        disk_files += 1
                        disk_bytes += sz
                        bp = by_prefix.setdefault(
                            entry.name.split("_", 1)[0], {"files": 0, "mb": 0.0}
                        )
                        bp["files"] += 1
                        bp["mb"] = round(bp["mb"] + sz / (1024 * 1024), 2)
            except OSError:
                self.inc_stat("io_errors")
        out.update(
            {
                "disk_files": disk_files,
                "disk_mb": round(disk_bytes / (1024 * 1024), 2),
                "disk_by_prefix": by_prefix,
            }
        )
        return out


__all__ = ["DEFAULT_DISK_CACHE_DIR", "DISK_CACHE_PREFIXES", "RenderCache", "normalize_sections"]
