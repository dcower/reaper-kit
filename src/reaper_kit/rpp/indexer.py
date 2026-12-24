"""Streaming single-pass byte-offset SQLite indexer for REAPER (.rpp) project files."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .indexer_build import build_rpp_index
from .indexer_parsers import read_envelope_points
from .schema import (
    CACHE_VERSION,
    EnvelopeDict,
    FxDict,
    ItemDict,
    MarkerDict,
    ParamModDict,
    RegionDict,
    SendDict,
    TempoPointDict,
    TrackDict,
    compute_cache_db_path,
    open_index_connection,
    resolve_cache_dir,
)


class RppIndex:
    """Fast SQLite-backed query interface to a single REAPER `.rpp` project file."""

    def __init__(
        self, rpp_path: str | Path, cache_dir: str | Path | None = None, rebuild: bool = False
    ):
        self.rpp_path = Path(rpp_path).expanduser().resolve()
        if not self.rpp_path.exists():
            raise FileNotFoundError(f"RPP file not found: {self.rpp_path}")
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = compute_cache_db_path(self.rpp_path, self.cache_dir, version=CACHE_VERSION)
        self.build_seconds = 0.0
        self.cache_hit = False
        if self.db_path.exists() and not rebuild:
            self.conn, self.cache_hit = open_index_connection(self.db_path), True
        else:
            if self.db_path.exists():
                self.db_path.unlink()
            t0 = time.perf_counter()
            self.conn = open_index_connection(self.db_path)
            self._build_index()
            self.build_seconds = round(time.perf_counter() - t0, 3)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> RppIndex:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _build_index(self) -> None:
        build_rpp_index(self.conn, self.rpp_path)

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[Any]:
        return [dict(r) for r in self.conn.execute(sql, tuple(params))]

    def get_meta(self) -> dict[str, str]:
        return {r["key"]: r["value"] for r in self.conn.execute("SELECT key, value FROM meta")}

    def get_regions(self, songs_only: bool = False) -> list[RegionDict]:
        return self._query(
            "SELECT * FROM regions WHERE is_song = 1 ORDER BY start_s"
            if songs_only
            else "SELECT * FROM regions ORDER BY start_s"
        )

    def find_song(self, query: str) -> RegionDict:
        """Resolve a song/region by case-insensitive name substring or `R<num>`."""
        q_clean = query.strip()
        if re.match(r"^R\d+$", q_clean, re.IGNORECASE):
            row = self.conn.execute(
                "SELECT * FROM regions WHERE region_num = ?", (int(q_clean[1:]),)
            ).fetchone()
            if row:
                return dict(row)  # type: ignore[return-value]
        rows, ql = self.get_regions(songs_only=False), q_clean.lower()
        exact = [r for r in rows if r["name"].lower() == ql]
        if exact:
            return exact[0]
        partial = [r for r in rows if ql in r["name"].lower()]
        if partial:
            return max(partial, key=lambda r: r["duration_s"])
        raise KeyError(
            f"Song/region {query!r} not found. Available songs: {', '.join(r['name'] for r in self.get_regions(songs_only=True))}"
        )

    def get_tracks(self) -> list[TrackDict]:
        return self._query("SELECT * FROM tracks ORDER BY idx")

    def get_track_map(self) -> dict[int, TrackDict]:
        return {r["idx"]: r for r in self.get_tracks()}

    def get_fx(self, track_idx: int | None = None, active_only: bool = False) -> list[FxDict]:
        clauses = (["track_idx = ?"] if track_idx is not None else []) + (
            ["is_active = 1"] if active_only else []
        )
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._query(
            f"SELECT * FROM fx {where} ORDER BY track_idx, slot_idx",
            [track_idx] if track_idx is not None else [],
        )

    def get_sends(self) -> list[SendDict]:
        return self._query("SELECT * FROM sends ORDER BY src_idx, dst_idx")

    def get_markers_in_range(self, start_s: float, end_s: float) -> list[MarkerDict]:
        return self._query(
            "SELECT * FROM markers WHERE pos_s >= ? AND pos_s <= ? ORDER BY pos_s",
            (start_s - 0.5, end_s + 0.5),
        )

    def get_tempo_points(
        self, start_s: float | None = None, end_s: float | None = None
    ) -> list[TempoPointDict]:
        return (
            self._query("SELECT * FROM tempo_pts ORDER BY pos_s")
            if start_s is None
            else self._query(
                "SELECT * FROM tempo_pts WHERE pos_s >= ? AND pos_s <= ? ORDER BY pos_s",
                (start_s, end_s),
            )
        )

    def get_items_in_range(
        self, start_s: float, end_s: float, unmuted_only: bool = True
    ) -> list[ItemDict]:
        return self._query(
            f"SELECT * FROM items WHERE end_s > ? AND pos_s < ? {'AND muted = 0' if unmuted_only else ''} ORDER BY track_idx, pos_s",
            (start_s, end_s),
        )

    def get_envelopes_in_range(self, start_s: float, end_s: float) -> list[EnvelopeDict]:
        return self._query(
            "SELECT * FROM envelopes WHERE active = 1 AND point_count > 0 AND t_max >= ? AND t_min <= ? ORDER BY track_idx, env_type",
            (start_s, end_s),
        )

    def get_all_envelopes(self, active_only: bool = True) -> list[EnvelopeDict]:
        return self._query(
            f"SELECT * FROM envelopes {'WHERE active = 1 AND point_count > 0' if active_only else ''} ORDER BY track_idx, env_type"
        )

    def get_envelopes_for_tracks(
        self, track_idxs: Iterable[int], active_only: bool = True
    ) -> list[EnvelopeDict]:
        tlist = sorted(set(track_idxs))
        if not tlist:
            return []
        return self._query(
            f"SELECT * FROM envelopes WHERE track_idx IN ({','.join('?' for _ in tlist)}) {'AND active = 1 AND point_count > 0' if active_only else ''} ORDER BY track_idx, env_type",
            tlist,
        )

    def get_param_mods(self, track_idxs: Iterable[int] | None = None) -> list[ParamModDict]:
        if track_idxs is None:
            return self._query("SELECT * FROM param_mods ORDER BY track_idx, fx_id")
        tlist = sorted(set(track_idxs))
        return (
            []
            if not tlist
            else self._query(
                f"SELECT * FROM param_mods WHERE track_idx IN ({','.join('?' for _ in tlist)}) ORDER BY track_idx, fx_id",
                tlist,
            )
        )


__all__ = ["CACHE_VERSION", "RppIndex", "read_envelope_points"]
