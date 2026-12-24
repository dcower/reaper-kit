"""SQLite schema DDL, XDG/temp cache lifecycle, and typed row helpers for RppIndex."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, TypedDict

from .recipe_schema import RecipeOpDict

CACHE_VERSION = 8
CACHE_DIR_ENV = "REAPER_KIT_CACHE_DIR"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS regions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    region_num INTEGER,
    name TEXT,
    start_s REAL,
    end_s REAL,
    duration_s REAL,
    color INTEGER,
    is_song INTEGER
);
CREATE TABLE IF NOT EXISTS markers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    marker_num INTEGER,
    pos_s REAL,
    name TEXT,
    color INTEGER
);
CREATE TABLE IF NOT EXISTS tempo_pts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pos_s REAL,
    bpm REAL,
    shape INTEGER,
    is_ts_change INTEGER,
    timesig_num INTEGER,
    timesig_den INTEGER,
    flags INTEGER,
    metronome_pattern TEXT
);
CREATE TABLE IF NOT EXISTS tracks (
    idx INTEGER PRIMARY KEY,
    guid TEXT,
    name TEXT,
    parent_idx INTEGER,
    depth INTEGER,
    path TEXT,
    isbus_type INTEGER,
    isbus_delta INTEGER,
    vol_lin REAL,
    vol_db REAL,
    pan REAL,
    width REAL,
    muted INTEGER,
    solo INTEGER,
    effective_muted INTEGER,
    mainsend INTEGER,
    fx_enabled INTEGER,
    fixed_lanes INTEGER,
    nchan INTEGER,
    fxchain_byte_end INTEGER,
    byte_start INTEGER,
    byte_end INTEGER
);
CREATE TABLE IF NOT EXISTS sends (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_idx INTEGER,
    dst_idx INTEGER,
    mode INTEGER,
    vol_lin REAL,
    vol_db REAL,
    pan REAL,
    muted INTEGER,
    mono_sum INTEGER,
    src_chan INTEGER,
    dst_chan INTEGER,
    midi_flags TEXT
);
CREATE TABLE IF NOT EXISTS fx (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_idx INTEGER,
    slot_idx INTEGER,
    plugin_type TEXT,
    name TEXT,
    custom_name TEXT,
    js_path TEXT,
    fx_guid TEXT,
    bypassed INTEGER,
    offline INTEGER,
    wet REAL,
    has_wet_env INTEGER,
    has_bypass_env INTEGER,
    is_active INTEGER,
    js_sliders TEXT,
    fx_comment TEXT,
    preset_name TEXT,
    byte_start INTEGER,
    byte_end INTEGER
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_idx INTEGER,
    pos_s REAL,
    end_s REAL,
    len_s REAL,
    muted INTEGER,
    vol_db REAL,
    take_vol_db REAL,
    take_pan REAL,
    fadein_s REAL,
    fadeout_s REAL,
    take_count INTEGER,
    active_take INTEGER,
    active_type TEXT,
    active_file TEXT,
    active_name TEXT,
    midi_events INTEGER,
    playrate REAL,
    preserve_pitch INTEGER,
    pitch_st REAL,
    sm_count INTEGER,
    sm_max_ratio REAL,
    byte_start INTEGER,
    byte_end INTEGER
);
CREATE TABLE IF NOT EXISTS envelopes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_idx INTEGER,
    fx_id INTEGER,
    env_type TEXT,
    param_idx TEXT,
    param_name TEXT,
    active INTEGER,
    point_count INTEGER,
    t_min REAL,
    t_max REAL,
    v_min REAL,
    v_max REAL,
    byte_start INTEGER,
    byte_end INTEGER
);
CREATE TABLE IF NOT EXISTS param_mods (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_idx INTEGER,
    fx_id INTEGER,
    param_idx TEXT,
    param_name TEXT,
    param_base REAL,
    lfo_enabled INTEGER,
    lfo_shape INTEGER,
    lfo_speed REAL,
    lfo_strength REAL,
    audioctl_enabled INTEGER,
    audioctl_dir INTEGER,
    audioctl_chan INTEGER,
    audioctl_att_ms REAL,
    audioctl_rel_ms REAL,
    audioctl_dblo REAL,
    audioctl_dbhi REAL
);
CREATE INDEX IF NOT EXISTS idx_items_track_pos ON items(track_idx, pos_s, end_s);
CREATE INDEX IF NOT EXISTS idx_items_pos ON items(pos_s, end_s);
CREATE INDEX IF NOT EXISTS idx_fx_track ON fx(track_idx, slot_idx);
CREATE INDEX IF NOT EXISTS idx_sends_src ON sends(src_idx);
CREATE INDEX IF NOT EXISTS idx_sends_dst ON sends(dst_idx);
CREATE INDEX IF NOT EXISTS idx_env_track ON envelopes(track_idx, t_min, t_max);
CREATE INDEX IF NOT EXISTS idx_pmod_track ON param_mods(track_idx, fx_id);
"""


class RegionRow(TypedDict):
    """Typed dictionary schema for a row from the `regions` SQLite table."""

    id: int
    region_num: int
    name: str
    start_s: float
    end_s: float
    duration_s: float
    color: int
    is_song: int


class MarkerRow(TypedDict):
    """Typed dictionary schema for a row from the `markers` SQLite table."""

    id: int
    marker_num: int
    pos_s: float
    name: str
    color: int


class TempoPointRow(TypedDict):
    """Typed dictionary schema for a row from the `tempo_pts` SQLite table."""

    id: int
    pos_s: float
    bpm: float
    shape: int
    is_ts_change: int
    timesig_num: int
    timesig_den: int
    flags: int
    metronome_pattern: str


class TrackRow(TypedDict):
    """Typed dictionary schema for a row from the `tracks` SQLite table."""

    idx: int
    guid: str
    name: str
    parent_idx: int
    depth: int
    path: str
    isbus_type: int
    isbus_delta: int
    vol_lin: float
    vol_db: float
    pan: float
    width: float
    muted: int
    solo: int
    effective_muted: int
    mainsend: int
    fx_enabled: int
    fixed_lanes: int
    nchan: int
    fxchain_byte_end: int
    byte_start: int
    byte_end: int


class SendRow(TypedDict):
    """Typed dictionary schema for a row from the `sends` SQLite table."""

    id: int
    src_idx: int
    dst_idx: int
    mode: int
    vol_lin: float
    vol_db: float
    pan: float
    muted: int
    mono_sum: int
    src_chan: int
    dst_chan: int
    midi_flags: str


class FxRow(TypedDict):
    """Typed dictionary schema for a row from the `fx` SQLite table."""

    id: int
    track_idx: int
    slot_idx: int
    plugin_type: str
    name: str
    custom_name: str
    js_path: str
    fx_guid: str
    bypassed: int
    offline: int
    wet: float
    has_wet_env: int
    has_bypass_env: int
    is_active: int
    js_sliders: str
    fx_comment: str
    preset_name: str
    byte_start: int
    byte_end: int


class ItemRow(TypedDict):
    """Typed dictionary schema for a row from the `items` SQLite table."""

    id: int
    track_idx: int
    pos_s: float
    end_s: float
    len_s: float
    muted: int
    vol_db: float
    take_vol_db: float
    take_pan: float
    fadein_s: float
    fadeout_s: float
    take_count: int
    active_take: int
    active_type: str
    active_file: str
    active_name: str
    midi_events: int
    playrate: float
    preserve_pitch: int
    pitch_st: float
    sm_count: int
    sm_max_ratio: float
    byte_start: int
    byte_end: int


class EnvelopeRow(TypedDict):
    """Typed dictionary schema for a row from the `envelopes` SQLite table."""

    id: int
    track_idx: int
    fx_id: int | None
    env_type: str
    param_idx: str
    param_name: str
    active: int
    point_count: int
    t_min: float
    t_max: float
    v_min: float
    v_max: float
    byte_start: int
    byte_end: int


class ParamModRow(TypedDict):
    """Typed dictionary schema for a row from the `param_mods` SQLite table."""

    id: int
    track_idx: int
    fx_id: int | None
    param_idx: str
    param_name: str
    param_base: float
    lfo_enabled: int
    lfo_shape: int
    lfo_speed: float
    lfo_strength: float
    audioctl_enabled: int
    audioctl_dir: int
    audioctl_chan: int
    audioctl_att_ms: float
    audioctl_rel_ms: float
    audioctl_dblo: float
    audioctl_dbhi: float


class RenderFxDict(TypedDict, total=False):
    """Typed dictionary schema for a render-graph FX slot entry."""

    name: str
    kind: str
    path: str
    sliders: list[Any]
    bands: list[dict[str, Any]]
    config: dict[str, Any]
    gain: float
    bypassed: bool
    offline: bool
    inert: bool
    wet: float
    wet_env: Any
    byp_env: Any
    param_envs: dict[Any, Any]
    _js_stat: Any
    _auto_blk: int


class RenderSendDict(TypedDict):
    """Typed dictionary schema for a render-graph AUXRECV send edge."""

    src: int
    dst: int
    mode: int
    vol: float
    src_chan: int
    dst_chan: int
    muted: bool


RegionDict = RegionRow
MarkerDict = MarkerRow
TempoPointDict = TempoPointRow
TrackDict = TrackRow
SendDict = SendRow
FxDict = FxRow
ItemDict = ItemRow
EnvelopeDict = EnvelopeRow
ParamModDict = ParamModRow


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the SQLite index cache directory using explicit arg, env var, XDG, or temp."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get(CACHE_DIR_ENV, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "reaper_kit"
    return Path(tempfile.gettempdir()) / "reaper_kit_cache"


def compute_cache_db_path(
    rpp_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    version: int = CACHE_VERSION,
) -> Path:
    """Compute a content-stat-keyed SQLite cache path for an .rpp file."""
    resolved_rpp = Path(rpp_path).expanduser().resolve()
    target_dir = resolve_cache_dir(cache_dir)
    stat = resolved_rpp.stat()
    raw_key = f"{resolved_rpp}:{stat.st_mtime_ns}:{stat.st_size}:v{version}".encode()
    digest = hashlib.sha1(raw_key).hexdigest()[:16]
    return target_dir / f"{resolved_rpp.stem}_{digest}.sqlite"


def open_index_connection(db_path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection configured with sqlite3.Row row_factory."""
    if readonly:
        uri = f"file:{db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all RppIndex tables/indexes and set fast bulk-ingest PRAGMAs."""
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA journal_mode = MEMORY;")


def _try_unlink_stale(entry: Path, cutoff: float) -> bool:
    try:
        if entry.is_file() and entry.stat().st_mtime < cutoff:
            entry.unlink()
            return True
    except OSError:
        return False
    return False


def clear_stale_cache(
    cache_dir: str | Path | None = None,
    max_age_days: float = 30.0,
) -> int:
    """Remove cached `.sqlite` index files older than `max_age_days` and return deleted count."""
    target_dir = resolve_cache_dir(cache_dir)
    if not target_dir.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age_days)) * 86400.0
    return sum(1 for entry in target_dir.glob("*.sqlite") if _try_unlink_stale(entry, cutoff))


INSERT_SQL: dict[str, str] = {
    "meta": "INSERT INTO meta(key, value) VALUES (?,?)",
    "regions": "INSERT INTO regions(region_num, name, start_s, end_s, duration_s, color, is_song) VALUES (?,?,?,?,?,?,?)",
    "markers": "INSERT INTO markers(marker_num, pos_s, name, color) VALUES (?,?,?,?)",
    "tempo_pts": "INSERT INTO tempo_pts(pos_s, bpm, shape, is_ts_change, timesig_num, timesig_den, flags, metronome_pattern) VALUES (?,?,?,?,?,?,?,?)",
    "tracks": "INSERT INTO tracks(idx, guid, name, parent_idx, depth, path, isbus_type, isbus_delta, vol_lin, vol_db, pan, width, muted, solo, effective_muted, mainsend, fx_enabled, fixed_lanes, nchan, fxchain_byte_end, byte_start, byte_end) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    "sends": "INSERT INTO sends(src_idx, dst_idx, mode, vol_lin, vol_db, pan, muted, mono_sum, src_chan, dst_chan, midi_flags) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
    "fx": "INSERT INTO fx(id, track_idx, slot_idx, plugin_type, name, custom_name, js_path, fx_guid, bypassed, offline, wet, has_wet_env, has_bypass_env, is_active, js_sliders, fx_comment, preset_name, byte_start, byte_end) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    "items": "INSERT INTO items(track_idx, pos_s, end_s, len_s, muted, vol_db, take_vol_db, take_pan, fadein_s, fadeout_s, take_count, active_take, active_type, active_file, active_name, midi_events, playrate, preserve_pitch, pitch_st, sm_count, sm_max_ratio, byte_start, byte_end) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    "envelopes": "INSERT INTO envelopes(track_idx, fx_id, env_type, param_idx, param_name, active, point_count, t_min, t_max, v_min, v_max, byte_start, byte_end) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
    "param_mods": "INSERT INTO param_mods(track_idx, fx_id, param_idx, param_name, param_base, lfo_enabled, lfo_shape, lfo_speed, lfo_strength, audioctl_enabled, audioctl_dir, audioctl_chan, audioctl_att_ms, audioctl_rel_ms, audioctl_dblo, audioctl_dbhi) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
}


def bulk_insert_tables(
    conn: sqlite3.Connection, table_rows: dict[str, list[tuple[Any, ...]]]
) -> None:
    """Bulk-insert indexed rows into all RppIndex tables and commit."""
    cur = conn.cursor()
    for table, rows in table_rows.items():
        if rows:
            cur.executemany(INSERT_SQL[table], rows)
    conn.commit()


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a sqlite3.Row to a plain dictionary."""
    return dict(row)


__all__ = [
    "CACHE_DIR_ENV",
    "CACHE_VERSION",
    "INSERT_SQL",
    "SCHEMA_SQL",
    "EnvelopeDict",
    "EnvelopeRow",
    "FxDict",
    "FxRow",
    "ItemDict",
    "ItemRow",
    "MarkerDict",
    "MarkerRow",
    "ParamModDict",
    "ParamModRow",
    "RecipeOpDict",
    "RegionDict",
    "RegionRow",
    "RenderFxDict",
    "RenderSendDict",
    "SendDict",
    "SendRow",
    "TempoPointDict",
    "TempoPointRow",
    "TrackDict",
    "TrackRow",
    "bulk_insert_tables",
    "clear_stale_cache",
    "compute_cache_db_path",
    "init_schema",
    "open_index_connection",
    "resolve_cache_dir",
    "row_to_dict",
]
