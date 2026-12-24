"""Generic pre-bus stem freeze planning, SHA-256 fingerprinting, assembly, and metering."""

from __future__ import annotations

import importlib
from typing import Any

from .fingerprint import (
    REASON_LABELS,
    HygieneMismatchError,
    StaleFreezeError,
    check_freeze_status,
    compute_stem_fingerprints,
    diff_manifest_stems,
    format_status_table,
    get_freeze_dir,
)
from .freeze_plan import (
    AutoDagPartitionStrategy,
    FreezePlan,
    FreezeStemTap,
    PartitionStrategy,
    TapEdge,
    build_children_map,
    compute_min_cut_freeze_plan,
    detect_song_bounds,
    is_fx_emulatable,
    items_require_freeze,
    new_guid,
    parse_jsfx_in_pins,
    slugify,
    subtree,
    transitive_deps,
)
from .freeze_rpp import (
    build_freeze_rpp,
    build_frozen_mix_rpp,
    build_stem_track_block,
    build_tap_track_block,
    record_freeze_manifest,
    render_local_from_frozen,
    strip_fx_matching,
    strip_fx_slots_from_block,
)

_METER_EXPORTS = frozenset(
    {
        "DEFAULT_SR",
        "compute_kick_pump_db",
        "compute_mix_metrics",
        "load_section_stems",
        "meter_section",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily import `reaper_kit.stems.meter` symbols (requires optional `pyloudnorm`)."""
    if name in _METER_EXPORTS:
        meter = importlib.import_module(f"{__name__}.meter")
        return getattr(meter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _METER_EXPORTS)


__all__ = [
    "DEFAULT_SR",
    "REASON_LABELS",
    "AutoDagPartitionStrategy",
    "FreezePlan",
    "FreezeStemTap",
    "HygieneMismatchError",
    "PartitionStrategy",
    "StaleFreezeError",
    "TapEdge",
    "build_children_map",
    "build_freeze_rpp",
    "build_frozen_mix_rpp",
    "build_stem_track_block",
    "build_tap_track_block",
    "check_freeze_status",
    "compute_kick_pump_db",
    "compute_min_cut_freeze_plan",
    "compute_mix_metrics",
    "compute_stem_fingerprints",
    "detect_song_bounds",
    "diff_manifest_stems",
    "format_status_table",
    "get_freeze_dir",
    "is_fx_emulatable",
    "items_require_freeze",
    "load_section_stems",
    "meter_section",
    "new_guid",
    "parse_jsfx_in_pins",
    "record_freeze_manifest",
    "render_local_from_frozen",
    "slugify",
    "strip_fx_matching",
    "strip_fx_slots_from_block",
    "subtree",
    "transitive_deps",
]
