"""Typed declarative patch-recipe dataclasses, schema validation, and op expansion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

SUPPORTED_RECIPE_OPS: frozenset[str] = frozenset(
    {
        "set_fx_bypass",
        "set_track_vol",
        "set_track_phase",
        "set_jsfx_slider",
        "set_jsfx_sliders",
        "insert_reaeq",
        "insert_jsfx",
        "insert_parmenv",
        "insert_vol_automation",
        "edit_envelope_region",
        "edit_reaeq_band",
        "edit_reacomp",
        "edit_send",
        "add_send",
        "set_zero_fades",
        "set_item_take_vol",
        "mute_with_fade",
        "bypass_with_fade",
    }
)


class RecipeOpDict(TypedDict, total=False):
    """Typed dictionary schema for a declarative patch-recipe operation."""

    op: str
    track: int | str
    fx: int | str
    fx_match: int | str
    nth: int
    vol_db: float
    pan: float
    inverted: bool
    src_track: int | str
    muted: bool
    mode: int | str
    src_chan: int
    dst_chan: int
    song: str
    fade_ms: float
    mute_pad_ms: float
    bypass_pad_ms: float
    level_db: float
    start_s: float
    end_s: float
    take_vol_db: float
    take_pan: float
    active_windows: list[list[float]]
    bypass_param_idx: str | int
    wet_param_idx: str | int
    slider: int
    sliders: list[Any] | dict[int | str, Any]
    value: Any
    js_path: str
    custom_name: str
    bands: list[dict[str, Any]]
    bypassed: bool
    offline: bool
    wet: float
    wet_range: list[float] | tuple[float, float]
    wet_ramp_s: float
    num_sliders: int
    optional: bool
    param_idx: str | int
    param_name: str
    points: list[Any]
    label: str
    min_v: float
    max_v: float
    mid_v: float
    band: int
    freq_hz: float
    gain_db: float
    bw_oct: float
    enabled: bool
    type: str
    thresh_db: float
    ratio: float
    attack_ms: float
    release_ms: float
    wet_db: float
    dry_db: float
    detector_input: str
    env_tag: str
    env_type: str
    ramp_s: float
    preserve_silence: bool
    note: str


@dataclass(frozen=True)
class RecipeOp:
    """Base typed representation of a single declarative patch-recipe operation."""

    op: str
    track: int | str = 0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InsertJsfxOp(RecipeOp):
    """Patch operation inserting a JSFX plugin block onto a track or master bus."""

    js_path: str = ""
    sliders: tuple[float | int | str, ...] = ()
    custom_name: str = ""
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class InsertReaEqOp(RecipeOp):
    """Patch operation inserting a native Cockos ReaEQ block onto a track or master bus."""

    bands: tuple[dict[str, Any], ...] = ()
    custom_name: str = "Alchemist EQ"
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class SetJsfxSlidersOp(RecipeOp):
    """Compact patch operation setting multiple 1-indexed sliders on a JSFX instance."""

    fx: int | str = ""
    sliders: dict[int, Any] = field(default_factory=dict)
    nth: int = 0


@dataclass(frozen=True)
class SetTrackVolOp(RecipeOp):
    """Patch operation updating a track or master fader volume (dB) and optional pan."""

    vol_db: float | None = None
    pan: float | None = None


@dataclass(frozen=True)
class EditSendOp(RecipeOp):
    """Patch operation editing level, mute state, or tap mode of an AUXRECV send."""

    src_track: int | str = 0
    vol_db: float | None = None
    muted: bool | None = None
    mode: int | None = None


@dataclass(frozen=True)
class EditEnvelopeRegionOp(RecipeOp):
    """Patch operation transforming an automation envelope inside a song or time window."""

    env_type: str = "VOLENV2"
    mode: str = "scale_db"
    value: float = 0.0
    wet_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class PatchRecipe:
    """Validated top-level patch recipe containing typed ops and optional render/media config."""

    ops: tuple[RecipeOp, ...]
    song: str | None = None
    render: dict[str, Any] | None = None
    remap_media: dict[str, str] = field(default_factory=dict)
    remote_media_root: str | None = None


def _parse_recipe_op(op: Mapping[str, Any], index: int) -> RecipeOp:
    if not isinstance(op, Mapping):
        raise ValueError(f"Recipe op #{index} must be a mapping, got {type(op).__name__}")
    kind = str(op.get("op") or "").strip()
    if kind not in SUPPORTED_RECIPE_OPS:
        raise ValueError(f"Recipe op #{index} has missing/unknown op {kind!r}")
    track, raw, wr_raw = op.get("track", 0), dict(op), op.get("wet_range")
    wr: tuple[float, float] | None = None
    if wr_raw is not None:
        if not isinstance(wr_raw, Sequence) or isinstance(wr_raw, (str, bytes)) or len(wr_raw) < 2:
            raise ValueError(f"Recipe op #{index} ({kind}) has invalid 'wet_range': {wr_raw!r}")
        wr = (float(wr_raw[0]), float(wr_raw[1]))
    if kind == "insert_jsfx":
        if not str(op.get("js_path") or "").strip():
            raise ValueError(f"Recipe op #{index} (insert_jsfx) requires 'js_path'")
        return InsertJsfxOp(
            op=kind,
            track=track,
            raw=raw,
            js_path=str(op["js_path"]),
            sliders=tuple(op.get("sliders") or ()),
            custom_name=str(op.get("custom_name", "")),
            wet_range=wr,
        )
    if kind == "insert_reaeq":
        bands = op.get("bands")
        if not isinstance(bands, Sequence) or not bands:
            raise ValueError(f"Recipe op #{index} (insert_reaeq) requires non-empty 'bands'")
        return InsertReaEqOp(
            op=kind,
            track=track,
            raw=raw,
            bands=tuple(dict(b) for b in bands),
            custom_name=str(op.get("custom_name", "Alchemist EQ")),
            wet_range=wr,
        )
    if kind == "set_jsfx_sliders":
        sliders = op.get("sliders")
        if not isinstance(sliders, Mapping) or not sliders:
            raise ValueError(
                f"Recipe op #{index} (set_jsfx_sliders) requires non-empty 'sliders' dict"
            )
        norm = {int(k): v for k, v in sliders.items()}
        if any(not 1 <= k <= 64 for k in norm):
            raise ValueError("JSFX slider index must be 1..64")
        return SetJsfxSlidersOp(
            op=kind, track=track, raw=raw, fx=op["fx"], sliders=norm, nth=int(op.get("nth", 0) or 0)
        )
    if kind == "set_track_vol":
        return SetTrackVolOp(
            op=kind,
            track=track,
            raw=raw,
            vol_db=float(op["vol_db"]) if op.get("vol_db") is not None else None,
            pan=float(op["pan"]) if op.get("pan") is not None else None,
        )
    if kind == "edit_send":
        if "src_track" not in op:
            raise ValueError(f"Recipe op #{index} (edit_send) requires 'src_track'")
        return EditSendOp(
            op=kind,
            track=track,
            raw=raw,
            src_track=op["src_track"],
            vol_db=op.get("vol_db"),
            muted=op.get("muted"),
            mode=op.get("mode"),
        )
    if kind == "edit_envelope_region":
        return EditEnvelopeRegionOp(
            op=kind,
            track=track,
            raw=raw,
            env_type=str(op.get("env_type", "VOLENV2")),
            mode=str(op.get("mode", "scale_db")),
            value=float(op.get("value", 0.0)),
            wet_range=wr,
        )
    return RecipeOp(op=kind, track=track, raw=raw)


def validate_recipe(recipe: Mapping[str, Any]) -> PatchRecipe:
    """Validate a declarative recipe mapping against ``RecipeSchema``."""
    if not isinstance(recipe, Mapping):
        raise ValueError(f"Recipe must be a mapping, got {type(recipe).__name__}")
    raw_ops = recipe.get("ops", [])
    if not isinstance(raw_ops, Sequence) or isinstance(raw_ops, (str, bytes)):
        raise ValueError("Recipe 'ops' must be a sequence of op dicts")
    return PatchRecipe(
        ops=tuple(_parse_recipe_op(op, i) for i, op in enumerate(raw_ops)),
        song=str(recipe["song"]) if recipe.get("song") else None,
        render=dict(recipe["render"]) if isinstance(recipe.get("render"), Mapping) else None,
        remap_media={str(k): str(v) for k, v in (recipe.get("remap_media") or {}).items()},
        remote_media_root=str(recipe["remote_media_root"])
        if recipe.get("remote_media_root")
        else None,
    )


def expand_recipe_ops(ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand compact ``set_jsfx_sliders`` ops into sorted ``set_jsfx_slider`` ops."""
    out: list[dict[str, Any]] = []
    for op in ops:
        if op.get("op") != "set_jsfx_sliders":
            out.append(dict(op))
            continue
        sliders = op.get("sliders")
        if not isinstance(sliders, dict) or not sliders:
            raise ValueError("set_jsfx_sliders requires a non-empty 'sliders' dict")
        norm = {int(k): v for k, v in sliders.items()}
        for sidx in sorted(norm):
            if not 1 <= sidx <= 64:
                raise ValueError(f"JSFX slider index must be 1..64, got {sidx}")
            eop: dict[str, Any] = {
                "op": "set_jsfx_slider",
                "track": op.get("track", 0),
                "fx": op["fx"],
                "slider": sidx,
                "value": norm[sidx],
            }
            if op.get("nth") is not None:
                eop["nth"] = int(op["nth"])
            if "note" in op:
                eop["note"] = op["note"]
            out.append(eop)
    return out


def build_reaper_cli_hint(clone_path: Path) -> str:
    """Format the REAPER headless `-renderproject` CLI command for `clone_path`."""
    return f'REAPER -newinst -nosplash -ignoreerrors -renderproject "{clone_path}"'


__all__ = [
    "SUPPORTED_RECIPE_OPS",
    "EditEnvelopeRegionOp",
    "EditSendOp",
    "InsertJsfxOp",
    "InsertReaEqOp",
    "PatchRecipe",
    "RecipeOp",
    "RecipeOpDict",
    "SetJsfxSlidersOp",
    "SetTrackVolOp",
    "build_reaper_cli_hint",
    "expand_recipe_ops",
    "validate_recipe",
]
