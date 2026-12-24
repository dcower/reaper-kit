"""Pure-stdlib REAPER `.rpp` indexing, decoding, patching, linting, splicing, and analysis SDK."""

from __future__ import annotations

from .analyzers import (
    analyze_album,
    analyze_mute_fade_pairs,
    analyze_song,
    audit_song,
    compute_song_silence_gaps,
    diff_projects,
    generate_stem_plan,
    stem_plan,
)
from .bloat import analyze_bloat, generate_sync_manifest
from .blocks import (
    RENDER_CFG_WAV24,
    RENDER_CFG_WAV32,
    build_jsfx_block,
    build_parmenv_block,
    build_reaeq_block,
    build_volenv_block,
    make_muted_track_stub,
    wet_range_points,
    wrap_fxchain_block,
)
from .decoders_cockos import (
    BODE_FREQS_HZ,
    decode_cockos_plugin,
    decode_reacomp_chunk,
    decode_reaeq_chunk,
    decode_reafir_chunk,
    decode_reagate_chunk,
    decode_reatune_chunk,
    decode_reaxcomp_chunk,
    eval_reaeq_band_db,
    eval_reaeq_response_db,
    reaeq_norm_to_bw,
    reaeq_norm_to_db,
    reaeq_norm_to_hz,
    reapitch_norm_to_st,
)
from .decoders_jsfx import CockosChunkCodec, decode_js_sliders, decode_jsfx_named, decode_plugin_deep, parse_jsfx_slider_defs
from .indexer import RppIndex, read_envelope_points
from .inspect_fx_stereo import analyze_album_matrix, analyze_stereo, inspect_fx
from .inspect_midi_meter import analyze_midi_cc, analyze_midi_drums, analyze_meter
from .inspect_mix import analyze_eq_stack, analyze_gain_staging, resolve_track, trace_signal_path
from .inspect_timeline import analyze_arrangement, analyze_automation, analyze_stretch
from .linter import audit_recipe_artist_fx_touches, infer_core_bus_tracks, lint_recipe, lint_recipe_file
from .midi import extract_midi_notes_from_item, is_drum_track, parse_stretch_marker_shift, safe_midi_transpose, slice_midi_source_lines
from .patcher import BlastRadiusError, RppPatcher
from .recipe import (
    EditEnvelopeRegionOp,
    EditSendOp,
    InsertJsfxOp,
    InsertReaEqOp,
    PatchRecipe,
    SetJsfxSlidersOp,
    SetTrackVolOp,
    apply_patch_recipe,
    expand_recipe_ops,
    validate_recipe,
)
from .routing import (
    active_track_closure,
    analyze_routing,
    compute_routing_closure,
    detect_orphaned_sidechains,
    eval_env_simple,
    fmt_mmss,
    is_muted_by_muteenv_entire_window,
)
from .slim import build_slim_clone, prepare_render_clone, strip_fx_slots, strip_noop_fx_rpp
from .splicer import AuditionRegion, SpliceSegment, build_spliced_rpp, clone_and_slice_item
from .tokens import (
    decode_fx_b64_concat,
    detect_eol,
    encode_b64_lines,
    extract_b64_subblock_spans,
    lin_to_db,
    new_guid,
    read_fx_b64_blocks,
    split_rpp_tokens,
    splice_binary_span,
    splice_rpp_byte_spans,
    validate_rpp_balance,
)

__all__ = [
    "AuditionRegion", "BODE_FREQS_HZ", "BlastRadiusError", "CockosChunkCodec",
    "EditEnvelopeRegionOp", "EditSendOp", "InsertJsfxOp", "InsertReaEqOp",
    "PatchRecipe", "RENDER_CFG_WAV24", "RENDER_CFG_WAV32", "RppIndex", "RppPatcher",
    "SetJsfxSlidersOp", "SetTrackVolOp", "SpliceSegment",
    "active_track_closure", "analyze_album", "analyze_album_matrix", "analyze_arrangement",
    "analyze_automation", "analyze_bloat", "analyze_eq_stack", "analyze_gain_staging",
    "analyze_midi_cc", "analyze_midi_drums", "analyze_meter", "analyze_mute_fade_pairs",
    "analyze_routing", "analyze_song", "analyze_stereo", "analyze_stretch",
    "apply_patch_recipe", "audit_recipe_artist_fx_touches", "audit_song",
    "build_jsfx_block", "build_parmenv_block", "build_reaeq_block", "build_slim_clone",
    "build_spliced_rpp", "build_volenv_block", "clone_and_slice_item",
    "compute_routing_closure", "compute_song_silence_gaps", "decode_cockos_plugin",
    "decode_fx_b64_concat", "decode_js_sliders", "decode_jsfx_named", "decode_plugin_deep",
    "decode_reacomp_chunk", "decode_reaeq_chunk", "decode_reafir_chunk",
    "decode_reagate_chunk", "decode_reatune_chunk", "decode_reaxcomp_chunk",
    "detect_eol", "detect_orphaned_sidechains", "diff_projects", "encode_b64_lines",
    "eval_env_simple", "eval_reaeq_band_db", "eval_reaeq_response_db", "expand_recipe_ops",
    "extract_b64_subblock_spans", "extract_midi_notes_from_item", "fmt_mmss",
    "generate_stem_plan", "generate_sync_manifest", "infer_core_bus_tracks", "inspect_fx",
    "is_drum_track", "is_muted_by_muteenv_entire_window", "lin_to_db", "lint_recipe",
    "lint_recipe_file", "make_muted_track_stub", "new_guid", "parse_jsfx_slider_defs",
    "parse_stretch_marker_shift", "prepare_render_clone", "read_envelope_points",
    "read_fx_b64_blocks", "reaeq_norm_to_bw", "reaeq_norm_to_db", "reaeq_norm_to_hz",
    "reapitch_norm_to_st", "resolve_track", "safe_midi_transpose",
    "slice_midi_source_lines", "splice_binary_span", "splice_rpp_byte_spans",
    "split_rpp_tokens", "stem_plan", "strip_fx_slots", "strip_noop_fx_rpp",
    "trace_signal_path", "validate_rpp_balance", "validate_recipe", "wet_range_points",
    "wrap_fxchain_block",
]
