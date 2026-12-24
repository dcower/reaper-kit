"""Headless stem-graph rendering SDK: ysfx JIT, DSP nodes, Graph IR, Renderer, MasterSession."""

from __future__ import annotations

from .cache import DEFAULT_DISK_CACHE_DIR, DISK_CACHE_PREFIXES, RenderCache, normalize_sections
from .dsp_nodes import (
    HAS_NUMBA,
    REACOMP_DET_MODE,
    REACOMP_MAKEUP_SCALE,
    _high_shelf_sos,
    _low_shelf_sos,
    _peaking_sos,
    _reaeq_band_sos,
    apply_reacomp,
    apply_reaeq,
    eval_envelope,
)
from .graph import Graph
from .jsfx_host import (
    jsfx_in_pins,
    jsfx_out_pins,
    parse_js_sliders,
    resolve_jsfx,
    run_jsfx,
    run_jsfx_automated,
)
from .master_session import (
    DEFAULT_PROXY_LIMITER_JS,
    PARITY_BANDS,
    MasterSession,
    build_proxy_master_graph,
    parity_vs_reference,
)
from .renderer import Renderer, default_workers
from .ysfx import JSFXChain, JSFXProcessor, find_ysfx_library, is_ysfx_available

__all__ = [
    "DEFAULT_DISK_CACHE_DIR",
    "DEFAULT_PROXY_LIMITER_JS",
    "DISK_CACHE_PREFIXES",
    "Graph",
    "HAS_NUMBA",
    "JSFXChain",
    "JSFXProcessor",
    "MasterSession",
    "PARITY_BANDS",
    "REACOMP_DET_MODE",
    "REACOMP_MAKEUP_SCALE",
    "RenderCache",
    "Renderer",
    "_high_shelf_sos",
    "_low_shelf_sos",
    "_peaking_sos",
    "_reaeq_band_sos",
    "apply_reacomp",
    "apply_reaeq",
    "build_proxy_master_graph",
    "default_workers",
    "eval_envelope",
    "find_ysfx_library",
    "is_ysfx_available",
    "jsfx_in_pins",
    "jsfx_out_pins",
    "normalize_sections",
    "parity_vs_reference",
    "parse_js_sliders",
    "resolve_jsfx",
    "run_jsfx",
    "run_jsfx_automated",
]
