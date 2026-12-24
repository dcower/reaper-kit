"""Standalone, zero-PyTorch Python SDK for inspecting, patching, splicing, and rendering REAPER projects."""

from __future__ import annotations

import importlib
from typing import Any

from . import config, rpp
from .config import (
    ChunkCodec,
    ChunkCodecRegistry,
    JsfxSearchPath,
    PluginMeta,
    PluginRegistry,
    ProtectionPolicy,
    ReaperKitConfig,
    default_config,
    default_jsfx_search_paths,
    default_plugin_registry,
)
from .rpp import (
    BlastRadiusError,
    RppIndex,
    RppPatcher,
    analyze_album,
    analyze_bloat,
    analyze_routing,
    analyze_song,
    apply_patch_recipe,
    audit_song,
    build_slim_clone,
    build_spliced_rpp,
    diff_projects,
    lint_recipe,
    lint_recipe_file,
    prepare_render_clone,
    validate_rpp_balance,
)

__version__ = "0.1.0"

_LAZY_SUBMODULES = frozenset({"render", "stems"})


def __getattr__(name: str) -> Any:
    """Lazily import optional audio-bearing subpackages (`render`, `stems`)."""
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)


__all__ = [
    "BlastRadiusError",
    "ChunkCodec",
    "ChunkCodecRegistry",
    "JsfxSearchPath",
    "PluginMeta",
    "PluginRegistry",
    "ProtectionPolicy",
    "ReaperKitConfig",
    "RppIndex",
    "RppPatcher",
    "__version__",
    "analyze_album",
    "analyze_bloat",
    "analyze_routing",
    "analyze_song",
    "apply_patch_recipe",
    "audit_song",
    "build_slim_clone",
    "build_spliced_rpp",
    "config",
    "default_config",
    "default_jsfx_search_paths",
    "default_plugin_registry",
    "diff_projects",
    "lint_recipe",
    "lint_recipe_file",
    "prepare_render_clone",
    "render",
    "rpp",
    "stems",
    "validate_rpp_balance",
]
