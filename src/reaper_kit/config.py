"""Configuration, safety policies, JSFX search paths, and extension registries for reaper_kit."""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


def _norm_js_path(js_path: str | None) -> str:
    return (js_path or "").strip().replace("\\", "/").lower()


def _slider_float(sliders: Sequence[Any], idx0: int, default: float | None = None) -> float | None:
    if idx0 < 0 or idx0 >= len(sliders) or sliders[idx0] in (None, "-"):
        return default
    try:
        return float(sliders[idx0])
    except (TypeError, ValueError):
        return default


def default_jsfx_search_paths() -> tuple[Path, ...]:
    """Return cross-platform stock REAPER JSFX directories plus REAPER_EFFECTS_PATH entries."""
    dirs = [
        Path(e.strip()).expanduser()
        for e in os.environ.get("REAPER_EFFECTS_PATH", "").split(os.pathsep)
        if e.strip()
    ]
    home = Path.home()
    if sys.platform == "darwin":
        dirs += [
            Path("/Applications/REAPER.app/Contents/InstallFiles/Effects"),
            home / "Library/Application Support/REAPER/Effects",
        ]
    elif sys.platform.startswith("win"):
        pf = Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
        ad = Path(os.environ.get("APPDATA", str(home / "AppData/Roaming")))
        dirs += [
            pf / "REAPER (x64)/InstallData/Effects",
            pf / "REAPER/InstallData/Effects",
            ad / "REAPER/Effects",
        ]
    else:
        xdg = Path(os.environ.get("XDG_CONFIG_HOME", str(home / ".config")))
        dirs += [
            xdg / "REAPER/Effects",
            Path("/opt/REAPER/InstallData/Effects"),
            Path("/usr/local/share/REAPER/Effects"),
        ]
    return tuple(dirs)


@dataclass(frozen=True)
class ProtectionPolicy:
    """Declarative mutation-safety policy for .rpp patching, slimming, and recipe linting."""

    no_overwrite_source: bool = True
    protected_paths: frozenset[Path] = frozenset()
    protected_filenames: frozenset[str] = frozenset()
    protected_fx_slots: frozenset[tuple[int, int]] = frozenset()
    protect_automated_fx: bool = True
    warn_on_programenv: bool = True
    utility_fx_tokens: tuple[str, ...] = ("reaeq", "reacomp", "reaxcomp", "utility/volume")
    core_bus_tracks: frozenset[int] | None = None
    blast_radius_multi_song_threshold: int = 3
    blast_radius_album_wide_threshold: int = 10

    def is_path_protected(self, path: str | Path) -> bool:
        p = Path(path).expanduser().resolve()
        return p.name in self.protected_filenames or any(
            p == q.expanduser().resolve() for q in self.protected_paths
        )

    def is_fx_protected(self, track_idx: int, slot_idx: int, *, has_parmenv: bool = False) -> bool:
        return (int(track_idx), int(slot_idx)) in self.protected_fx_slots or bool(
            self.protect_automated_fx and has_parmenv
        )

    def is_utility_fx(self, fx_name: str | None) -> bool:
        low = (fx_name or "").lower()
        return any(tok.lower() in low for tok in self.utility_fx_tokens)


@dataclass(frozen=True)
class PluginMeta:
    """Safety and DSP-classification descriptor for a JSFX plugin."""

    js_path: str
    is_phase_or_iir: bool = False
    is_nonlinear: bool = False
    ceiling_slider_idx: int | None = None
    positive_boost_sliders: tuple[int, ...] = ()
    phase_guard_slider_idx: int | None = None
    phase_guard_max_corr: float = 0.05
    nonlinear_predicate: Callable[[Sequence[float | None]], tuple[bool, str]] | None = None
    ceiling_predicate: Callable[[Sequence[float | None]], tuple[float | None, str]] | None = None
    boost_predicate: Callable[[Sequence[float | None]], float] | None = None


class JsfxSearchPath:
    """Ordered JSFX root resolver supporting optional namespace prefixes."""

    def __init__(self, roots: Sequence[Path | tuple[str, Path]] = ()) -> None:
        self._entries: list[tuple[str, Path]] = []
        for item in roots:
            self.add_dir(item[1], prefix=item[0]) if isinstance(item, tuple) else self.add_dir(item)

    @classmethod
    def default(cls) -> JsfxSearchPath:
        return cls(default_jsfx_search_paths())

    def add_dir(self, path: str | Path, prefix: str = "") -> None:
        entry = (prefix.strip().replace("\\", "/").strip("/").lower(), Path(path).expanduser())
        if entry not in self._entries:
            self._entries.append(entry)

    def with_dir(self, path: str | Path, prefix: str = "") -> JsfxSearchPath:
        entry = (prefix.strip().replace("\\", "/").strip("/").lower(), Path(path).expanduser())
        clone = JsfxSearchPath()
        clone._entries = [entry, *(e for e in self._entries if e != entry)]
        return clone

    def iter_dirs(self) -> Iterator[tuple[str, Path]]:
        yield from self._entries

    def resolve(self, js_path: str) -> Path:
        raw = js_path.strip().replace("\\", "/")
        rel_lower = raw.lower()
        for prefix, root in self._entries:
            if not root.is_dir():
                continue
            if prefix:
                if not rel_lower.startswith(prefix + "/"):
                    continue
                candidates = [root / raw[len(prefix) + 1 :], root / raw]
            else:
                candidates = [root / raw]
            for cand in candidates:
                if cand.is_file():
                    return cand
                if not cand.suffix and cand.with_suffix(".jsfx").is_file():
                    return cand.with_suffix(".jsfx")
            target = root / raw
            if target.parent.is_dir():
                want = target.name.lower()
                for child in target.parent.iterdir():
                    if child.is_file() and child.name.lower() in (want, f"{want}.jsfx"):
                        return child
        raise FileNotFoundError(f"JSFX effect not found in search paths: {js_path!r}")

    def exists(self, js_path: str) -> bool:
        try:
            self.resolve(js_path)
            return True
        except FileNotFoundError:
            return False


_STOCK_PHASE_OR_IIR_TOKENS = (
    "allpass",
    "hilbert",
    "phaser",
    "filters/",
    "bandsplitter",
    "bandeq",
    "time_adjustment",
)
_STOCK_NONLINEAR_TOKENS = (
    "guitar/distortion",
    "sstillwell/eventhorizon",
    "sstillwell/badbussmojo",
    "sstillwell/exciter",
    "loser/waveshapingdstr",
    "liteon/nonlinear",
    "liteon/waveshapermulti",
)


def _sat_nl(sl: Sequence[float | None]) -> tuple[bool, str]:
    amt = _slider_float(sl, 0, 1.0)
    return (amt is not None and amt > 0.0), (
        f"loser/Saturation({amt:g}%)" if amt is not None else "loser/Saturation"
    )


def _lim_nl(name: str) -> Callable[[Sequence[float | None]], tuple[bool, str]]:
    def _pred(sl: Sequence[float | None]) -> tuple[bool, str]:
        thr, ceil_db = _slider_float(sl, 0, 0.0), _slider_float(sl, 3, _slider_float(sl, 0, 0.0))
        return True, (
            f"{name}(thr={thr:g},ceil={ceil_db:g}dB)"
            if thr is not None and ceil_db is not None
            else name
        )

    return _pred


def _lim_ceil(name: str) -> Callable[[Sequence[float | None]], tuple[float | None, str]]:
    return lambda sl: (_slider_float(sl, 3, _slider_float(sl, 0, 0.0)), name)


class PluginRegistry:
    """Extensible registry of JSFX search paths, plugin safety metadata, and proxy limiters."""

    def __init__(
        self,
        search_path: JsfxSearchPath | None = None,
        *,
        phase_or_iir_tokens: Sequence[str] = _STOCK_PHASE_OR_IIR_TOKENS,
        nonlinear_tokens: Sequence[str] = _STOCK_NONLINEAR_TOKENS,
        proxy_limiter_js_path: str | None = None,
    ) -> None:
        self.search_path = search_path if search_path is not None else JsfxSearchPath.default()
        self._meta: dict[str, PluginMeta] = {}
        self.phase_or_iir_tokens = tuple(t.lower() for t in phase_or_iir_tokens)
        self.nonlinear_tokens = tuple(t.lower() for t in nonlinear_tokens)
        self.proxy_limiter_js_path = proxy_limiter_js_path

    @classmethod
    def default(cls) -> PluginRegistry:
        reg = cls(proxy_limiter_js_path="loser/masterLimiter")
        for meta in (
            PluginMeta("loser/saturation", is_nonlinear=True, nonlinear_predicate=_sat_nl),
            PluginMeta(
                "schwa/soft_clipper",
                is_nonlinear=True,
                ceiling_slider_idx=1,
                positive_boost_sliders=(0,),
                nonlinear_predicate=lambda sl: (
                    True,
                    f"schwa/soft_clipper(ceil={_slider_float(sl, 1, 0.0):g}dB)",
                ),
            ),
            PluginMeta(
                "loser/mga_jslimiterst",
                is_nonlinear=True,
                ceiling_slider_idx=3,
                nonlinear_predicate=_lim_nl("loser/MGA_JSLimiterST"),
                ceiling_predicate=_lim_ceil("loser/MGA_JSLimiterST"),
            ),
            PluginMeta(
                "loser/mga_jslimiter",
                is_nonlinear=True,
                ceiling_slider_idx=3,
                nonlinear_predicate=_lim_nl("loser/MGA_JSLimiter"),
                ceiling_predicate=_lim_ceil("loser/MGA_JSLimiter"),
            ),
            PluginMeta(
                "loser/masterlimiter",
                is_nonlinear=True,
                ceiling_slider_idx=3,
                nonlinear_predicate=_lim_nl("loser/masterLimiter"),
                ceiling_predicate=_lim_ceil("loser/masterLimiter"),
            ),
            PluginMeta("utility/volume", positive_boost_sliders=(0,)),
            PluginMeta("delay/time_adjustment", is_phase_or_iir=True),
            PluginMeta("utility/phase_adjust", is_phase_or_iir=True),
        ):
            reg.register(meta)
        return reg

    def add_search_dir(self, path: str | Path, prefix: str = "") -> None:
        self.search_path.add_dir(path, prefix=prefix)

    def with_search_dir(self, path: str | Path, prefix: str = "") -> PluginRegistry:
        clone = PluginRegistry(
            self.search_path.with_dir(path, prefix=prefix),
            phase_or_iir_tokens=self.phase_or_iir_tokens,
            nonlinear_tokens=self.nonlinear_tokens,
            proxy_limiter_js_path=self.proxy_limiter_js_path,
        )
        clone._meta = dict(self._meta)
        return clone

    def register(self, meta: PluginMeta) -> None:
        self._meta[_norm_js_path(meta.js_path)] = meta

    def get(self, js_path: str | None) -> PluginMeta | None:
        return self._meta.get(_norm_js_path(js_path))

    def resolve_jsfx(self, js_path: str) -> Path:
        return self.search_path.resolve(js_path)

    def classify_phase_or_iir(self, op: Mapping[str, Any]) -> tuple[bool, str]:
        kind = str(op.get("op", ""))
        if kind == "insert_reaeq":
            return True, "insert_reaeq (IIR biquad filter bank)"
        if kind != "insert_jsfx":
            return False, ""
        jp = _norm_js_path(op.get("js_path"))
        meta = self._meta.get(jp)
        if meta is not None and meta.is_phase_or_iir:
            return True, jp
        return next(((True, jp) for tok in self.phase_or_iir_tokens if tok in jp), (False, ""))

    def classify_nonlinear(self, op: Mapping[str, Any]) -> tuple[bool, str]:
        if str(op.get("op", "")) != "insert_jsfx" or bool(op.get("bypassed", False)):
            return False, ""
        jp, sl = _norm_js_path(op.get("js_path")), list(op.get("sliders") or [])
        meta = self._meta.get(jp)
        if meta is not None:
            if meta.nonlinear_predicate is not None:
                return meta.nonlinear_predicate(sl)
            if meta.is_nonlinear:
                return True, str(op.get("js_path") or jp)
        return next(((True, jp) for tok in self.nonlinear_tokens if tok in jp), (False, ""))

    def extract_ceiling_db(self, op: Mapping[str, Any]) -> tuple[float | None, str]:
        if str(op.get("op", "")) != "insert_jsfx" or bool(op.get("bypassed", False)):
            return None, ""
        jp, sl = _norm_js_path(op.get("js_path")), list(op.get("sliders") or [])
        meta = self._meta.get(jp)
        if meta is None:
            return None, ""
        if meta.ceiling_predicate is not None:
            return meta.ceiling_predicate(sl)
        return (
            (_slider_float(sl, meta.ceiling_slider_idx), str(op.get("js_path") or jp))
            if meta.ceiling_slider_idx is not None
            else (None, "")
        )

    def estimate_boost_db(self, op: Mapping[str, Any]) -> float:
        if str(op.get("op", "")) != "insert_jsfx" or bool(op.get("bypassed", False)):
            return 0.0
        meta, sl = self._meta.get(_norm_js_path(op.get("js_path"))), list(op.get("sliders") or [])
        if meta is None:
            return 0.0
        if meta.boost_predicate is not None:
            return float(meta.boost_predicate(sl))
        return sum(
            v
            for i in meta.positive_boost_sliders
            if (v := _slider_float(sl, i, 0.0)) is not None and v > 0.0
        )

    def check_phase_guard(self, op: Mapping[str, Any]) -> str | None:
        if str(op.get("op", "")) != "insert_jsfx" or bool(op.get("bypassed", False)):
            return None
        meta = self._meta.get(_norm_js_path(op.get("js_path")))
        if meta is None or meta.phase_guard_slider_idx is None:
            return None
        val = _slider_float(list(op.get("sliders") or []), meta.phase_guard_slider_idx)
        if val is not None and val > meta.phase_guard_max_corr:
            return f"{op.get('js_path')}: slider{meta.phase_guard_slider_idx + 1}={val:g} exceeds phase_guard_max_corr={meta.phase_guard_max_corr:g}"
        return None


@runtime_checkable
class ChunkCodec(Protocol):
    """Protocol for pluggable binary FX chunk decoders and noop detectors."""

    name: str

    def matches(self, fx_row: Mapping[str, Any]) -> bool: ...
    def decode(self, rpp_path: Path, byte_start: int, byte_end: int) -> dict[str, Any]: ...
    def is_noop(self, rpp_path: Path, fx_row: Mapping[str, Any]) -> bool: ...


class ChunkCodecRegistry:
    """Registry for optional third-party binary FX chunk decoders and noop classifiers."""

    def __init__(self, codecs: Sequence[ChunkCodec] = ()) -> None:
        self._codecs: list[ChunkCodec] = []
        for codec in codecs:
            self.register(codec)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self._codecs)

    def register(self, codec: ChunkCodec) -> None:
        self._codecs = [c for c in self._codecs if c.name != codec.name] + [codec]

    def unregister(self, name: str) -> bool:
        before = len(self._codecs)
        self._codecs = [c for c in self._codecs if c.name != name]
        return len(self._codecs) != before

    def find(self, fx_row: Mapping[str, Any]) -> ChunkCodec | None:
        return next((c for c in self._codecs if c.matches(fx_row)), None)

    def decode(self, rpp_path: str | Path, fx_row: Mapping[str, Any]) -> dict[str, Any] | None:
        codec = self.find(fx_row)
        return (
            None
            if codec is None
            else codec.decode(Path(rpp_path), int(fx_row["byte_start"]), int(fx_row["byte_end"]))
        )

    def is_noop(self, rpp_path: str | Path, fx_row: Mapping[str, Any]) -> bool:
        codec = self.find(fx_row)
        return False if codec is None else bool(codec.is_noop(Path(rpp_path), fx_row))


@dataclass
class ReaperKitConfig:
    """Top-level dependency-injection container for reaper_kit operations."""

    policy: ProtectionPolicy = field(default_factory=ProtectionPolicy)
    plugins: PluginRegistry = field(default_factory=PluginRegistry.default)
    codecs: ChunkCodecRegistry = field(default_factory=ChunkCodecRegistry)
    cache_dir: Path | None = None

    def resolved_cache_dir(self) -> Path:
        if self.cache_dir is not None:
            return Path(self.cache_dir).expanduser()
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        return Path(xdg) / "reaper_kit" if xdg else Path(tempfile.gettempdir()) / "reaper_kit_cache"


def default_config() -> ReaperKitConfig:
    """Create a default `ReaperKitConfig` instance with stock policies and plugin metadata."""
    return ReaperKitConfig()


def default_plugin_registry() -> PluginRegistry:
    """Create a default `PluginRegistry` populated with stock REAPER JSFX metadata."""
    return PluginRegistry.default()
