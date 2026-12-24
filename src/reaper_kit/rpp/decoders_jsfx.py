"""Pure-stdlib JSFX slider header decoder and pluggable ChunkCodecRegistry dispatcher."""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, JsfxSearchPath
from .decoders_cockos import decode_cockos_plugin
from .tokens import split_rpp_tokens

_JSFX_SLIDER_RE = re.compile(
    r"^slider(\d+)\s*:\s*"
    r"(?:(?P<var>[A-Za-z_][A-Za-z0-9_.]*)\s*=\s*)?"
    r"(?P<default>[^<,\s]+)?"
    r"(?:<(?P<range>[^>]*)>)?"
    r"(?P<label>.*)$"
)
_ENUM_RE = re.compile(r"\{([^}]*)\}")


def decode_js_sliders(rpp_path: str | Path, byte_start: int, byte_end: int) -> list[str]:
    """Read the slider parameter tokens from a `<JS ...>` block byte span."""
    with open(rpp_path, "rb") as f:
        f.seek(int(byte_start))
        chunk = f.read(max(0, int(byte_end) - int(byte_start))).decode("utf-8", errors="replace")
    lines = [ln.strip() for ln in chunk.splitlines()[1:] if ln.strip() and ln.strip() != ">"]
    if not lines:
        return []
    return split_rpp_tokens(lines[0])


@functools.lru_cache(maxsize=256)
def _parse_jsfx_defs_cached(
    js_path: str, roots_key: tuple[tuple[str, str], ...]
) -> dict[int, dict[str, Any]]:
    sp = JsfxSearchPath([(prefix, Path(root)) for prefix, root in roots_key])
    try:
        found = sp.resolve(js_path)
    except FileNotFoundError:
        return {}
    try:
        text = found.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}

    defs: dict[int, dict[str, Any]] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("@"):
            break
        m = _JSFX_SLIDER_RE.match(s)
        if not m:
            continue
        snum = int(m.group(1))
        lbl_raw = m.group("label").strip()
        hidden = lbl_raw.startswith("-")
        label = lbl_raw.lstrip("-").strip() or m.group("var") or f"slider{snum}"
        rng = m.group("range") or ""
        em = _ENUM_RE.search(rng)
        enums = [x.strip() for x in em.group(1).split(",")] if em else []
        defs[snum] = {"label": label, "hidden": hidden, "enums": enums}
    return defs


def parse_jsfx_slider_defs(
    js_path: str,
    search_path: JsfxSearchPath | None = None,
) -> dict[int, dict[str, Any]]:
    """Locate a JSFX effect via `JsfxSearchPath` and parse its `sliderN:...` header metadata."""
    rel = (js_path or "").replace("\\", "/").strip()
    if not rel:
        return {}
    sp = search_path if search_path is not None else JsfxSearchPath.default()
    roots_key = tuple((prefix, str(root)) for prefix, root in sp.iter_dirs())
    return dict(_parse_jsfx_defs_cached(rel, roots_key))


def decode_jsfx_named(
    js_path: str,
    js_sliders: str,
    search_path: JsfxSearchPath | None = None,
) -> dict[str, Any]:
    """Decode positional JSFX slider tokens into named parameters using JSFX effect headers."""
    if not js_sliders:
        return {}
    tokens = split_rpp_tokens(js_sliders)
    defs = parse_jsfx_slider_defs(js_path, search_path=search_path)
    named: dict[str, Any] = {}
    for snum, meta in sorted(defs.items()):
        if meta["hidden"]:
            continue
        idx = snum - 1
        if idx >= len(tokens) or tokens[idx] == "-":
            continue
        raw_v = tokens[idx]
        try:
            fval = float(raw_v)
            enums = meta["enums"]
            if enums:
                ei = round(fval)
                val: Any = f"{ei} ({enums[ei]})" if 0 <= ei < len(enums) else round(fval, 3)
            else:
                val = int(fval) if abs(fval - round(fval)) < 1e-6 else round(fval, 3)
        except ValueError:
            val = raw_v
        named[meta["label"]] = val

    out: dict[str, Any] = {"js_path": js_path}
    if named:
        out["params"] = named
        if js_path.lower() == "utility/volume" and "Max Volume (dB)" in named:
            mv = named["Max Volume (dB)"]
            if isinstance(mv, (int, float)) and mv <= 6.0:
                out["hard_clip_ceiling_db"] = mv
    else:
        out["sliders"] = js_sliders[:120]
    return out


class CockosChunkCodec:
    """Adapter exposing Cockos native FX decoders via the `ChunkCodec` protocol."""

    name = "cockos"
    _TOKENS = ("reaeq", "reaxcomp", "reacomp", "reagate", "reafir", "reatune")

    def matches(self, fx_row: Mapping[str, Any]) -> bool:
        low = str(fx_row.get("name", "")).lower()
        return any(tok in low for tok in self._TOKENS)

    def decode(self, rpp_path: Path, byte_start: int, byte_end: int) -> dict[str, Any]:
        span = max(0, int(byte_end) - int(byte_start))
        if span <= 0:
            return {}
        with open(rpp_path, "rb") as f:
            f.seek(int(byte_start))
            header = f.read(min(4096, span)).splitlines()[:1]
        name = header[0].decode("utf-8", errors="replace") if header else ""
        return decode_cockos_plugin(
            rpp_path, {"name": name, "byte_start": byte_start, "byte_end": byte_end}
        )

    def is_noop(self, rpp_path: Path, fx_row: Mapping[str, Any]) -> bool:
        return False


def decode_plugin_deep(
    rpp_path: str | Path,
    fx: Mapping[str, Any],
    *,
    search_path: JsfxSearchPath | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> dict[str, Any]:
    """Dispatch to Cockos native decoders, optional `ChunkCodecRegistry`, or JSFX header parser."""
    fx_dict = dict(fx)
    cockos = decode_cockos_plugin(rpp_path, fx_dict)
    if cockos:
        return cockos

    if codecs is not None:
        codec = codecs.find(fx_dict)
        if codec is not None:
            decoded = codec.decode(
                Path(rpp_path), int(fx_dict["byte_start"]), int(fx_dict["byte_end"])
            )
            if decoded:
                return decoded if "decoder" in decoded else {"decoder": codec.name, **decoded}

    if fx_dict.get("plugin_type") == "JS" and fx_dict.get("js_sliders"):
        d = decode_jsfx_named(
            str(fx_dict.get("js_path") or fx_dict.get("name") or ""),
            str(fx_dict["js_sliders"]),
            search_path=search_path,
        )
        return {"decoder": "JSFX", **d} if d else {}
    return {}


_load_jsfx_slider_defs = parse_jsfx_slider_defs

__all__ = [
    "CockosChunkCodec",
    "_load_jsfx_slider_defs",
    "decode_js_sliders",
    "decode_jsfx_named",
    "decode_plugin_deep",
    "parse_jsfx_slider_defs",
]
