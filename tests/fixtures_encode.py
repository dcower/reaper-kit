"""Binary VST chunk and RPP block encoders for synthetic test fixtures."""

from __future__ import annotations

import base64
import struct
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_SR = 44100


def encode_reaeq_vst_lines(
    bands: list[dict[str, Any]],
    *,
    custom_name: str = "",
    global_gain_db: float = 0.0,
    indent: str = "      ",
) -> list[str]:
    """Encode a valid Cockos ReaEQ VST2 block with accurate state-size header."""
    type_map = {
        "ls": 0,
        "lowshelf": 0,
        "hs": 1,
        "highshelf": 1,
        "lpf": 3,
        "lowpass": 3,
        "hpf": 4,
        "highpass": 4,
        "notch": 6,
        "bandpass": 7,
        "band": 8,
        "bell": 8,
    }
    state = bytearray(struct.pack("<2i", 33, len(bands)))
    for b in bands:
        raw_t = b.get("type", "band")
        btype = type_map.get(str(raw_t).lower(), 8) if isinstance(raw_t, str) else int(raw_t)
        en = 1 if b.get("enabled", True) else 0
        freq = float(b["freq_hz"])
        gain_lin = 10.0 ** (float(b.get("gain_db", 0.0)) / 20.0)
        bw = float(b.get("bw_oct", 1.0))
        state += struct.pack("<2i3dB", btype, en, freq, gain_lin, bw, 1)
    gg_lin = 10.0 ** (float(global_gain_db) / 20.0)
    state += (
        struct.pack("<2i", 1, 1) + struct.pack("<d", gg_lin) + struct.pack("<4i", 0, 596, 368, 2)
    )

    header = struct.pack(
        "<15i",
        1919247729,
        -17998098,
        2,
        1,
        0,
        2,
        0,
        2,
        1,
        0,
        2,
        0,
        len(state),
        1,
        1048576,
    )
    trailer = b"\x00Program 1\x00\x10\x00\x00\x00"
    st_b64 = base64.b64encode(bytes(state)).decode("ascii")
    lines = [
        f'{indent}<VST "VST: ReaEQ (Cockos)" reaeq.vst.dylib 0 "{custom_name}" 1919247729<56535472656571726561657100000000> ""',
        f"{indent}  {base64.b64encode(header).decode('ascii')}",
    ]
    for i in range(0, len(st_b64), 128):
        lines.append(f"{indent}  {st_b64[i : i + 128]}")
    lines.append(f"{indent}  {base64.b64encode(trailer).decode('ascii')}")
    lines.append(f"{indent}>")
    return lines


def encode_reacomp_vst_lines(
    *,
    thresh_db: float = -16.0,
    ratio: float = 3.0,
    attack_ms: float = 12.0,
    release_ms: float = 120.0,
    hpf_hz: float = 80.0,
    lpf_hz: float = 20000.0,
    detector_id: int = 0,
    dry_db: float = -120.0,
    wet_db: float = 0.0,
    rms_ms: float = 5.0,
    knee_db: float = 2.0,
    custom_name: str = "",
    indent: str = "      ",
) -> list[str]:
    """Encode a valid Cockos ReaComp VST2 block compatible with decoders.decode_reacomp."""
    vals = [0.0] * 18
    vals[0] = 10.0 ** (thresh_db / 20.0)
    vals[1] = max(0.0, min(1.0, (ratio - 1.0) / 99.0))
    vals[2] = max(0.0, min(1.0, attack_ms / 500.0))
    vals[3] = max(0.0, min(1.0, release_ms / 5000.0))
    vals[6] = max(0.0, min(1.0, lpf_hz / 20000.0))
    vals[7] = max(0.0, min(1.0, hpf_hz / 20000.0))
    vals[8] = detector_id / 1024.0
    vals[10] = 0.0 if dry_db <= -100.0 else 10.0 ** (dry_db / 20.0)
    vals[11] = 0.0 if wet_db <= -100.0 else 10.0 ** (wet_db / 20.0)
    vals[13] = max(0.0, min(1.0, rms_ms / 100.0))
    vals[14] = max(0.0, min(1.0, knee_db / 24.0))
    vals[15] = 0.0
    vals[16] = 0.0
    state = b"\xef\xbe\xad\xde" + struct.pack("<I", 1) + struct.pack(f"<{len(vals)}f", *vals)
    header = struct.pack(
        "<15i",
        1919247213,
        -17998098,
        4,
        1,
        0,
        2,
        0,
        2,
        1,
        0,
        2,
        0,
        len(state),
        1,
        1048576,
    )
    trailer = b"\x00Program 1\x00\x10\x00\x00\x00"
    b64_state = base64.b64encode(state).decode("ascii")
    lines = [
        f'{indent}<VST "VST: ReaComp (Cockos)" reacomp.vst.dylib 0 "{custom_name}" 1919247213<56535472636d70726561636f6d700000> ""',
        f"{indent}  {base64.b64encode(header).decode('ascii')}",
    ]
    for i in range(0, len(b64_state), 128):
        lines.append(f"{indent}  {b64_state[i : i + 128]}")
    lines.append(f"{indent}  {base64.b64encode(trailer).decode('ascii')}")
    lines.append(f"{indent}>")
    return lines


def _jsfx_lines(
    js_path: str,
    sliders: list[float | str],
    *,
    custom_name: str = "",
    guid: str,
    bypassed: bool = False,
    wet: float = 1.0,
    indent: str = "      ",
    parmenv: list[str] | None = None,
) -> list[str]:
    padded = [str(s) for s in sliders]
    while len(padded) < 64:
        padded.append("-")
    out = [
        f"{indent}BYPASS {1 if bypassed else 0} 0 0",
        f'{indent}<JS {js_path} "{custom_name}"',
        f"{indent}  {' '.join(padded)}",
        f"{indent}>",
    ]
    if abs(wet - 1.0) > 1e-6:
        out.append(f"{indent}WET {wet:.6f}")
    out.append(f"{indent}FLOATPOS 0 0 0 0")
    out.append(f"{indent}FXID {guid}")
    if parmenv:
        out.extend(parmenv)
    return out


def _audio_item_lines(
    wav_path: Path,
    pos_s: float,
    len_s: float,
    name: str,
    iid: int,
    guid: str,
    iguid: str,
    *,
    fadein_s: float = 0.01,
    fadeout_s: float = 0.02,
    mute: int = 0,
) -> list[str]:
    return [
        "    <ITEM",
        f"      POSITION {pos_s:.6f}",
        "      SNAPOFFS 0",
        f"      LENGTH {len_s:.6f}",
        "      LOOP 0",
        "      ALLTAKES 0",
        f"      FADEIN 1 {fadein_s:.6f} 0 1 0 0 0",
        f"      FADEOUT 1 {fadeout_s:.6f} 0 1 0 0 0",
        f"      MUTE {mute} 0",
        "      SEL 0",
        f"      IGUID {iguid}",
        f"      IID {iid}",
        f'      NAME "{name}"',
        "      VOLPAN 1 0 1 -1",
        "      SOFFS 0",
        "      PLAYRATE 1 1 0 -1 0 0.0025",
        "      CHANMODE 0",
        f"      GUID {guid}",
        "      <SOURCE WAVE",
        f'        FILE "{wav_path}"',
        "      >",
        "    >",
    ]


def _midi_item_lines(
    pos_s: float, len_s: float, name: str, iid: int, guid: str, iguid: str, sguid: str
) -> list[str]:
    return [
        "    <ITEM",
        f"      POSITION {pos_s:.6f}",
        "      SNAPOFFS 0",
        f"      LENGTH {len_s:.6f}",
        "      LOOP 0",
        "      ALLTAKES 0",
        "      FADEIN 1 0 0 1 0 0 0",
        "      FADEOUT 1 0 0 1 0 0 0",
        "      MUTE 0 0",
        "      SEL 0",
        f"      IGUID {iguid}",
        f"      IID {iid}",
        f'      NAME "{name}"',
        "      VOLPAN 1 0 1 -1",
        "      SOFFS 0",
        "      PLAYRATE 1 1 0 -1 0 0.0025",
        "      CHANMODE 0",
        f"      GUID {guid}",
        "      <SOURCE MIDI",
        "        HASDATA 1 960 QN",
        "        E 0 90 3c 64",
        "        E 960 80 3c 00",
        "        E 960 90 40 5e",
        "        E 960 80 40 00",
        "        E 960 90 43 60",
        "        E 960 80 43 00",
        "        E 960 b0 7b 00",
        f"        GUID {sguid}",
        "      >",
        "    >",
    ]


def _synthesize_stems(stem_dir: Path, dur_s: float, sr: int) -> dict[str, Path]:
    """Generate 4 deterministic stereo float32 WAV stems."""
    stem_dir.mkdir(parents=True, exist_ok=True)
    n = round(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Kick: damped pitch-envelope sine pulse every 0.5s
    beat_phase = np.mod(t, 0.5)
    kick_env = np.exp(-beat_phase * 14.0) * (1.0 - np.exp(-beat_phase * 400.0))
    kick_freq = 55.0 + 90.0 * np.exp(-beat_phase * 35.0)
    kick_sig = (0.42 * kick_env * np.sin(2.0 * np.pi * kick_freq * beat_phase)).astype(np.float32)
    kick = np.stack([kick_sig, kick_sig], axis=1)

    # 2. Bass: harmonic groove with mild ducking envelope around kick hits
    duck = 0.65 + 0.35 * (1.0 - np.exp(-beat_phase * 10.0))
    bass_sig = (
        0.20 * duck * (np.sin(2.0 * np.pi * 82.41 * t) + 0.35 * np.sin(2.0 * np.pi * 164.82 * t))
    ).astype(np.float32)
    bass = np.stack([bass_sig, bass_sig], axis=1)

    # 3. Guitars: stereo detuned harmonic triad
    gtr_l = 0.12 * (
        np.sin(2.0 * np.pi * 220.0 * t)
        + 0.6 * np.sin(2.0 * np.pi * 329.63 * t + 0.2)
        + 0.4 * np.sin(2.0 * np.pi * 440.0 * t + 0.5)
    )
    gtr_r = 0.12 * (
        np.sin(2.0 * np.pi * 221.2 * t + 0.7)
        + 0.6 * np.sin(2.0 * np.pi * 330.8 * t + 1.1)
        + 0.4 * np.sin(2.0 * np.pi * 441.5 * t + 1.4)
    )
    gtr = np.stack([gtr_l, gtr_r], axis=1).astype(np.float32)

    # 4. Pad: wide slow-moving stereo shimmer
    lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.25 * t)
    pad_l = (
        0.08
        * lfo
        * (np.sin(2.0 * np.pi * 523.25 * t) + 0.5 * np.sin(2.0 * np.pi * 659.25 * t + 0.3))
    )
    pad_r = (
        0.08
        * lfo
        * (np.sin(2.0 * np.pi * 524.8 * t + 1.2) + 0.5 * np.sin(2.0 * np.pi * 660.9 * t + 1.7))
    )
    pad = np.stack([pad_l, pad_r], axis=1).astype(np.float32)

    specs = {
        "kick": kick,
        "bass": bass,
        "gtr": gtr,
        "pad": pad,
    }
    paths: dict[str, Path] = {}
    for name, arr in specs.items():
        p = stem_dir / f"stem_{name}.wav"
        sf.write(str(p), arr, sr, subtype="FLOAT")
        paths[name] = p
    return paths


__all__ = [
    "DEFAULT_SR",
    "_audio_item_lines",
    "_jsfx_lines",
    "_midi_item_lines",
    "_synthesize_stems",
    "encode_reacomp_vst_lines",
    "encode_reaeq_vst_lines",
]
