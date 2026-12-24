"""Deterministic synthetic multi-region, multi-track .rpp + 4-stem WAV fixture builder.

Generates all audio stems and REAPER project files dynamically inside caller-supplied temp
directories (zero checked-in binary fixtures). Covers folders, sends, sidechains, Cockos
ReaEQ/ReaComp chunks, stock JSFX, VOLENV2, MASTERVOLENV2, PARMENV, audio items, and MIDI items.
"""

from __future__ import annotations

import base64
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

DEFAULT_SR = 44100


@dataclass(frozen=True)
class SyntheticFixture:
    """Paths and metadata for a generated synthetic REAPER project fixture."""

    root_dir: Path
    rpp_path: Path
    stem_paths: dict[str, Path]
    sr: int
    song_a_range: tuple[float, float]
    song_b_range: tuple[float, float]
    has_midi: bool


def _det_guid(counter: list[int]) -> str:
    counter[0] += 1
    u = uuid.UUID(int=0x10000000000040008000000000000000 + counter[0])
    return "{" + str(u).upper() + "}"


def encode_reaeq_vst_lines(
    bands: list[dict[str, Any]],
    *,
    custom_name: str = "",
    global_gain_db: float = 0.0,
    indent: str = "      ",
) -> list[str]:
    """Encode a valid Cockos ReaEQ VST2 block with accurate state-size header."""
    type_map = {
        "ls": 0, "lowshelf": 0,
        "hs": 1, "highshelf": 1,
        "lpf": 3, "lowpass": 3,
        "hpf": 4, "highpass": 4,
        "notch": 6, "bandpass": 7,
        "band": 8, "bell": 8,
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
    state += struct.pack("<2i", 1, 1) + struct.pack("<d", gg_lin) + struct.pack("<4i", 0, 596, 368, 2)

    header = struct.pack(
        "<15i",
        1919247729, -17998098, 2, 1, 0, 2, 0, 2, 1, 0, 2, 0,
        len(state), 1, 1048576,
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
        1919247213, -17998098, 4, 1, 0, 2, 0, 2, 1, 0, 2, 0,
        len(state), 1, 1048576,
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
        "    <ITEM", f"      POSITION {pos_s:.6f}", "      SNAPOFFS 0",
        f"      LENGTH {len_s:.6f}", "      LOOP 0", "      ALLTAKES 0",
        f"      FADEIN 1 {fadein_s:.6f} 0 1 0 0 0",
        f"      FADEOUT 1 {fadeout_s:.6f} 0 1 0 0 0",
        f"      MUTE {mute} 0", "      SEL 0", f"      IGUID {iguid}",
        f"      IID {iid}", f'      NAME "{name}"', "      VOLPAN 1 0 1 -1",
        "      SOFFS 0", "      PLAYRATE 1 1 0 -1 0 0.0025", "      CHANMODE 0",
        f"      GUID {guid}", "      <SOURCE WAVE", f'        FILE "{wav_path}"',
        "      >", "    >",
    ]


def _midi_item_lines(pos_s: float, len_s: float, name: str, iid: int, guid: str, iguid: str, sguid: str) -> list[str]:
    return [
        "    <ITEM", f"      POSITION {pos_s:.6f}", "      SNAPOFFS 0",
        f"      LENGTH {len_s:.6f}", "      LOOP 0", "      ALLTAKES 0",
        "      FADEIN 1 0 0 1 0 0 0", "      FADEOUT 1 0 0 1 0 0 0",
        "      MUTE 0 0", "      SEL 0", f"      IGUID {iguid}",
        f"      IID {iid}", f'      NAME "{name}"', "      VOLPAN 1 0 1 -1",
        "      SOFFS 0", "      PLAYRATE 1 1 0 -1 0 0.0025", "      CHANMODE 0",
        f"      GUID {guid}", "      <SOURCE MIDI", "        HASDATA 1 960 QN",
        "        E 0 90 3c 64", "        E 960 80 3c 00",
        "        E 960 90 40 5e", "        E 960 80 40 00",
        "        E 960 90 43 60", "        E 960 80 43 00",
        "        E 960 b0 7b 00", f"        GUID {sguid}", "      >", "    >",
    ]


def _synthesize_stems(stem_dir: Path, dur_s: float, sr: int) -> dict[str, Path]:
    """Generate 4 deterministic stereo float32 WAV stems."""
    stem_dir.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 1. Kick: damped pitch-envelope sine pulse every 0.5s
    beat_phase = np.mod(t, 0.5)
    kick_env = np.exp(-beat_phase * 14.0) * (1.0 - np.exp(-beat_phase * 400.0))
    kick_freq = 55.0 + 90.0 * np.exp(-beat_phase * 35.0)
    kick_sig = (0.42 * kick_env * np.sin(2.0 * np.pi * kick_freq * beat_phase)).astype(np.float32)
    kick = np.stack([kick_sig, kick_sig], axis=1)

    # 2. Bass: harmonic groove with mild ducking envelope around kick hits
    duck = 0.65 + 0.35 * (1.0 - np.exp(-beat_phase * 10.0))
    bass_sig = (0.20 * duck * (np.sin(2.0 * np.pi * 82.41 * t) + 0.35 * np.sin(2.0 * np.pi * 164.82 * t))).astype(np.float32)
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
    pad_l = 0.08 * lfo * (np.sin(2.0 * np.pi * 523.25 * t) + 0.5 * np.sin(2.0 * np.pi * 659.25 * t + 0.3))
    pad_r = 0.08 * lfo * (np.sin(2.0 * np.pi * 524.8 * t + 1.2) + 0.5 * np.sin(2.0 * np.pi * 660.9 * t + 1.7))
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


def _track_header(
    name: str,
    guid: str,
    *,
    vol_lin: float = 1.0,
    pan: float = 0.0,
    nchan: int = 2,
    isbus: tuple[int, int] = (0, 0),
    mute: int = 0,
) -> list[str]:
    return [
        f"  <TRACK {guid}", f'    NAME "{name}"', "    PEAKCOL 16576",
        "    BEAT -1", "    AUTOMODE 0",
        f"    VOLPAN {vol_lin:.12f} {pan:.6f} -1 -1 1",
        f"    MUTESOLO {mute} 0 0", "    IPHASE 0", "    PLAYOFFS 0 1",
        f"    ISBUS {isbus[0]} {isbus[1]}", "    BUSCOMP 0 0 0 0 0",
        "    SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0", "    SEL 0",
        "    REC 0 0 1 0 0 0 0 0", "    TRACKHEIGHT 0 0 0 0 0 0",
        "    INQ 0 0 0 0.5 100 0 0 100", f"    NCHAN {nchan}",
        "    FX 1", f"    TRACKID {guid}", "    PERF 0",
        "    MIDIOUT -1", "    MAINSEND 1 0",
    ]


def build_synthetic_project(
    root_dir: str | Path,
    *,
    sr: int = DEFAULT_SR,
    dur_s: float = 12.0,
    include_midi: bool = True,
    rpp_name: str = "synthetic_session.rpp",
) -> SyntheticFixture:
    """Build a deterministic multi-region, multi-track synthetic .rpp and 4 stereo WAV stems."""
    root = Path(root_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem_paths = _synthesize_stems(root / "stems", dur_s=dur_s, sr=sr)
    counter = [0]

    song_a = (0.0, dur_s)
    song_b = (dur_s + 4.0, 2.0 * dur_s + 4.0)

    lines: list[str] = [
        '<REAPER_PROJECT 0.1 "7.30/macOS-arm64" 1700000000',
        "  RIPPLE 0",
        "  GROUPOVERRIDE 0 0 0",
        f"  SAMPLERATE {sr} 0 0",
        f"  RENDER_RANGE 1 {song_a[0]:.6f} {song_a[1]:.6f} 18 1000",
        "  RENDER_STEMS 0",
        "  RENDER_CFG ZXZhdxgAAA==",
        "  MASTER_NCH 2 2",
        "  MASTER_VOLUME 1 0 -1 -1 1",
        "  TEMPO 120 4 4",
        f'  MARKER 1 {song_a[0]:.6f} "Song A" 1 0 1 R {_det_guid(counter)}',
        f'  MARKER 1 {song_a[1]:.6f} "" 1',
        f'  MARKER 2 {song_b[0]:.6f} "Song B" 1 0 1 R {_det_guid(counter)}',
        f'  MARKER 2 {song_b[1]:.6f} "" 1',
        "  <MASTERVOLENV2",
        f"    EGUID {_det_guid(counter)}",
        "    ACT 1 -1",
        "    VIS 1 1 1",
        "    LANEHEIGHT 0 0",
        "    ARM 0",
        "    DEFSHAPE 0 -1 -1",
        "    VOLTYPE 1",
        "    PT 0.000000 1.00000000 0",
        f"    PT {song_a[1]:.6f} 1.00000000 0",
        "  >",
        "  <MASTERFXLIST",
        "    SHOW 0",
        "    LASTSEL 0",
        "    DOCKED 0",
        "    BYPASS 0 0 0",
    ]
    lines.extend(
        encode_reaeq_vst_lines(
            [
                {"type": "hpf", "freq_hz": 28.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
                {"type": "hs", "freq_hz": 8000.0, "gain_db": 0.8, "bw_oct": 1.2, "enabled": True},
            ],
            custom_name="Master Tilt EQ",
            indent="    ",
        )
    )
    lines.extend(["    FLOATPOS 0 0 0 0", f"    FXID {_det_guid(counter)}"])
    lines.extend(
        _jsfx_lines(
            "utility/volume",
            [-0.5],
            custom_name="Master Trim",
            guid=_det_guid(counter),
            indent="    ",
        )
    )
    lines.append("  >")

    # Track 1: Rhythm Bus (folder parent, 4 channels for sidechain, ReaComp + VOLENV2)
    lines.extend(_track_header("Rhythm Bus", _det_guid(counter), vol_lin=1.0, nchan=4, isbus=(1, 1)))
    lines.append("    AUXRECV 3 0 0.501187233627 0 0 0 0 0 0 -1:U 0 -1 ''")
    lines.append("    <FXCHAIN")
    lines.append("      BYPASS 0 0 0")
    lines.extend(
        encode_reacomp_vst_lines(
            thresh_db=-14.0,
            ratio=2.5,
            attack_ms=15.0,
            release_ms=140.0,
            hpf_hz=90.0,
            detector_id=0,
            custom_name="Rhythm Glue",
            indent="      ",
        )
    )
    lines.extend(["      FLOATPOS 0 0 0 0", f"      FXID {_det_guid(counter)}", "    >"])
    lines.extend(
        [
            "    <VOLENV2",
            f"      EGUID {_det_guid(counter)}",
            "      ACT 1 -1",
            "      DEFSHAPE 0 -1 -1",
            "      VOLTYPE 1",
            "      PT 0.000000 0.95000000 0",
            f"      PT {dur_s * 0.5:.6f} 1.00000000 0",
            f"      PT {dur_s:.6f} 0.95000000 0",
            "    >",
            "  >",
        ]
    )

    # Track 2: Kick (child of Rhythm Bus)
    lines.extend(_track_header("Kick", _det_guid(counter), vol_lin=1.0, isbus=(0, 0)))
    lines.append("    <FXCHAIN")
    lines.extend(
        _jsfx_lines(
            "utility/volume",
            [0.0],
            custom_name="Kick Trim",
            guid=_det_guid(counter),
            indent="      ",
        )
    )
    lines.append("    >")
    lines.extend(_audio_item_lines(stem_paths["kick"], song_a[0], dur_s, "kick_a", 1, _det_guid(counter), _det_guid(counter)))
    lines.extend(_audio_item_lines(stem_paths["kick"], song_b[0], dur_s, "kick_b", 2, _det_guid(counter), _det_guid(counter)))
    lines.append("  >")

    # Track 3: Bass (folder closer under Rhythm Bus, ReaEQ + automated utility/volume PARMENV)
    lines.extend(_track_header("Bass", _det_guid(counter), vol_lin=0.944060876286, isbus=(2, -1)))
    lines.append("    <FXCHAIN")
    lines.append("      BYPASS 0 0 0")
    lines.extend(
        encode_reaeq_vst_lines(
            [
                {"type": "hpf", "freq_hz": 38.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
                {"type": "band", "freq_hz": 220.0, "gain_db": -1.5, "bw_oct": 1.0, "enabled": True},
            ],
            custom_name="Bass Shape",
            indent="      ",
        )
    )
    lines.extend(["      FLOATPOS 0 0 0 0", f"      FXID {_det_guid(counter)}"])
    bass_parmenv = [
        '      <PARMENV 0:volume -150 150 0 "Adjustment (dB) / Bass Auto"',
        f"        EGUID {_det_guid(counter)}",
        "        ACT 1 -1",
        "        DEFSHAPE 0 -1 -1",
        "        PT 0.000000 0.00000000 0",
        f"        PT {dur_s * 0.5:.6f} -1.20000000 0",
        f"        PT {dur_s:.6f} 0.00000000 0",
        "      >",
    ]
    lines.extend(
        _jsfx_lines(
            "utility/volume",
            [0.0],
            custom_name="Bass Auto",
            guid=_det_guid(counter),
            indent="      ",
            parmenv=bass_parmenv,
        )
    )
    lines.append("    >")
    lines.extend(_audio_item_lines(stem_paths["bass"], song_a[0], dur_s, "bass_a", 3, _det_guid(counter), _det_guid(counter)))
    lines.extend(_audio_item_lines(stem_paths["bass"], song_b[0], dur_s, "bass_b", 4, _det_guid(counter), _det_guid(counter)))
    lines.append("  >")

    # Track 4: Guitars (audio + ReaEQ + loser/Saturation + send to FX Verb)
    lines.extend(_track_header("Guitars", _det_guid(counter), vol_lin=0.891250938134, isbus=(0, 0)))
    lines.append("    <FXCHAIN")
    lines.append("      BYPASS 0 0 0")
    lines.extend(
        encode_reaeq_vst_lines(
            [
                {"type": "hpf", "freq_hz": 110.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
                {"type": "lpf", "freq_hz": 9000.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
            ],
            custom_name="Guitar HPF/LPF",
            indent="      ",
        )
    )
    lines.extend(["      FLOATPOS 0 0 0 0", f"      FXID {_det_guid(counter)}"])
    lines.extend(
        _jsfx_lines(
            "loser/Saturation",
            [5.0],
            custom_name="Guitar Sat",
            guid=_det_guid(counter),
            indent="      ",
        )
    )
    lines.append("    >")
    lines.extend(_audio_item_lines(stem_paths["gtr"], song_a[0], dur_s, "gtr_a", 5, _det_guid(counter), _det_guid(counter)))
    lines.extend(_audio_item_lines(stem_paths["gtr"], song_b[0], dur_s, "gtr_b", 6, _det_guid(counter), _det_guid(counter)))
    lines.append("  >")

    # Track 5: Pad Synth (audio + optional MIDI item for splicer tests)
    lines.extend(_track_header("Pad Synth", _det_guid(counter), vol_lin=0.794328234724, isbus=(0, 0)))
    lines.extend(_audio_item_lines(stem_paths["pad"], song_a[0], dur_s, "pad_a", 7, _det_guid(counter), _det_guid(counter)))
    if include_midi:
        lines.extend(_midi_item_lines(song_a[0] + 1.0, 4.0, "pad_midi_a", 8, _det_guid(counter), _det_guid(counter), _det_guid(counter)))
    lines.extend(_audio_item_lines(stem_paths["pad"], song_b[0], dur_s, "pad_b", 9, _det_guid(counter), _det_guid(counter)))
    lines.append("  >")

    # Track 6: FX Verb (send return bus receiving from Track 4 Guitars)
    lines.extend(_track_header("FX Verb", _det_guid(counter), vol_lin=1.0, isbus=(0, 0)))
    lines.append("    AUXRECV 3 0 0.251188643151 0 0 0 0 0 0 -1:U 0 -1 ''")
    lines.append("    <FXCHAIN")
    lines.extend(
        _jsfx_lines(
            "utility/volume",
            [-6.0],
            custom_name="Verb Return Trim",
            guid=_det_guid(counter),
            indent="      ",
        )
    )
    lines.append("      BYPASS 0 0 0")
    lines.extend(
        encode_reaeq_vst_lines(
            [
                {"type": "hpf", "freq_hz": 250.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
                {"type": "lpf", "freq_hz": 6500.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
            ],
            custom_name="Verb Filter",
            indent="      ",
        )
    )
    lines.extend(["      FLOATPOS 0 0 0 0", f"      FXID {_det_guid(counter)}", "    >"])
    lines.append("  >")
    lines.append(">")

    rpp_path = root / rpp_name
    rpp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return SyntheticFixture(
        root_dir=root,
        rpp_path=rpp_path,
        stem_paths=stem_paths,
        sr=sr,
        song_a_range=song_a,
        song_b_range=song_b,
        has_midi=include_midi,
    )
