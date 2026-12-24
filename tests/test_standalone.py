"""Standalone unit tests for reaper-kit (zero legacy dependencies, zero PyTorch)."""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from reaper_kit import ProtectionPolicy, RppIndex, apply_patch_recipe, lint_recipe
from reaper_kit.render import Graph, Renderer
from reaper_kit.rpp.bloat import analyze_bloat
from reaper_kit.rpp.decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk
from reaper_kit.rpp.splicer import AuditionRegion, SpliceSegment, build_spliced_rpp
from reaper_kit.stems.freeze_plan import AutoDagPartitionStrategy, FreezePlan

from .fixtures import build_synthetic_project, encode_reacomp_vst_lines, encode_reaeq_vst_lines


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def test_index_regions_and_tracks() -> None:
    with tempfile.TemporaryDirectory() as td:
        fix = build_synthetic_project(td, dur_s=4.0)
        with RppIndex(fix.rpp_path, cache_dir=Path(td) / "cache") as idx:
            regions = idx.get_regions(songs_only=False)
            assert len(regions) == 2
            assert regions[0]["name"] == "Song A"
            assert regions[1]["name"] == "Song B"
            names = [t["name"] for t in idx.get_tracks() if t["idx"] > 0]
            assert "Rhythm Bus" in names
            assert "Bass" in names
            assert "FX Verb" in names


def test_lint_and_patch_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        fix = build_synthetic_project(td, dur_s=4.0)
        out_rpp = Path(td) / "patched.rpp"
        recipe = {"ops": [{"op": "set_track_vol", "track": 2, "vol_db": -2.5}]}
        report = lint_recipe(
            recipe,
            src_rpp=fix.rpp_path,
            policy=ProtectionPolicy(protect_automated_fx=True),
        )
        assert report["passed"], report["errors"]
        apply_patch_recipe(fix.rpp_path, out_rpp, recipe)
        assert out_rpp.is_file()
        assert _sha256(out_rpp) != _sha256(fix.rpp_path)


def test_cockos_decoders_and_bloat() -> None:
    with tempfile.TemporaryDirectory() as td:
        fix = build_synthetic_project(td, dur_s=4.0)
        with RppIndex(fix.rpp_path, cache_dir=Path(td) / "cache") as idx:
            fx_list = idx.get_fx()
            reaeq = next(f for f in fx_list if "reaeq" in f["name"].lower())
            reacomp = next(f for f in fx_list if "reacomp" in f["name"].lower())
            bands = decode_reaeq_chunk(fix.rpp_path, reaeq["byte_start"], reaeq["byte_end"])
            comp = decode_reacomp_chunk(fix.rpp_path, reacomp["byte_start"], reacomp["byte_end"])
            assert len(bands) >= 2
            assert isinstance(comp, dict) and "thresh_db" in comp
            bloat = analyze_bloat(idx)
        assert isinstance(bloat, dict)


def test_splicer_and_freeze_plan() -> None:
    with tempfile.TemporaryDirectory() as td:
        fix = build_synthetic_project(td, dur_s=4.0)
        out_rpp = Path(td) / "spliced.rpp"
        segs = [
            SpliceSegment(src_start=0.0, src_end=2.0, dst_start=0.0, label="a"),
            SpliceSegment(src_start=2.0, src_end=4.0, dst_start=2.0, label="b"),
        ]
        regions = [
            AuditionRegion(
                region_id="r1",
                region_name="Song A Cut",
                region_num=1,
                dst_start=0.0,
                dst_end=4.0,
                segments=segs,
            )
        ]
        summary = build_spliced_rpp(fix.rpp_path, out_rpp, regions)
        assert out_rpp.is_file()
        assert isinstance(summary, dict)
        with RppIndex(out_rpp, cache_dir=Path(td) / "cache") as idx:
            assert len(idx.get_regions()) >= 1
        plan = AutoDagPartitionStrategy().plan(
            fix.rpp_path,
            start_s=fix.song_a_range[0],
            end_s=fix.song_a_range[1],
            cache_dir=Path(td) / "cache",
        )
        assert isinstance(plan, FreezePlan)


def test_headless_render_nonzero_finite() -> None:
    sr = 44100
    dur_s = 2.0
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
        sig = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        wav = work / "tone.wav"
        sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")
        eq_lines = "\n".join(
            encode_reaeq_vst_lines(
                [
                    {
                        "type": "band",
                        "freq_hz": 220.0,
                        "gain_db": 2.0,
                        "bw_oct": 1.0,
                        "enabled": True,
                    }
                ],
                custom_name="Tone EQ",
                indent="      ",
            )
        )
        comp_lines = "\n".join(
            encode_reacomp_vst_lines(
                thresh_db=-18.0, ratio=2.5, custom_name="Tone Comp", indent="      "
            )
        )
        tg, ig, kg = _guid(), _guid(), _guid()
        rpp = work / "cockos_only.rpp"
        rpp.write_text(
            f'<REAPER_PROJECT 0.1 "7.0" 1700000000\n  SAMPLERATE {sr} 1 0\n'
            f"  RENDER_RANGE 0 0.0 {dur_s:.3f} 0 0\n"
            f'  MARKER 1 0.0 "Demo" 1 0 1 R {_guid()}\n  MARKER 1 {dur_s:.3f} "" 1\n'
            f'  <TRACK {tg}\n    NAME "tone"\n    VOLPAN 1 0 -1 -1 1\n    MUTESOLO 0 0 0\n'
            f"    IPHASE 0\n    ISBUS 0 0\n    SEL 0\n    NCHAN 2\n    FX 1\n    TRACKID {tg}\n"
            f"    MAINSEND 1 0\n    <FXCHAIN\n      BYPASS 0 0 0\n{eq_lines}\n"
            f"      FLOATPOS 0 0 0 0\n      FXID {_guid()}\n"
            f"      BYPASS 0 0 0\n{comp_lines}\n"
            f"      FLOATPOS 0 0 0 0\n      FXID {_guid()}\n    >\n"
            f"    <ITEM\n      POSITION 0.0\n      LENGTH {dur_s:.3f}\n      LOOP 0\n"
            f'      MUTE 0 0\n      IGUID {ig}\n      IID 1\n      NAME "tone.wav"\n'
            f'      VOLPAN 1 0 1 -1\n      GUID {kg}\n      <SOURCE WAVE\n        FILE "{wav}"\n'
            f"      >\n    >\n  >\n>\n",
            encoding="utf-8",
        )
        g = Graph.from_rpp(rpp)
        ren = Renderer(cache_mb=32.0, disk_cache_dir=None)
        try:
            out = ren.render(g, t0_s=0.0, dur_s=1.0)
        finally:
            ren.close()
        mix = out["mix"]
        assert mix.ndim == 2 and mix.shape[1] == 2
        assert np.all(np.isfinite(mix))
        assert float(np.max(np.abs(mix))) > 1e-4


def test_cli_help() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "reaper_kit.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "reaper-kit" in res.stdout
