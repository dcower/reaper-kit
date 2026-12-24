"""Unit tests for stems.fingerprint, freeze_plan, freeze_blocks, and meter."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from reaper_kit.config import JsfxSearchPath, PluginRegistry
from reaper_kit.rpp.blocks import build_jsfx_block
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.patcher import RppPatcher
from reaper_kit.stems.fingerprint import (
    HygieneMismatchError,
    check_freeze_status,
    compute_stem_fingerprints,
    diff_manifest_stems,
    format_status_table,
    get_freeze_dir,
)
from reaper_kit.stems.freeze_blocks import (
    _compute_isbus_flags,
    _remap_recipe_ops,
    _rewrite_live_track,
    build_stem_track_block,
    build_tap_track_block,
    strip_fx_matching,
    strip_fx_slots_from_block,
)
from reaper_kit.stems.freeze_plan import (
    AutoDagPartitionStrategy,
    FreezePlan,
    FreezeStemTap,
    TapEdge,
    build_children_map,
    compute_min_cut_freeze_plan,
    detect_song_bounds,
    is_fx_emulatable,
    items_require_freeze,
    parse_jsfx_in_pins,
    slugify,
    subtree,
    transitive_deps,
)

from ..fixtures import build_synthetic_project


def test_freeze_models_and_partition_plan(tmp_path: Path) -> None:
    assert slugify("Lead Guitar (L)!") == "lead_guitar_l"
    assert slugify("!!!", fallback="alt") == "alt"

    tracks = [
        {"idx": 0, "parent_idx": 0},
        {"idx": 1, "parent_idx": 0},
        {"idx": 2, "parent_idx": 1},
        {"idx": 3, "parent_idx": 1},
        {"idx": 4, "parent_idx": 0},
    ]
    cmap = build_children_map(tracks)
    assert subtree(1, cmap) == [1, 2, 3]
    tmap = {t["idx"]: t for t in tracks}
    deps = transitive_deps([1], cmap, {2: [{"src_idx": 4, "muted": False}]}, tmap)
    assert deps == [1, 2, 3, 4]
    deps_stop = transitive_deps(
        [1], cmap, {2: [{"src_idx": 4, "muted": False}]}, tmap, stop_tracks={2}
    )
    assert deps_stop == [1, 2, 3]

    # JSFX in_pin parsing
    fx_dir = tmp_path / "fx"
    fx_dir.mkdir()
    gen = fx_dir / "gen.jsfx"
    gen.write_text("desc:Gen\nin_pin:none\n@sample\n", encoding="utf-8")
    stereo = fx_dir / "st.jsfx"
    stereo.write_text("desc:St\nin_pin:L\nin_pin:R\n@sample\n", encoding="utf-8")
    implicit = fx_dir / "imp.jsfx"
    implicit.write_text("desc:Imp\n@sample\n", encoding="utf-8")
    assert parse_jsfx_in_pins(gen) == 0
    assert parse_jsfx_in_pins(stereo) == 2
    assert parse_jsfx_in_pins(implicit) == 2

    reg = PluginRegistry(search_path=JsfxSearchPath([fx_dir]))
    assert is_fx_emulatable({"offline": True}) == (True, "offline")
    assert is_fx_emulatable({"is_active": False, "has_bypass_env": False}) == (True, "inactive")
    assert (
        is_fx_emulatable({"is_active": True, "plugin_type": "JS", "js_path": "utility/volume"})[0]
        is True
    )
    assert is_fx_emulatable(
        {"is_active": True, "plugin_type": "JS", "js_path": "st.jsfx"}, plugins=reg
    ) == (True, "jsfx")
    assert (
        is_fx_emulatable(
            {"is_active": True, "plugin_type": "JS", "js_path": "gen.jsfx"}, plugins=reg
        )[0]
        is False
    )
    assert (
        is_fx_emulatable(
            {"is_active": True, "plugin_type": "JS", "js_path": "missing.jsfx"}, plugins=reg
        )[0]
        is False
    )
    assert (
        is_fx_emulatable({"is_active": True, "plugin_type": "VST", "name": "VST: ReaEQ (Cockos)"})[
            0
        ]
        is True
    )
    assert (
        is_fx_emulatable(
            {"is_active": True, "plugin_type": "VST", "name": "VST: ReaComp (Cockos)"}
        )[0]
        is True
    )
    assert (
        is_fx_emulatable({"is_active": True, "plugin_type": "VST3", "name": "VST3: ThirdParty"})[0]
        is False
    )

    assert items_require_freeze([]) is None
    assert items_require_freeze([{"active_type": "WAVE"}]) is None
    assert (
        items_require_freeze([{"active_type": "WAVE"}, {"active_type": "WAVE"}]) == "multi_items:2"
    )
    assert items_require_freeze([{"active_type": "MIDI"}]) == "non_wave_item:MIDI"
    assert items_require_freeze([{"active_type": "WAVE", "sm_count": 2}]) == "stretch_markers"
    assert items_require_freeze([{"active_type": "WAVE", "playrate": 1.25}]) == "rate_or_pitch"
    assert items_require_freeze([{"active_type": "WAVE", "fadein_s": 0.05}]) == "item_fades"
    assert items_require_freeze([{"active_type": "WAVE", "vol_db": -2.0}]) == "item_gain"

    fix = build_synthetic_project(tmp_path, dur_s=4.0, include_midi=True)
    with RppIndex(fix.rpp_path, cache_dir=tmp_path / "cache") as idx:
        s0, s1 = detect_song_bounds(idx)
        assert s0 == 0.0 and s1 > 10.0

    plan1 = AutoDagPartitionStrategy().plan(
        fix.rpp_path, song_query="Song A", cache_dir=tmp_path / "cache"
    )
    plan2 = compute_min_cut_freeze_plan(
        fix.rpp_path, song_query="Song A", cache_dir=tmp_path / "cache"
    )
    assert isinstance(plan1, FreezePlan)
    assert plan1.plan_sha256 == plan2.plan_sha256
    assert plan1.unmapped_tracks == [] and plan1.double_counted_tracks == []
    d = plan1.to_dict()
    assert d["song_name"] == "Song A" and d["stem_count"] == len(plan1.stems)


def test_fingerprint_determinism_and_staleness_diff(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0, include_midi=True)
    cache = tmp_path / "cache"
    assert get_freeze_dir("Song A!", tmp_path / "freezes").name == "song_a"

    fp1 = compute_stem_fingerprints(fix.rpp_path, song_query="Song A", cache_dir=cache)
    fp2 = compute_stem_fingerprints(fix.rpp_path, song_query="Song A", cache_dir=cache)
    assert fp1["stems"] == fp2["stems"]
    assert len(fp1["stems"]) >= 1

    # Save a mock manifest + WAVs marking all active stems FRESH
    fdir = tmp_path / "freezes" / "song_a"
    stems_dir = fdir / "stems"
    stems_dir.mkdir(parents=True)
    manifest = {"stems": {}}
    for sid, info in fp1["stems"].items():
        if not info["is_active_in_song"]:
            continue
        wp = stems_dir / f"{sid}.wav"
        wp.write_bytes(b"RIFF" + b"\x00" * 64)
        manifest["stems"][sid] = {
            "stem_sha256": info["stem_sha256"],
            "components": info["components"],
            "wav_size_bytes": wp.stat().st_size,
        }
    (fdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    fresh = check_freeze_status(fix.rpp_path, freeze_dir=fdir, song_query="Song A", cache_dir=cache)
    assert fresh["all_fresh"] is True
    assert "FRESH=" in format_status_table(fresh)

    # Editing FLOATPOS (volatile UI state) does NOT change stem fingerprint
    ui_rpp = tmp_path / "ui_only.rpp"
    ui_rpp.write_text(
        fix.rpp_path.read_text(encoding="utf-8").replace(
            "FLOATPOS 0 0 0 0", "FLOATPOS 10 20 30 40"
        ),
        encoding="utf-8",
    )
    fp_ui = compute_stem_fingerprints(ui_rpp, song_query="Song A", cache_dir=cache)
    for sid in fp1["stems"]:
        assert fp_ui["stems"][sid]["stem_sha256"] == fp1["stems"][sid]["stem_sha256"]

    # Editing a track's volume invalidates its stem with reason "send_edit"
    vol_rpp = tmp_path / "vol_edit.rpp"
    with RppIndex(fix.rpp_path, cache_dir=cache) as idx:
        kick = next(t for t in idx.get_tracks() if t["name"] == "Kick")
        p = RppPatcher(fix.rpp_path)
        p.set_track_vol(kick["byte_start"], kick["byte_end"], vol_db=-3.0)
        p.save_copy(vol_rpp)
    stale = check_freeze_status(vol_rpp, freeze_dir=fdir, song_query="Song A", cache_dir=cache)
    assert stale["all_fresh"] is False and stale["counts"]["STALE"] >= 1
    assert any("send_edit" in r["reasons"] for r in stale["rows"])

    # Missing manifest marks active stems MISSING
    miss = diff_manifest_stems(fp1, None, fdir)
    assert miss["all_fresh"] is False and miss["counts"]["MISSING"] >= 1


def test_freeze_blocks_and_recipe_remapping(tmp_path: Path) -> None:
    tap = FreezeStemTap(
        stem_id="drums_cut",
        target_bus=1,
        dst_chan=0,
        taps=[TapEdge(src_track=2, mode=0, src_chan=0, vol_db=0.0)],
        direct_tracks=[2],
        dep_tracks=[2],
    )
    tb = build_tap_track_block(tap, eol="\n")
    assert b'NAME "drums_cut"' in tb and b"AUXRECV 1 0 1" in tb and b"MAINSEND 0 0" in tb

    sb = build_stem_track_block("drums_cut", "/tmp/d.wav", 0.0, 4.0, (0, 0), 1, 10)
    assert b"[FROZEN] drums_cut" in sb and b'FILE "/tmp/d.wav"' in sb

    assert _compute_isbus_flags([{"depth": 0}, {"depth": 1}, {"depth": 1}, {"depth": 0}]) == [
        (1, 1),
        (0, 0),
        (2, -1),
        (0, 0),
    ]

    raw_blk = (
        b"  <TRACK {AAA}\n"
        b'    NAME "Bus"\n'
        b"    ISBUS 0 0\n"
        b"    NCHAN 2\n"
        b"    AUXRECV 1 0 1 0 0 0 0 0 0 -1:U 0 -1 ''\n"
        + build_jsfx_block("utility/volume", [0.0], custom_name="S1", indent="      ")
        + b"    <ITEM\n      POSITION 0\n    >\n"
        b"  >\n"
    )
    # Wrap FX in FXCHAIN so strip_fx_slots_from_block targets depth 1
    fx_blk = (
        b"    <FXCHAIN\n"
        + build_jsfx_block("utility/volume", [0.0], custom_name="S1", indent="      ")
        + b"    >\n"
    )
    assert b"S1" not in strip_fx_slots_from_block(fx_blk, {0})

    rewritten = _rewrite_live_track(
        raw_blk,
        new_isbus=(1, 1),
        orig_to_new={2: 5},
        drop_fx=set(),
        extra_sc=[(6, 2)],
        strip_items=True,
    )
    assert b"ISBUS 1 1" in rewritten
    assert b"NCHAN 4" in rewritten
    assert b"AUXRECV 4 0 1" in rewritten
    assert b"<ITEM" not in rewritten

    # strip_fx_matching on a real synthetic project
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    stripped_out = tmp_path / "stripped.rpp"
    removed = strip_fx_matching(
        fix.rpp_path, stripped_out, lambda f: "saturation" in f["name"].lower()
    )
    assert len(removed) == 1 and stripped_out.is_file()

    # _remap_recipe_ops: skips baked hygiene, raises on mismatch, promotes wet_range utility/volume
    recipe = {
        "ops": [
            {"op": "set_track_vol", "track": 2, "vol_db": -2.0},
            {
                "op": "insert_jsfx",
                "track": 4,
                "js_path": "utility/volume",
                "sliders": [-1.0],
                "wet_range": [0.0, 4.0],
            },
            {"op": "set_track_vol", "track": 1, "vol_db": -1.0},
        ]
    }
    remapped, skipped, promoted = _remap_recipe_ops(
        recipe,
        orig_to_new={1: 10},
        parent_map={4: 1},
        hygiene=[{"op": "set_track_vol", "track": 2, "vol_db": -2.0}],
        post_fx_strip=set(),
    )
    assert skipped == 1 and len(promoted) == 1 and len(remapped) == 2
    assert remapped[0]["track"] == 10

    with pytest.raises(HygieneMismatchError):
        _remap_recipe_ops(
            {"ops": [{"op": "set_track_vol", "track": 2, "vol_db": -5.0}]},
            orig_to_new={},
            parent_map={},
            hygiene=[{"op": "set_track_vol", "track": 2, "vol_db": -2.0}],
            post_fx_strip=set(),
        )


def test_stem_meter_metrics_and_loader(tmp_path: Path) -> None:
    pytest.importorskip("pyloudnorm")
    from reaper_kit.stems.meter import (
        compute_kick_pump_db,
        compute_mix_metrics,
        load_section_stems,
        meter_section,
    )

    sr = 44100
    dur_s = 1.5
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = (0.25 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)

    m = compute_mix_metrics(stereo, sr=sr)
    assert math.isfinite(m["lufs"]) and m["lufs"] > -40.0
    assert math.isclose(m["tp_db"], 20.0 * math.log10(0.25), abs_tol=0.1)
    assert m["clips"] == 0 and m["corr_full"] == 1.0 and m["corr_sub_150hz"] == 1.0

    # Anti-phase stereo yields negative correlation
    anti = np.stack([tone, -tone], axis=1)
    assert compute_mix_metrics(anti, sr=sr)["corr_full"] < -0.9

    # Short buffer safely reports -70.0 LUFS
    assert compute_mix_metrics(stereo[:100], sr=sr)["lufs"] == -70.0

    # Kick pump detection on ducked vs flat target
    beat = np.mod(t, 0.35)
    kick = (0.6 * np.exp(-beat * 30.0) * np.sin(2.0 * math.pi * 60.0 * beat)).astype(np.float32)
    duck = np.where((beat > 0.01) & (beat < 0.06), 0.25, 1.0).astype(np.float32)
    pad = (0.2 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    assert compute_kick_pump_db(kick, pad * duck, sr=sr) > 3.0
    assert compute_kick_pump_db(kick, pad, sr=sr) < 1.0

    # meter_section + baseline drift + load_section_stems
    sec_dir = tmp_path / "sec"
    sec_dir.mkdir()
    sf.write(
        str(sec_dir / "kick.wav"), np.stack([kick * 0.5, kick * 0.5], axis=1), sr, subtype="FLOAT"
    )
    sf.write(str(sec_dir / "rhythm_gtr.wav"), np.stack([pad, pad], axis=1), sr, subtype="FLOAT")
    sf.write(
        str(sec_dir / "lead_solo.wav"),
        np.stack([tone * 0.8, tone * 0.8], axis=1),
        sr,
        subtype="FLOAT",
    )
    sf.write(
        str(sec_dir / "mix.wav"),
        np.stack([pad + tone * 0.5, pad + tone * 0.5], axis=1),
        sr,
        subtype="FLOAT",
    )

    stems, mix, loaded_sr = load_section_stems(sec_dir)
    assert loaded_sr == sr and set(stems) == {"kick", "rhythm_gtr", "lead_solo"}
    ms = meter_section(
        stems,
        mix,
        bus_groups={"all_gtr": ["rhythm_gtr", "lead_solo"]},
        base_stems=stems,
        base_mix=mix,
        sr=sr,
    )
    assert ms["solo_vs_rhythm_db"] is not None
    assert ms["drifts_vs_baseline"]["all_gtr"] == 0.0

    with pytest.raises(FileNotFoundError):
        load_section_stems(tmp_path / "no_such_dir")


def test_stems_imports_without_pyloudnorm() -> None:
    code = (
        "import sys\n"
        "class _BlockPyln:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] == 'pyloudnorm':\n"
        "            raise ModuleNotFoundError('Blocked pyloudnorm')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPyln())\n"
        "import reaper_kit.stems\n"
        "from reaper_kit.stems import AutoDagPartitionStrategy, check_freeze_status\n"
        "from reaper_kit.stems.fingerprint import compute_stem_fingerprints\n"
        "from reaper_kit.stems.freeze_plan import FreezePlan\n"
        "assert 'pyloudnorm' not in sys.modules\n"
        "print('NO_PYLN_OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "NO_PYLN_OK" in res.stdout
