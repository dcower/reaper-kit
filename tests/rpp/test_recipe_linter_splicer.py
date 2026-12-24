"""Unit tests for recipe, recipe_schema, linter, splicer, and audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from reaper_kit.config import PluginMeta, PluginRegistry, ProtectionPolicy
from reaper_kit.rpp.audit import audit_song, generate_stem_plan
from reaper_kit.rpp.blocks import build_jsfx_block
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.linter import lint_recipe, lint_recipe_file
from reaper_kit.rpp.patcher import BlastRadiusError, RppPatcher
from reaper_kit.rpp.recipe import apply_patch_recipe
from reaper_kit.rpp.recipe_schema import (
    InsertJsfxOp,
    InsertReaEqOp,
    SetJsfxSlidersOp,
    build_reaper_cli_hint,
    expand_recipe_ops,
    validate_recipe,
)
from reaper_kit.rpp.splicer import AuditionRegion, SpliceSegment, build_spliced_rpp

from ..fixtures import build_synthetic_project


def test_recipe_schema_validation_and_expansion(tmp_path: Path) -> None:
    recipe = {
        "song": "Song A",
        "ops": [
            {
                "op": "insert_jsfx",
                "track": 2,
                "js_path": "utility/volume",
                "sliders": [-1.0],
                "wet_range": [0.0, 4.0],
            },
            {
                "op": "insert_reaeq",
                "track": 0,
                "bands": [{"type": "bell", "freq_hz": 1000, "gain_db": 1.0}],
            },
            {
                "op": "set_jsfx_sliders",
                "track": 2,
                "fx": "volume",
                "sliders": {"3": 0.5, "1": -2.0},
                "nth": 1,
            },
            {"op": "set_track_vol", "track": 2, "vol_db": -1.5, "pan": 0.2},
            {"op": "edit_send", "track": 6, "src_track": 4, "vol_db": -8.0},
            {"op": "edit_envelope_region", "track": 3, "mode": "scale_db", "value": -1.0},
        ],
    }
    parsed = validate_recipe(recipe)
    assert isinstance(parsed.ops[0], InsertJsfxOp)
    assert isinstance(parsed.ops[1], InsertReaEqOp)
    assert isinstance(parsed.ops[2], SetJsfxSlidersOp)
    assert parsed.ops[2].sliders == {1: -2.0, 3: 0.5}

    expanded = expand_recipe_ops(recipe["ops"])
    sl_ops = [o for o in expanded if o["op"] == "set_jsfx_slider"]
    assert [o["slider"] for o in sl_ops] == [1, 3]
    assert sl_ops[0]["nth"] == 1
    assert "REAPER" in build_reaper_cli_hint(tmp_path / "out.rpp")

    for bad in (
        {"ops": "not-a-list"},
        {"ops": [{"op": "bogus_op"}]},
        {"ops": [{"op": "insert_jsfx", "track": 0}]},
        {"ops": [{"op": "insert_reaeq", "track": 0, "bands": []}]},
        {"ops": [{"op": "set_jsfx_sliders", "track": 0, "fx": "x", "sliders": {"99": 1}}]},
        {"ops": [{"op": "edit_send", "track": 1}]},
        {"ops": [{"op": "insert_jsfx", "js_path": "u/v", "wet_range": [1.0]}]},
    ):
        with pytest.raises(ValueError):
            validate_recipe(bad)


def test_apply_patch_recipe_blast_radius_and_scoping(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    out = tmp_path / "recipe_out.rpp"

    # Master track without allow_shared or wet_range is blocked by BlastRadiusError
    with pytest.raises(BlastRadiusError):
        apply_patch_recipe(
            fix.rpp_path,
            out,
            {
                "song": "Song A",
                "ops": [
                    {
                        "op": "insert_jsfx",
                        "track": 0,
                        "js_path": "utility/volume",
                        "sliders": [-1.0],
                    }
                ],
            },
            allow_shared=False,
        )

    # Scoped wet_range op on Master passes blast-radius check
    scoped = {
        "song": "Song A",
        "ops": [
            {
                "op": "insert_jsfx",
                "track": 0,
                "js_path": "utility/volume",
                "sliders": [-0.5],
                "custom_name": "Scoped Trim",
                "wet_range": [0.0, 4.0],
                "num_sliders": 2,
            }
        ],
    }
    res = apply_patch_recipe(fix.rpp_path, out, scoped, allow_shared=False)
    assert out.is_file()
    assert res["blast_checks"][0]["guard_status"] == "SCOPED-SAFE"

    # allow_shared=True overrides blast-radius guard and dry_run skips disk write
    dry_out = tmp_path / "dry.rpp"
    dry = apply_patch_recipe(
        fix.rpp_path,
        dry_out,
        {"ops": [{"op": "set_track_vol", "track": 0, "vol_db": -1.0}]},
        allow_shared=True,
        dry_run=True,
        quiet=True,
    )
    assert dry["dry_run"] is True and not dry_out.exists()

    with pytest.raises(ValueError, match="overwrite"):
        apply_patch_recipe(fix.rpp_path, fix.rpp_path, {"ops": []})


def test_linter_clean_and_violation_codes(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)

    # Clean recipe passes
    clean = {
        "song": "Song A",
        "ops": [
            {
                "op": "insert_jsfx",
                "track": 2,
                "js_path": "utility/volume",
                "sliders": [-0.5],
                "wet_range": [0.0, 4.0],
            }
        ],
    }
    ok = lint_recipe(clean, src_rpp=fix.rpp_path)
    assert ok["passed"] is True, ok["errors"]

    # Touching automated Bass Auto PARMENV triggers ARTIST_CREATIVE_FX_TOUCH
    touch_auto = {
        "ops": [
            {"op": "set_jsfx_slider", "track": 3, "fx": "Bass Auto", "slider": 1, "value": -3.0}
        ]
    }
    rep_auto = lint_recipe(
        touch_auto,
        src_rpp=fix.rpp_path,
        policy=ProtectionPolicy(protect_automated_fx=True),
    )
    assert rep_auto["passed"] is False
    assert "ARTIST_CREATIVE_FX_TOUCH" in rep_auto["errors_by_code"]

    # Static DSP violations
    bad = {
        "ops": [
            {
                "op": "insert_reaeq",
                "track": 2,
                "bands": [{"type": "bell", "freq_hz": 500, "gain_db": 2}],
                "wet_range": [1.0, 3.0],
            },
            {"op": "insert_jsfx", "track": 2, "js_path": "loser/Saturation", "sliders": [20.0]},
            {
                "op": "insert_jsfx",
                "track": 2,
                "js_path": "schwa/soft_clipper",
                "sliders": [3.0, -2.0],
            },
            {
                "op": "insert_jsfx",
                "track": 4,
                "js_path": "utility/volume",
                "sliders": [2.5],
                "wet_range": [5.0, 10.0],
                "wet_ramp_s": 0.1,
            },
        ]
    }
    rep_bad = lint_recipe(bad, musical_boundaries_rpp_s=[])
    assert rep_bad["passed"] is False
    codes = rep_bad["errors_by_code"]
    assert "WET_RANGE_ON_PHASE_OR_IIR_FX" in codes
    assert "STACKED_NONLINEAR_ON_BUS" in codes
    assert "LOW_CEILING_WITH_POSITIVE_BOOST" in codes
    assert "RAPID_WET_VOLUME_RAMP" in codes

    # Stacked nonlinear on master (limit 2 -> 3 errors)
    master_nl = {
        "ops": [
            {"op": "insert_jsfx", "track": 0, "js_path": "loser/Saturation", "sliders": [10.0]},
            {
                "op": "insert_jsfx",
                "track": 0,
                "js_path": "loser/masterLimiter",
                "sliders": [-1.0, 0.0, 0.0, -0.5],
            },
            {
                "op": "insert_jsfx",
                "track": 0,
                "js_path": "schwa/soft_clipper",
                "sliders": [1.0, -0.2],
            },
        ]
    }
    rep_m = lint_recipe(master_nl, max_master_fx=2, strict_budget=True)
    assert "STACKED_NONLINEAR_ON_MASTER" in rep_m["errors_by_code"]
    assert "MASTER_FX_BUDGET_EXCEEDED" in rep_m["errors_by_code"]

    # Custom phase guard plugin
    reg = PluginRegistry.default()
    reg.register(
        PluginMeta(js_path="custom/pguard", phase_guard_slider_idx=0, phase_guard_max_corr=0.05)
    )
    pg_recipe = {
        "ops": [
            {"op": "insert_jsfx", "track": 2, "js_path": "custom/pguard", "sliders": [0.2]},
            {"op": "insert_jsfx", "track": 2, "js_path": "custom/pguard", "sliders": [0.02]},
        ]
    }
    rep_pg = lint_recipe(pg_recipe, plugins=reg)
    assert "EXCESSIVE_PHASE_GUARD_CORR" in rep_pg["errors_by_code"]
    assert "STACKED_PHASE_GUARD" in rep_pg["errors_by_code"]

    # lint_recipe_file round-trip
    rf = tmp_path / "recipe.json"
    rf.write_text(json.dumps(clean), encoding="utf-8")
    frep = lint_recipe_file(rf, src_rpp=fix.rpp_path)
    assert frep["passed"] is True and frep["recipe_path"] == str(rf.resolve())


def test_splicer_audio_midi_and_gain(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0, include_midi=True)
    out = tmp_path / "spliced.rpp"

    with pytest.raises(ValueError, match="at least one"):
        build_spliced_rpp(fix.rpp_path, out, [])
    with pytest.raises(ValueError, match="overwrite"):
        build_spliced_rpp(fix.rpp_path, fix.rpp_path, [])

    regions = [
        AuditionRegion(
            region_id="r101",
            region_name="Cut One",
            region_num=101,
            dst_start=18000.0,
            dst_end=18004.0,
            segments=[
                SpliceSegment(
                    src_start=0.0,
                    src_end=2.0,
                    dst_start=18000.0,
                    midi_transpose_st=2,
                    gain_db=3.0,
                    label="first",
                ),
                SpliceSegment(
                    src_start=2.0,
                    src_end=4.0,
                    dst_start=18002.0,
                    gain_db=-2.0,
                    gain_target_tracks=[0],
                    label="second",
                ),
            ],
        )
    ]
    summary = build_spliced_rpp(fix.rpp_path, out, regions)
    assert out.is_file()
    assert summary["regions_built"] == 1
    assert summary["total_items_cloned"] >= 4
    assert summary["midi_transposed_items"] == 1
    assert summary["new_volenvs_created"] >= 1
    assert summary["master_envs_patched"] >= 1

    with RppIndex(out, cache_dir=tmp_path / "cache") as idx:
        reg_names = [r["name"] for r in idx.get_regions()]
        assert "Cut One" in reg_names
        cloned = idx.get_items_in_range(18000.0, 18004.0)
        assert len(cloned) >= 4
        assert math.isclose(cloned[0]["pos_s"], 18000.0, abs_tol=0.01)


def test_audit_song_and_stem_plan(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    # Inject a phase hazard JSFX and a hard-clipper utility/volume on Guitars to exercise audit rules
    dirty = tmp_path / "audit_dirty.rpp"
    with RppIndex(fix.rpp_path, cache_dir=tmp_path / "cache") as idx:
        gtr = next(t for t in idx.get_tracks() if t["name"] == "Guitars")
        p = RppPatcher(fix.rpp_path)
        p.insert_fx_on_track(
            idx,
            gtr["idx"],
            build_jsfx_block("utility/CenterCanceler", [0.0], custom_name="Danger"),
        )
        p.set_track_vol(gtr["byte_start"], gtr["byte_end"], vol_db=8.0)
        p.save_copy(dirty)

    with RppIndex(dirty, cache_dir=tmp_path / "cache") as idx:
        rep = audit_song(idx, song_query="Song A")
        assert rep["active_tracks_audited"] == 6
        f = rep["findings"]
        assert len(f["phase_hazards"]) >= 1
        assert len(f["gain_staging"]) >= 1
        assert f["zero_fade_summary"]["audio_items_total"] >= 4

        plan = generate_stem_plan(idx, song_query="Song A")
        assert plan["song"] == "Song A"
        assert len(plan["pre_export_checklist"]) >= 2
