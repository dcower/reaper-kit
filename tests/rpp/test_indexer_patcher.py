"""Unit tests for indexer, patcher, diff, slim, and bloat on synthetic .rpp projects."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pytest

from reaper_kit.config import ChunkCodecRegistry, ProtectionPolicy
from reaper_kit.rpp.bloat import analyze_bloat, generate_sync_manifest
from reaper_kit.rpp.blocks import build_jsfx_block, build_volenv_block
from reaper_kit.rpp.decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk
from reaper_kit.rpp.diff import diff_projects
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.patcher import RppPatcher
from reaper_kit.rpp.slim import (
    build_slim_clone,
    prepare_render_clone,
    strip_fx_slots,
    strip_noop_fx_rpp,
)

from ..fixtures import build_synthetic_project


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class _FakeNoopCodec:
    name = "fake_noop"

    def matches(self, fx_row: dict[str, Any]) -> bool:
        return "kick trim" in str(fx_row.get("custom_name", "")).lower()

    def decode(self, rpp_path: Path, byte_start: int, byte_end: int) -> dict[str, Any]:
        return {"decoder": self.name, "mode": "meter"}

    def is_noop(self, rpp_path: Path, fx_row: dict[str, Any]) -> bool:
        return True


def test_indexer_full_schema_and_cache(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0, include_midi=True)
    cache = tmp_path / "cache"

    with RppIndex(fix.rpp_path, cache_dir=cache) as idx:
        assert idx.cache_hit is False
        meta = idx.get_meta()
        assert int(meta["samplerate"].split()[0]) == fix.sr

        regions = idx.get_regions(songs_only=False)
        assert [r["name"] for r in regions] == ["Song A", "Song B"]
        assert idx.find_song("song a")["name"] == "Song A"
        assert idx.find_song("R2")["name"] == "Song B"
        with pytest.raises(KeyError):
            idx.find_song("nonexistent_song")

        tmap = idx.get_track_map()
        by_name = {t["name"]: t for t in tmap.values()}
        assert by_name["Kick"]["parent_idx"] == by_name["Rhythm Bus"]["idx"]
        assert by_name["Bass"]["parent_idx"] == by_name["Rhythm Bus"]["idx"]
        assert by_name["Rhythm Bus"]["nchan"] == 4

        sends = idx.get_sends()
        assert len(sends) == 2
        assert any(s["dst_idx"] == by_name["FX Verb"]["idx"] for s in sends)

        fx_bass = idx.get_fx(track_idx=by_name["Bass"]["idx"], active_only=True)
        assert len(fx_bass) == 2
        envs = idx.get_all_envelopes(active_only=True)
        assert any(e["env_type"] == "MASTERVOLENV2" for e in envs)
        assert any(e["env_type"] == "VOLENV2" for e in envs)
        assert any(e["env_type"] == "PARMENV" for e in envs)

        items_a = idx.get_items_in_range(0.0, 4.0)
        assert len(items_a) >= 4
        assert any(it["active_type"] == "MIDI" for it in items_a)
        assert meta["tempo"] == "120 4 4"
        assert isinstance(idx.get_tempo_points(), list)
        assert isinstance(idx.get_markers_in_range(0.0, 20.0), list)
        assert idx.get_envelopes_for_tracks([]) == []
        assert idx.get_param_mods([]) == []

    with RppIndex(fix.rpp_path, cache_dir=cache) as idx2:
        assert idx2.cache_hit is True
    with RppIndex(fix.rpp_path, cache_dir=cache, rebuild=True) as idx3:
        assert idx3.cache_hit is False
    with pytest.raises(FileNotFoundError):
        RppIndex(tmp_path / "missing.rpp", cache_dir=cache)


def test_patcher_noop_is_byte_exact(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    out = tmp_path / "noop.rpp"
    p = RppPatcher(fix.rpp_path)
    p.save_copy(out)
    assert out.read_bytes() == fix.rpp_path.read_bytes()
    assert _sha256(out) == _sha256(fix.rpp_path)

    with pytest.raises(ValueError, match="overwrite"):
        p.save_copy(fix.rpp_path)

    prot = tmp_path / "protected.rpp"
    p2 = RppPatcher(
        fix.rpp_path,
        policy=ProtectionPolicy(protected_filenames=frozenset({"protected.rpp"})),
    )
    with pytest.raises(ValueError, match="protected"):
        p2.save_copy(prot)


def test_patcher_edits_and_diff(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    cache = tmp_path / "cache"
    out = tmp_path / "patched.rpp"

    with RppIndex(fix.rpp_path, cache_dir=cache) as idx:
        tmap = idx.get_track_map()
        by_name = {t["name"]: t for t in tmap.values()}
        kick = by_name["Kick"]
        bass = by_name["Bass"]
        gtr = by_name["Guitars"]
        rbus = by_name["Rhythm Bus"]
        pad = by_name["Pad Synth"]
        verb = by_name["FX Verb"]

        p = RppPatcher(fix.rpp_path)
        p.set_master_vol(-1.5)
        p.set_track_vol(kick["byte_start"], kick["byte_end"], vol_db=-3.0, pan=0.5)
        p.set_track_mute_solo(pad["byte_start"], pad["byte_end"], muted=True, solo=1)
        p.set_track_phase(kick["byte_start"], kick["byte_end"], inverted=True)
        p.set_track_selection(pad["byte_start"], pad["byte_end"], selected=True)

        gtr_fx = idx.get_fx(gtr["idx"])
        sat = next(f for f in gtr_fx if "saturation" in f["name"].lower())
        p.set_fx_bypass(sat["byte_start"], bypassed=True)
        p.set_jsfx_slider(sat["byte_start"], sat["byte_end"], 1, 12.5)
        p.set_jsfx_slider(sat["byte_start"], sat["byte_end"], 2, 0.25)

        bass_eq = next(f for f in idx.get_fx(bass["idx"]) if "reaeq" in f["name"].lower())
        p.edit_reaeq_band(bass_eq["byte_start"], bass_eq["byte_end"], 2, freq_hz=300.0, gain_db=2.0)

        rbus_comp = next(f for f in idx.get_fx(rbus["idx"]) if "reacomp" in f["name"].lower())
        p.edit_reacomp(rbus_comp["byte_start"], rbus_comp["byte_end"], thresh_db=-10.0, ratio=4.0)

        p.edit_send(
            verb["byte_start"], verb["byte_end"], src_idx=gtr["idx"], vol_db=-9.0, muted=True
        )
        p.add_send(
            pad["idx"],
            pad["byte_start"],
            pad["byte_end"],
            src_idx=kick["idx"],
            vol_db=-6.0,
            dst_chan=2,
        )
        p.insert_fx_on_track(
            idx, 0, build_jsfx_block("utility/volume", [-0.2], custom_name="New Master Trim")
        )
        p.insert_fx_on_track(
            idx, pad["idx"], build_jsfx_block("utility/volume", [0.0], custom_name="Pad Trim")
        )
        p.insert_track_envelope(
            pad["byte_start"],
            pad["byte_end"],
            build_volenv_block([(0.0, 1.0, 0), (2.0, 0.5, 0)]),
        )

        kick_item = next(
            it for it in idx.get_items_in_range(0.0, 4.0) if it["track_idx"] == kick["idx"]
        )
        p.set_item_fades(
            kick_item["byte_start"], kick_item["byte_end"], fadein_s=0.05, fadeout_s=0.1
        )
        p.set_item_take_vol(
            kick_item["byte_start"], kick_item["byte_end"], take_vol_db=-2.0, take_pan=0.25
        )

        p.save_copy(out)

    with (
        RppIndex(fix.rpp_path, cache_dir=cache) as idx_old,
        RppIndex(out, cache_dir=cache) as idx_new,
    ):
        same = diff_projects(idx_old, idx_old)
        assert same["tracks_mix_changed_count"] == 0
        assert same["fx_tracks_changed_count"] == 0

        d = diff_projects(idx_old, idx_new)
        assert d["tracks_mix_changed_count"] >= 2
        assert d["master_fx_changed"] is True
        assert d["fx_tracks_changed_count"] >= 3

        new_t = {t["name"]: t for t in idx_new.get_tracks()}
        assert math.isclose(new_t["Kick"]["vol_db"], -3.0, abs_tol=0.05)
        assert math.isclose(new_t["Kick"]["pan"], 0.5, abs_tol=0.01)
        assert new_t["Pad Synth"]["muted"] == 1
        assert new_t["Pad Synth"]["nchan"] >= 4
        assert float(idx_new.get_meta()["master_vol_lin"]) < 0.9

        nb_eq = next(
            f for f in idx_new.get_fx(new_t["Bass"]["idx"]) if "reaeq" in f["name"].lower()
        )
        bands = decode_reaeq_chunk(out, nb_eq["byte_start"], nb_eq["byte_end"])
        assert math.isclose(bands[1]["freq_hz"], 300.0, abs_tol=0.5)
        assert math.isclose(bands[1]["gain_db"], 2.0, abs_tol=0.05)

        nr_c = next(
            f for f in idx_new.get_fx(new_t["Rhythm Bus"]["idx"]) if "reacomp" in f["name"].lower()
        )
        comp = decode_reacomp_chunk(out, nr_c["byte_start"], nr_c["byte_end"])
        assert math.isclose(comp["thresh_db"], -10.0, abs_tol=0.1)
        assert math.isclose(comp["ratio"], 4.0, abs_tol=0.05)

        new_it = next(
            it
            for it in idx_new.get_items_in_range(0.0, 4.0)
            if it["track_idx"] == new_t["Kick"]["idx"]
        )
        assert math.isclose(new_it["fadein_s"], 0.05, abs_tol=0.001)
        assert math.isclose(new_it["take_vol_db"], -2.0, abs_tol=0.05)


def test_slim_and_bloat_and_sync_manifest(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    # Create an orphaned audio file on disk so bloat audit picks it up
    orphan = tmp_path / "stems" / "orphan_unused.wav"
    orphan.write_bytes(b"RIFF" + b"\x00" * 128)

    # First bypass Guitar Sat so slim has an inactive FX to strip
    byp_rpp = tmp_path / "with_byp.rpp"
    with RppIndex(fix.rpp_path, cache_dir=tmp_path / "cache") as idx:
        sat = next(f for f in idx.get_fx() if "saturation" in f["name"].lower())
        p = RppPatcher(fix.rpp_path)
        p.set_fx_bypass(sat["byte_start"], bypassed=True)
        p.save_copy(byp_rpp)

    # Bloat analysis + sync manifest
    with RppIndex(byp_rpp, cache_dir=tmp_path / "cache") as idx:
        bloat = analyze_bloat(idx, song_query="Song A", scan_media_dir=True)
        assert bloat["fx_summary"]["bypassed_count"] == 1
        assert bloat["fx_summary"]["active_count"] >= 5
        assert bloat["song_slim_estimate"] is not None
        assert bloat["media_disk_audit"]["orphaned_audio_files"] == 1

        manifest = generate_sync_manifest(idx, song_query="Song A", remote_media_root="/srv/audio")
        assert manifest["relative_file_count"] == 4
        assert manifest["missing_file_count"] == 0
        assert "/srv/audio" in manifest["rsync_command_template"]

    # Slim clone: dry run and real write with media remap
    slim_out = tmp_path / "slim_a.rpp"
    dry_res = build_slim_clone(byp_rpp, slim_out, song_query="Song A", pad_s=1.0, dry_run=True)
    assert dry_res["dry_run"] is True and not slim_out.exists()
    assert dry_res["stripped_inactive_fx"] == 1
    assert dry_res["stripped_items"] >= 1

    real_res = build_slim_clone(
        byp_rpp,
        slim_out,
        song_query="Song A",
        pad_s=1.0,
        remap_media={str(tmp_path): "/remote/proj"},
    )
    assert slim_out.is_file()
    assert real_res["remapped_media_lines"] >= 1
    assert "/remote/proj" in slim_out.read_text(encoding="utf-8")

    # Strip noop FX via ChunkCodecRegistry
    codecs = ChunkCodecRegistry([_FakeNoopCodec()])
    noop_out = tmp_path / "no_noop.rpp"
    nres = strip_noop_fx_rpp(fix.rpp_path, noop_out, codecs=codecs)
    assert nres["stripped_noop_meters"] == 1
    with RppIndex(noop_out, cache_dir=tmp_path / "cache") as idx:
        assert not any("kick trim" in (f["custom_name"] or "").lower() for f in idx.get_fx())

    # Direct strip_fx_slots protects automated FX even if codec marks it noop
    with RppIndex(byp_rpp, cache_dir=tmp_path / "cache") as idx:
        p = RppPatcher(byp_rpp, codecs=codecs)
        inact, noop = strip_fx_slots(
            idx, p, None, strip_inactive_fx=True, strip_noop_meters=True, codecs=codecs
        )
        assert inact == 1 and noop == 1

    # prepare_render_clone
    rc_out = tmp_path / "render_clone.rpp"
    rres = prepare_render_clone(
        fix.rpp_path,
        rc_out,
        song_query="Song A",
        out_dir=str(tmp_path / "renders"),
        mode="master",
        fmt="wav24",
    )
    assert rc_out.is_file()
    assert rres["render_config"] is not None
