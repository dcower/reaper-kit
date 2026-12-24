"""Unit tests for decoders_jsfx, decoders_cockos, routing, midi, and mute_fade."""

from __future__ import annotations

import base64
import math
import struct
from pathlib import Path
from typing import Any

import pytest

from reaper_kit.config import ChunkCodecRegistry, JsfxSearchPath
from reaper_kit.rpp.blocks import build_jsfx_block, build_volenv_block
from reaper_kit.rpp.decoders_cockos import (
    decode_cockos_plugin,
    decode_reacomp_chunk,
    decode_reaeq_chunk,
    decode_reafir_chunk,
    decode_reagate_chunk,
    decode_reatune_chunk,
    decode_reaxcomp_chunk,
    eval_reaeq_band_db,
    eval_reaeq_response_db,
    reaeq_norm_to_bw,
    reaeq_norm_to_db,
    reaeq_norm_to_hz,
    reapitch_norm_to_st,
)
from reaper_kit.rpp.decoders_jsfx import (
    CockosChunkCodec,
    decode_js_sliders,
    decode_jsfx_named,
    decode_plugin_deep,
    parse_jsfx_slider_defs,
)
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.midi import (
    extract_midi_notes_from_item,
    is_drum_track,
    parse_stretch_marker_shift,
    safe_midi_transpose,
    slice_midi_source_lines,
)
from reaper_kit.rpp.mute_fade import analyze_mute_fade_pairs
from reaper_kit.rpp.patcher import RppPatcher
from reaper_kit.rpp.routing import (
    active_track_closure,
    analyze_routing,
    compute_routing_closure,
    compute_song_silence_gaps,
    describe_fx,
    detect_orphaned_sidechains,
    eval_env_simple,
    fmt_mmss,
    is_muted_by_muteenv_entire_window,
    resolve_track,
    send_tap_mode,
    trace_signal_path,
)

from ..fixtures import build_synthetic_project
from ..fixtures_encode import encode_reacomp_vst_lines, encode_reaeq_vst_lines


def _write_b64_vst(path: Path, blocks: list[bytes]) -> int:
    lines = ['<VST "VST: Synthetic" synth.vst 0 "" 1234 ""']
    for b in blocks:
        enc = base64.b64encode(b).decode("ascii")
        lines.extend("  " + enc[i : i + 128] for i in range(0, len(enc), 128))
    lines.append(">")
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return len(raw)


def test_jsfx_decoder_and_deep_dispatch(tmp_path: Path) -> None:
    fx_root = tmp_path / "effects"
    (fx_root / "utility").mkdir(parents=True)
    (fx_root / "utility" / "volume.jsfx").write_text(
        "desc:Volume Adjustment\n"
        "slider1:0<-150,150,0.1>Adjustment (dB)\n"
        "slider2:0<-150,150,0.1>Max Volume (dB)\n"
        "slider3:0<0,1,1{Off,On}>-Hidden Flag\n"
        "slider4:1<0,1,1{Linear,Exp}>Mode\n"
        "@init\n",
        encoding="utf-8",
    )
    sp = JsfxSearchPath([fx_root])
    defs = parse_jsfx_slider_defs("utility/volume", search_path=sp)
    assert defs[1]["label"] == "Adjustment (dB)"
    assert defs[3]["hidden"] is True
    assert defs[4]["enums"] == ["Linear", "Exp"]

    js_bytes = build_jsfx_block("utility/volume", [-2.5, -0.5, 1, 1], num_sliders=4)
    rpp = tmp_path / "js.rpp"
    rpp.write_bytes(js_bytes)
    tokens = decode_js_sliders(rpp, js_bytes.index(b"<JS "), len(js_bytes))
    assert tokens[:4] == ["-2.5", "-0.5", "1", "1"]

    named = decode_jsfx_named("utility/volume", "-2.5 -0.5 1 1", search_path=sp)
    assert named["params"]["Adjustment (dB)"] == -2.5
    assert named["params"]["Mode"] == "1 (Exp)"
    assert "-Hidden Flag" not in named["params"]
    assert named["hard_clip_ceiling_db"] == -0.5

    class _CustomCodec:
        name = "custom_fmt"

        def matches(self, fx_row: dict[str, Any]) -> bool:
            return "custom" in str(fx_row.get("name", "")).lower()

        def decode(self, rpp_path: Path, byte_start: int, byte_end: int) -> dict[str, Any]:
            return {"gain": 1.25}

        def is_noop(self, rpp_path: Path, fx_row: dict[str, Any]) -> bool:
            return False

    reg = ChunkCodecRegistry([_CustomCodec()])
    res = decode_plugin_deep(rpp, {"name": "CustomFX", "byte_start": 0, "byte_end": 10}, codecs=reg)
    assert res == {"decoder": "custom_fmt", "gain": 1.25}

    js_res = decode_plugin_deep(
        rpp,
        {
            "name": "utility/volume",
            "plugin_type": "JS",
            "js_path": "utility/volume",
            "js_sliders": "-2.5 -0.5 1 1",
            "byte_start": 0,
            "byte_end": 10,
        },
        search_path=sp,
    )
    assert js_res["decoder"] == "JSFX" and js_res["params"]["Adjustment (dB)"] == -2.5

    # CockosChunkCodec.matches identifies Cockos plugins and decode reads the VST header line.
    cc = CockosChunkCodec()
    assert cc.matches({"name": "VST: ReaEQ (Cockos)"}) is True
    assert cc.matches({"name": "JS: utility/volume"}) is False
    assert cc.is_noop(rpp, {"name": "VST: ReaEQ (Cockos)"}) is False

    rc_chunk = (
        "\n".join(encode_reacomp_vst_lines(thresh_db=-14.0, ratio=4.0, indent="")) + "\n"
    ).encode("utf-8")
    rc_rpp = tmp_path / "cc_reacomp.rpp"
    rc_rpp.write_bytes(rc_chunk)
    rc_dec = cc.decode(rc_rpp, 0, len(rc_chunk))
    assert rc_dec["decoder"] == "ReaComp"
    assert math.isclose(rc_dec["thresh_db"], -14.0, abs_tol=0.1)
    assert math.isclose(rc_dec["ratio"], 4.0, abs_tol=0.05)

    eq_chunk = (
        "\n".join(
            encode_reaeq_vst_lines(
                [
                    {
                        "type": "bell",
                        "freq_hz": 1200.0,
                        "gain_db": 4.5,
                        "bw_oct": 1.0,
                        "enabled": True,
                    }
                ],
                indent="",
            )
        )
        + "\n"
    ).encode("utf-8")
    eq_rpp = tmp_path / "cc_reaeq.rpp"
    eq_rpp.write_bytes(eq_chunk)
    eq_dec = cc.decode(eq_rpp, 0, len(eq_chunk))
    assert eq_dec["decoder"] == "ReaEQ"
    assert eq_dec["total_bands"] == 1
    assert math.isclose(eq_dec["active_bands"][0]["freq_hz"], 1200.0, abs_tol=0.1)
    assert math.isclose(eq_dec["active_bands"][0]["gain_db"], 4.5, abs_tol=0.1)
    assert cc.decode(rc_rpp, 10, 10) == {}


def test_cockos_norm_helpers_and_bode_response() -> None:
    assert reaeq_norm_to_hz(0.0) == 20.0
    assert math.isclose(reaeq_norm_to_hz(1.0), 24000.0, abs_tol=0.1)
    assert reaeq_norm_to_bw(0.0) == 0.01
    assert reaeq_norm_to_bw(1.0) == 4.0
    assert reaeq_norm_to_db(0.25) == 0.0
    assert reaeq_norm_to_db(0.0) == -120.0
    assert reapitch_norm_to_st(0.5) == 0.0
    assert reapitch_norm_to_st(1.0) == 24.0

    freqs = [50.0, 200.0, 1000.0, 5000.0, 15000.0]
    bell = {"type": "Band", "freq_hz": 1000.0, "gain_db": 6.0, "bw_oct": 1.0, "enabled": True}
    resp = eval_reaeq_band_db(bell, freqs)
    assert math.isclose(resp[2], 6.0, abs_tol=0.3)
    assert eval_reaeq_band_db({**bell, "enabled": False}, freqs) == [0.0] * len(freqs)
    assert eval_reaeq_band_db({**bell, "gain_db": 0.0}, freqs) == [0.0] * len(freqs)

    hpf = {"type": "HPF", "freq_hz": 200.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True}
    lpf = {"type": "LPF", "freq_hz": 5000.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True}
    ls = {"type": "LowShelf", "freq_hz": 150.0, "gain_db": 3.0, "bw_oct": 1.0, "enabled": True}
    hs = {"type": "HighShelf", "freq_hz": 6000.0, "gain_db": -3.0, "bw_oct": 1.0, "enabled": True}
    notch = {"type": "Notch", "freq_hz": 1000.0, "gain_db": 0.0, "bw_oct": 0.5, "enabled": True}
    bp = {"type": "BandPass", "freq_hz": 1000.0, "gain_db": 0.0, "bw_oct": 0.5, "enabled": True}
    assert eval_reaeq_band_db(hpf, freqs)[0] < -10.0
    assert eval_reaeq_band_db(lpf, freqs)[-1] < -10.0
    assert eval_reaeq_band_db(ls, freqs)[0] > 1.5
    assert eval_reaeq_band_db(hs, freqs)[-1] < -1.5
    assert eval_reaeq_band_db(notch, freqs)[2] < -20.0
    assert eval_reaeq_band_db(bp, freqs)[2] > eval_reaeq_band_db(bp, freqs)[0]
    assert len(eval_reaeq_response_db([bell, hpf], freqs)) == len(freqs)


def test_cockos_chunk_decoders_synthetic(tmp_path: Path) -> None:
    # ReaXcomp
    rx_state = struct.pack("<2i", 56, 2) + struct.pack("<7d", 250.0, 1.0, 0.5, 2.5, 0.01, 0.1, 0.0)
    rx_state += struct.pack("<7d", 25000.0, 1.0, 0.25, 3.0, 0.01, 0.1, 0.0)
    p_rx = tmp_path / "rx.rpp"
    n_rx = _write_b64_vst(p_rx, [struct.pack("<15i", *([0] * 15)), rx_state])
    dec_rx = decode_reaxcomp_chunk(p_rx, 0, n_rx)
    assert dec_rx["num_bands"] == 2 and dec_rx["bands"][0]["top_hz"] == 250.0
    assert (
        decode_cockos_plugin(p_rx, {"name": "ReaXcomp", "byte_start": 0, "byte_end": n_rx})[
            "decoder"
        ]
        == "ReaXcomp"
    )

    # ReaGate
    rg_vals = [0.0] * 19
    rg_vals[0] = 0.1  # -20 dB
    rg_vals[1] = 0.01  # 5 ms
    rg_vals[2] = 0.02  # 100 ms
    rg_vals[7] = 2.0 / 1024.0  # Aux L+R sidechain
    rg_vals[18] = 1.0  # invert_wet
    rg_blk = b"\xef\xbe\xad\xde" + struct.pack("<I", 1) + struct.pack("<19f", *rg_vals)
    p_rg = tmp_path / "rg.rpp"
    n_rg = _write_b64_vst(p_rg, [rg_blk])
    dec_rg = decode_reagate_chunk(p_rg, 0, n_rg)
    assert math.isclose(dec_rg["thresh_db"], -20.0, abs_tol=0.1)
    assert dec_rg["is_sidechain"] is True and dec_rg["invert_wet"] is True
    assert (
        decode_cockos_plugin(p_rg, {"name": "ReaGate", "byte_start": 0, "byte_end": n_rg})[
            "decoder"
        ]
        == "ReaGate"
    )

    # ReaFir
    rf_ints = [0] * 10
    rf_ints[2] = 4096
    rf_ints[6] = 4  # Subtract
    rf_raw = b"\x00" * 60 + struct.pack("<10i", *rf_ints) + b"\x00" * 16
    p_rf = tmp_path / "rf.rpp"
    n_rf = _write_b64_vst(p_rf, [rf_raw])
    dec_rf = decode_reafir_chunk(p_rf, 0, n_rf)
    assert dec_rf["fft_size"] == 4096 and "Subtract" in dec_rf["mode"]
    assert (
        decode_cockos_plugin(p_rf, {"name": "ReaFir", "byte_start": 0, "byte_end": n_rf})["decoder"]
        == "ReaFir"
    )

    # ReaTune
    rt_hdr = struct.pack("<11i", 1, 0, 50, 440, 1, 0xFFF, 25, 0, 0, 0, 0)
    rt_tail = (
        struct.pack("<i", 1) + b"\x00" * 16 + struct.pack("<9iI", 0, 0, 0, 1, 2, 0, 0, 0, 0, 4 << 4)
    )
    p_rt = tmp_path / "rt.rpp"
    n_rt = _write_b64_vst(p_rt, [struct.pack("<15i", *([0] * 15)), rt_hdr + rt_tail])
    dec_rt = decode_reatune_chunk(p_rt, 0, n_rt)
    assert dec_rt["mode"] == "AutoCorrect" and dec_rt["overlap"] == "4x"
    assert dec_rt["scale_notes"] == "Chromatic" and dec_rt["key_root"] == "C"
    assert (
        decode_cockos_plugin(p_rt, {"name": "ReaTune", "byte_start": 0, "byte_end": n_rt})[
            "decoder"
        ]
        == "ReaTune"
    )

    # ReaEQ & ReaComp dispatch via decode_cockos_plugin
    assert (
        decode_cockos_plugin(p_rt, {"name": "UnknownVST", "byte_start": 0, "byte_end": n_rt}) == {}
    )
    assert decode_reaeq_chunk(p_rt, 0, 10) == []
    assert decode_reacomp_chunk(p_rt, 0, 10) == {}


def test_routing_envelopes_and_orphan_sidechains(tmp_path: Path) -> None:
    assert fmt_mmss(65.0) == "01:05"
    assert fmt_mmss(65.4) == "01:05.4"
    assert send_tap_mode(0) == "POST-FADER"
    assert send_tap_mode(1) == "PRE-FX"
    assert send_tap_mode(3) == "PRE-FADER"

    step_pts = [(0.0, 0.0, 1), (2.0, 0.0, 1), (2.0, 1.0, 1), (4.0, 1.0, 1), (4.0, 0.0, 1)]
    assert eval_env_simple([], 1.0) == 0.0
    assert eval_env_simple(step_pts, -1.0) == 0.0
    assert eval_env_simple(step_pts, 10.0) == 0.0
    assert eval_env_simple(step_pts, 2.0, side="right") == 1.0
    assert eval_env_simple(step_pts, 2.0, side="left") == 0.0
    assert eval_env_simple(step_pts, 4.0, side="left") == 1.0
    assert eval_env_simple(step_pts, 4.0, side="right") == 0.0
    assert eval_env_simple([(0.0, 0.0, 0), (2.0, 1.0, 0)], 1.0) == 0.5

    assert is_muted_by_muteenv_entire_window([(0.0, 0.0, 1), (10.0, 0.0, 1)], 1.0, 5.0) is True
    assert is_muted_by_muteenv_entire_window([(0.0, 0.0, 1), (3.0, 1.0, 1)], 1.0, 5.0) is False

    fin, fill, gaps = compute_song_silence_gaps(
        0.0, 20.0, {1: [{"pos_s": 0.0, "end_s": 5.0}, {"pos_s": 12.0, "end_s": 16.0}]}, {}, {}
    )
    assert fin == 5.0 and fill < 50.0 and len(gaps) == 2

    fix = build_synthetic_project(tmp_path, dur_s=4.0)
    with RppIndex(fix.rpp_path, cache_dir=tmp_path / "cache") as idx:
        tmap = idx.get_track_map()
        act, _its, sends_by_dst = active_track_closure(idx, 0.0, 4.0)
        assert len(act) == 6
        assert resolve_track(tmap, act, "master") == 0
        assert resolve_track(tmap, act, "#2") == 2
        assert resolve_track(tmap, act, "bass") == 3
        with pytest.raises(KeyError):
            resolve_track(tmap, act, "no_such_track")

        closure, sb = compute_routing_closure(idx, {4})
        assert 6 in closure and 6 in sb

        sends_by_src: dict[int, list[dict[str, Any]]] = {}
        for s in idx.get_sends():
            sends_by_src.setdefault(s["src_idx"], []).append(s)
        assert trace_signal_path(idx, 2, tmap, sends_by_src) == [2, 1, 0]
        assert trace_signal_path(idx, 0, tmap, sends_by_src) == [0]

        routing = analyze_routing(idx, song_query="Song A")
        assert routing["scope"] == "Song A"
        assert len(routing["master_fx"]) == 2
        fx_desc = describe_fx(idx, idx.get_fx(1)[0], decode_details=True)
        assert "reacomp" in fx_desc

        # Orphan sidechain detection: send to dst_chan=2 with no sidechain consumer
        orphans = detect_orphaned_sidechains(
            idx,
            tmap,
            {
                4: [
                    {
                        "src_idx": 2,
                        "dst_idx": 4,
                        "vol_db": 0.0,
                        "mode": 0,
                        "src_chan": 0,
                        "dst_chan": 2,
                    }
                ]
            },
            {4: []},
        )
        assert len(orphans) == 1 and "3/4" in orphans[0]["channels"]
        assert sends_by_dst  # sanity


def test_midi_helpers_and_mute_fade_pairs(tmp_path: Path) -> None:
    assert is_drum_track("Drums / Kick") is True
    assert is_drum_track("Pad Synth") is False
    assert safe_midi_transpose("Drums / Snare", 5) == 0
    assert safe_midi_transpose("Lead Synth", -3) == -3

    sm = b"      SM 1.5 1.5 0 + 3.0 3.0 0\n"
    shifted = parse_stretch_marker_shift(sm, 0.5)
    assert b"SM 1 1.5 0 + 2.5 3.0 0" in shifted
    assert parse_stretch_marker_shift(b"OTHER line\n", 1.0) == b"OTHER line\n"

    src_lines = [
        b"      <SOURCE MIDI\n",
        b"        HASDATA 1 960 QN\n",
        b"        E 0 b0 07 64\n",
        b"        E 0 b0 40 7f\n",
        b"        E 0 90 3c 64\n",
        b"        Em 480 90 40 60\n",
        b"        E 480 80 3c 00\n",
        b"        E 960 b0 7b 00\n",
        b"      >\n",
    ]
    sliced = slice_midi_source_lines(
        src_lines,
        loop_flag=True,
        new_len_s=2.0,
        transpose_st=2,
        allow_transpose=True,
        bpm=120.0,
        eol=b"\n",
    )
    txt = b"".join(sliced).decode("ascii")
    assert "90 3e 64" in txt  # 0x3c transposed +2 -> 0x3e
    assert "b0 40 00" in txt  # sustain pedal released
    assert "b0 7b 00" in txt  # all notes off
    assert "Em " not in txt

    # Extract MIDI notes from synthetic project item
    fix = build_synthetic_project(tmp_path, dur_s=4.0, include_midi=True)
    with RppIndex(fix.rpp_path, cache_dir=tmp_path / "cache") as idx:
        midi_it = next(
            it for it in idx.get_items_in_range(0.0, 10.0) if it["active_type"] == "MIDI"
        )
        notes = extract_midi_notes_from_item(
            fix.rpp_path,
            midi_it["byte_start"],
            midi_it["byte_end"],
            midi_it["pos_s"],
            midi_it["len_s"],
        )
        assert [n["note"] for n in notes] == [60, 64, 67]

        # Test mute_fade: clean fade mute (with VOLENV2 at 0) vs hard unfaded mute
        pad_t = next(t for t in idx.get_tracks() if t["name"] == "Pad Synth")
        kick_t = next(t for t in idx.get_tracks() if t["name"] == "Kick")
        p = RppPatcher(fix.rpp_path)
        p.insert_track_envelope(
            pad_t["byte_start"],
            pad_t["byte_end"],
            build_volenv_block([(0.0, 1.0, 0), (1.0, 1.0, 0), (1.2, 0.0, 0)], env_tag="VOLENV2")
            + build_volenv_block([(0.0, 1.0, 1), (1.2, 0.0, 1)], env_tag="MUTEENV"),
        )
        p.insert_track_envelope(
            kick_t["byte_start"],
            kick_t["byte_end"],
            build_volenv_block([(0.0, 1.0, 1), (2.0, 0.0, 1)], env_tag="MUTEENV"),
        )
        mf_rpp = tmp_path / "mute_fade.rpp"
        p.save_copy(mf_rpp)

    with RppIndex(mf_rpp, cache_dir=tmp_path / "cache") as idx2:
        tmap2 = idx2.get_track_map()
        res = analyze_mute_fade_pairs(idx2, list(tmap2.keys()), 0.0, 4.0, tmap2)
        assert len(res["clean_fade_mutes"]) == 1
        assert res["clean_fade_mutes"][0]["fade_ms"] == 200.0
        assert len(res["hard_mute_toggles"]) == 1

    # Sanity check encode_reacomp_vst_lines helper import used by decoders_cockos test
    rc_txt = "\n".join(encode_reacomp_vst_lines(thresh_db=-15.0, ratio=3.0, indent="")) + "\n"
    p_rc = tmp_path / "rc.rpp"
    p_rc.write_text(rc_txt, encoding="utf-8")
    assert (
        decode_cockos_plugin(p_rc, {"name": "ReaComp", "byte_start": 0, "byte_end": len(rc_txt)})[
            "decoder"
        ]
        == "ReaComp"
    )
