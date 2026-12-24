"""Unit tests for render.graph, render.cache, render.dsp_nodes, and render.renderer."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from reaper_kit.render import (
    Graph,
    Renderer,
    high_shelf_sos,
    low_shelf_sos,
    peaking_sos,
    reaeq_band_sos,
)
from reaper_kit.render.cache import RenderCache, normalize_sections
from reaper_kit.render.dsp_nodes import (
    _fader_to_amp,
    _high_shelf_sos,
    _low_shelf_sos,
    _peaking_sos,
    _reaeq_band_sos,
    apply_reacomp,
    apply_reaeq,
    apply_reaeq_with_envs,
    eval_envelope,
)
from reaper_kit.rpp.decoders_cockos import reaeq_norm_to_bw, reaeq_norm_to_hz

from ..fixtures import build_synthetic_project

SR = 8000


def _write_wav(path: Path, data: np.ndarray, sr: int = SR) -> Path:
    sf.write(str(path), data.astype(np.float32), sr, subtype="FLOAT")
    return path


def _sine(freq_hz: float, dur_s: float, amp: float = 0.25, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    s = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return np.stack([s, s], axis=1)


def test_zero_torch_imported_in_subprocess() -> None:
    code = (
        "import sys\n"
        "from reaper_kit.render import Graph, Renderer\n"
        "from reaper_kit.render.cache import RenderCache\n"
        "from reaper_kit.render.dsp_nodes import apply_reaeq, apply_reacomp, eval_envelope\n"
        "for mod in ('torch', 'torchaudio', 'demucs', 'transformers', 'pedalboard'):\n"
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
        "print('ZERO_TORCH_OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "ZERO_TORCH_OK" in res.stdout


def test_graph_load_clone_and_mutations(tmp_path: Path) -> None:
    fix = build_synthetic_project(tmp_path, sr=SR, dur_s=1.0)
    g = Graph.from_rpp(fix.rpp_path, cache_dir=tmp_path / "cache")
    assert g.sr == SR
    assert len(g.tracks) == 6
    assert len(g.master["fx"]) == 2

    c = g.clone()
    c.trim_track_db(2, -6.0)
    assert math.isclose(c.track_vol_db(2), -6.0, abs_tol=0.05)
    assert math.isclose(g.track_vol_db(2), 0.0, abs_tol=0.05)

    c.insert_js(2, "utility/volume", [-1.0], "Extra Trim")
    c.set_sliders(2, "Extra Trim", {1: -3.0})
    assert c.fx_list(2)[-1]["sliders"][0] == -3.0
    c.insert_reaeq(
        2, [{"type": "Band", "freq_hz": 500.0, "gain_db": 2.0}], "Bell EQ", before="Extra Trim"
    )
    assert c.fx_list(2)[-2]["name"] == "Bell EQ"
    c.bypass_fx(2, "Bell EQ", True)
    assert c.fx_list(2)[-2]["bypassed"] is True
    c.remove_fx(2, "Bell EQ")
    c.add_send(2, 5, vol_db=-6.0, dst_chan=2)
    c.set_send_db(2, 5, -3.0)
    c.insert_parmenv(2, "Extra Trim", "0:vol", [(0.0, 0.0, 0), (1.0, 1.0, 0)])
    c.apply_ops(
        [
            {"op": "set_track_vol", "track": 2, "vol_db": -2.0},
            {
                "op": "insert_reaeq",
                "track": 0,
                "bands": [{"type": "bell", "freq_hz": 1000, "gain_db": 1.0}],
                "wet_range": [0.1, 0.5],
            },
            {"op": "insert_vol_automation", "track": 0, "points": [(0.0, 1.0, 0), (1.0, 0.5, 0)]},
            {"op": "edit_reacomp", "track": 1, "fx": "Rhythm Glue", "thresh_db": -12.0},
        ]
    )
    assert c.master["volenv"] is not None
    with pytest.raises(NotImplementedError):
        c.apply_ops([{"op": "unsupported_op", "track": 0}])
    with pytest.raises(KeyError):
        c.find_fx(2, "does_not_exist")

    c.master["fx"][-1]["inert"] = True
    c.revive_inert_reaeq()
    assert c.master["fx"][-1]["inert"] is False


def test_dsp_nodes_eq_comp_and_envelopes() -> None:
    assert peaking_sos is _peaking_sos
    assert low_shelf_sos is _low_shelf_sos
    assert high_shelf_sos is _high_shelf_sos
    assert reaeq_band_sos is _reaeq_band_sos
    assert _peaking_sos(1000.0, 3.0, 1.0, SR).shape == (1, 6)
    assert _low_shelf_sos(120.0, 2.0, 0.707, SR).shape == (1, 6)
    assert _high_shelf_sos(3000.0, -2.0, 0.707, SR).shape == (1, 6)

    assert (
        _reaeq_band_sos({"type": "Band", "freq_hz": 500, "gain_db": 0.0, "enabled": True}, SR)
        is None
    )
    assert (
        _reaeq_band_sos({"type": "Band", "freq_hz": 500, "gain_db": 3.0, "enabled": False}, SR)
        is None
    )
    assert (
        _reaeq_band_sos({"type": "LPF", "freq_hz": SR * 0.49, "gain_db": 0.0, "enabled": True}, SR)
        is None
    )
    for btype in ("Band", "LowShelf", "HighShelf", "HPF", "LPF", "Notch", "BandPass"):
        sos = _reaeq_band_sos(
            {"type": btype, "freq_hz": 800.0, "gain_db": 3.0, "bw_oct": 1.0, "enabled": True}, SR
        )
        assert sos is not None and sos.shape == (6,)
    with pytest.raises(NotImplementedError):
        _reaeq_band_sos({"type": "MagicFilter", "freq_hz": 800.0, "gain_db": 3.0}, SR)

    # Peaking EQ at 1000 Hz +6 dB should boost 1000 Hz sine by ~6 dB
    tone = _sine(1000.0, 0.25, amp=0.1, sr=SR)
    boosted = apply_reaeq(
        tone,
        [{"type": "Band", "freq_hz": 1000.0, "gain_db": 6.0, "bw_oct": 1.0, "enabled": True}],
        SR,
    )
    gain_db = 20.0 * math.log10(float(np.std(boosted[500:])) / float(np.std(tone[500:])))
    assert math.isclose(gain_db, 6.0, abs_tol=0.6)

    # Dynamic freq envelope path
    ev = np.linspace(0.2, 0.5, len(tone))
    dyn_out = apply_reaeq_with_envs(
        tone,
        [{"type": "Band", "freq_hz": 500.0, "gain_db": 4.0, "bw_oct": 1.0, "enabled": True}],
        SR,
        1.0,
        {0: {0: ev}},
        reaeq_norm_to_hz,
        reaeq_norm_to_bw,
    )
    assert dyn_out.shape == tone.shape and np.all(np.isfinite(dyn_out))

    # ReaComp reduces amplitude above threshold and rejects 2ch aux-sidechain
    loud = _sine(440.0, 0.25, amp=0.5, sr=SR)
    comp_cfg = {
        "thresh_db": -20.0,
        "ratio": 4.0,
        "attack_ms": 1.0,
        "release_ms": 50.0,
        "knee_db": 2.0,
    }
    comp_out = apply_reacomp(loud, comp_cfg, SR)
    assert float(np.std(comp_out[400:])) < float(np.std(loud[400:])) * 0.7

    with pytest.raises(ValueError, match="sidechain"):
        apply_reacomp(loud, {**comp_cfg, "is_sidechain": True}, SR)

    sc_buf = np.concatenate(
        [_sine(440.0, 0.25, amp=0.2, sr=SR), _sine(200.0, 0.25, amp=0.8, sr=SR)], axis=1
    )
    sc_out = apply_reacomp(sc_buf, {**comp_cfg, "is_sidechain": True}, SR)
    assert float(np.std(sc_out[400:, :2])) < float(np.std(sc_buf[400:, :2])) * 0.6

    # Envelopes: all shapes 0..4, single point, voltype=1, empty error
    t = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    assert np.allclose(eval_envelope([(0.0, 0.7, 0)], t), 0.7)
    for shape in (0, 1, 2, 3, 4):
        vals = eval_envelope([(0.0, 0.0, shape), (1.0, 1.0, shape)], t)
        assert vals[0] == 0.0 and vals[-1] == 1.0
        if shape == 1:
            assert vals[2] == 0.0
        else:
            assert 0.0 < vals[2] < 1.0
    assert np.isclose(_fader_to_amp(np.array([1.0]))[0], 1.0)
    assert eval_envelope([(0.0, 0.5, 0)], np.array([0.0]), voltype=1)[0] < 0.6
    with pytest.raises(ValueError, match="empty"):
        eval_envelope([], t)


def test_render_cache_ram_disk_and_pinning(tmp_path: Path) -> None:
    assert normalize_sections({"a": (0.0, 1.0)}) == [("a", 0.0, 1.0)]
    assert normalize_sections([{"id": "v1", "start_s": 2.0, "end_s": 4.0}]) == [("v1", 2.0, 2.0)]
    assert normalize_sections([(1.0, 0.5)]) == [("sec_0", 1.0, 0.5)]

    wav_mono = _write_wav(tmp_path / "mono.wav", np.full((SR, 1), 0.25, dtype=np.float32))
    wav_sil = _write_wav(tmp_path / "sil.wav", np.zeros((SR, 2), dtype=np.float32))
    arr = RenderCache.load_stem_disk(str(wav_mono), 0, 200)
    assert arr is not None and arr.shape == (200, 2)
    assert RenderCache.load_stem_disk(str(wav_sil), 0, 200) is None
    assert RenderCache.load_stem_disk(str(wav_mono), SR * 2, 100) is None
    padded = RenderCache.load_stem_disk(str(wav_mono), SR - 50, 100)
    assert padded is not None and padded.shape == (100, 2) and float(padded[-1, 0]) == 0.0

    cache = RenderCache(
        cache_mb=0.01, disk_cache_dir=tmp_path / "dcache", min_disk_cache_cost_s=0.01
    )
    assert cache.hash_obj({"b": 1, "a": 2}) == cache.hash_obj({"a": 2, "b": 1})

    # RAM LRU eviction
    a1 = np.ones((1000, 2), dtype=np.float32)  # 8 KB
    cache.put("k1", {"a": a1}, cost_s=0.1)
    cache.put("k2", {"a": a1.copy()}, cost_s=10.0)
    assert cache.get("k2") is not None
    assert cache.get("k1") is None  # lower cost/byte evicted

    # Disk cache stores only DISK_CACHE_PREFIXES
    cache.put_any("pre:abc", {"a": a1}, cost_s=0.5)
    cache.put_any("other:abc", {"a": a1}, cost_s=0.5)
    assert cache.disk_get("pre:abc") is not None
    assert cache.disk_get("other:abc") is None

    # Section pinning exact + subspan + unpin
    g = Graph()
    g.sr = SR
    g.tracks[1] = {"stem": str(wav_mono), "stem_pos": 0.0}
    pin = cache.pin_sections(g, [("s1", 0.0, 0.25)], preroll_s=0.0, workers=1)
    assert pin["slices_pinned"] == 1
    assert cache.load_stem(str(wav_mono), 0, int(0.25 * SR)) is not None
    sub = cache.load_stem(str(wav_mono), 10, 50)
    assert sub is not None and sub.shape == (50, 2)
    cache.unpin_sections()
    assert cache.stats()["pinned_slices"] == 0


def test_renderer_summing_pan_mute_sends_and_cache(tmp_path: Path) -> None:
    sig_l = _sine(220.0, 0.5, amp=0.2, sr=SR)
    sig_r = _sine(440.0, 0.5, amp=0.2, sr=SR)
    w1 = _write_wav(tmp_path / "t1.wav", sig_l)
    w2 = _write_wav(tmp_path / "t2.wav", sig_r)

    g = Graph()
    g.sr = SR
    g.tracks = {
        1: {
            "name": "Bus",
            "parent": 0,
            "vol": 1.0,
            "pan": 0.0,
            "muted": False,
            "mainsend": True,
            "nchan": 2,
            "stem": None,
            "stem_pos": 0.0,
            "volenv": None,
            "panenv": None,
            "fx": [],
        },
        2: {
            "name": "ChildA",
            "parent": 1,
            "vol": 1.0,
            "pan": -1.0,
            "muted": False,
            "mainsend": True,
            "nchan": 2,
            "stem": str(w1),
            "stem_pos": 0.0,
            "volenv": None,
            "panenv": None,
            "fx": [],
        },
        3: {
            "name": "ChildB",
            "parent": 1,
            "vol": 1.0,
            "pan": 1.0,
            "muted": False,
            "mainsend": True,
            "nchan": 2,
            "stem": str(w2),
            "stem_pos": 0.0,
            "volenv": None,
            "panenv": None,
            "fx": [],
        },
    }
    g.orig_to_tid = {1: 1, 2: 2, 3: 3}

    ren = Renderer(
        preroll_s=0.0,
        cache_mb=16.0,
        disk_cache_dir=None,
        volatile=(2,),
        min_cache_cost_s=0.0,
        threads=2,
    )
    try:
        out1 = ren.render(g, 0.0, 0.25, taps=(2, 3), post_fader_taps=True)
        mix = out1["mix"]
        assert mix.shape == (int(0.25 * SR), 2)
        # Pan law: ChildA hard-left (L=sig_l, R=0), ChildB hard-right (L=0, R=sig_r)
        assert np.allclose(mix[:, 0], sig_l[: len(mix), 0], atol=1e-5)
        assert np.allclose(mix[:, 1], sig_r[: len(mix), 1], atol=1e-5)
        assert float(np.max(np.abs(out1["taps"][2][:, 1]))) == 0.0
        assert float(np.max(np.abs(out1["taps"][3][:, 0]))) == 0.0

        # Second identical render hits RAM cache
        out2 = ren.render(g, 0.0, 0.25)
        assert np.allclose(out2["mix"], mix)
        assert ren.cache_stats()["ram_hits"] >= 1

        # Mutate volatile track 2 (mute it) -> L channel drops to zero, R stays intact
        g2 = g.clone()
        g2.tracks[2]["muted"] = True
        out3 = ren.render(g2, 0.0, 0.25)
        assert float(np.max(np.abs(out3["mix"][:, 0]))) == 0.0
        assert np.allclose(out3["mix"][:, 1], sig_r[: len(mix), 1], atol=1e-5)

        # Master session & proxy master helper
        sess = ren.prepare_master_session(g, [("s1", 0.0, 0.25)], preroll_s=0.0, workers=1)
        assert sess is not None
        proxy = Renderer.build_proxy_master_graph(
            g, js_path="utility/volume", sliders=[-1.0], name="Proxy"
        )
        assert len(proxy.master["fx"]) == 1

        # Feedback loop detection
        g_loop = g.clone()
        g_loop.sends = [
            {
                "src": 2,
                "dst": 3,
                "mode": 0,
                "vol": 0.5,
                "src_chan": 0,
                "dst_chan": 0,
                "muted": False,
            },
            {
                "src": 3,
                "dst": 2,
                "mode": 0,
                "vol": 0.5,
                "src_chan": 0,
                "dst_chan": 0,
                "muted": False,
            },
        ]
        with pytest.raises(RuntimeError, match="feedback loop"):
            ren.render(g_loop, 0.0, 0.1)
    finally:
        ren.close()

    assert "torch" not in sys.modules
