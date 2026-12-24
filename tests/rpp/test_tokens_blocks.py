"""Pure-stdlib unit tests for reaper_kit.rpp.tokens and reaper_kit.rpp.blocks."""

from __future__ import annotations

import base64
import math
import struct
from pathlib import Path

import pytest

from reaper_kit.config import JsfxSearchPath
from reaper_kit.rpp.blocks import (
    RENDER_CFG_WAV24,
    RENDER_CFG_WAV32,
    RENDER_STEMS_MODES,
    build_gate_fade_pts,
    build_jsfx_block,
    build_parmenv_block,
    build_reaeq_block,
    build_volenv_block,
    make_muted_track_stub,
    patch_reacomp_bytes,
    patch_reaeq_band_bytes,
    wet_range_points,
    wrap_fxchain_block,
)
from reaper_kit.rpp.decoders_cockos import decode_reacomp_chunk, decode_reaeq_chunk
from reaper_kit.rpp.patcher import _db_to_lin_str
from reaper_kit.rpp.tokens import (
    b64_safe_decode,
    decode_fx_b64_concat,
    detect_eol,
    encode_b64_lines,
    extract_b64_subblock_spans,
    find_block_close_offset,
    lin_to_db,
    new_guid,
    read_fx_b64_blocks,
    read_fx_b64_concat,
    splice_binary_span,
    splice_rpp_byte_spans,
    split_rpp_tokens,
    validate_rpp_balance,
)

from ..fixtures_encode import encode_reacomp_vst_lines


def test_split_rpp_tokens_quotes_and_whitespace() -> None:
    assert split_rpp_tokens('  NAME   "Lead Guitar" \t 123 ') == ["NAME", "Lead Guitar", "123"]
    assert split_rpp_tokens("NAME 'Verb \"Warm\"' `Backtick Name`") == [
        "NAME",
        'Verb "Warm"',
        "Backtick Name",
    ]
    assert split_rpp_tokens("") == []
    assert split_rpp_tokens("   \t\r\n  ") == []
    assert split_rpp_tokens('MARKER 1 0.0 "" 1') == ["MARKER", "1", "0.0", "", "1"]
    assert split_rpp_tokens('NAME "unterminated') == ["NAME", "unterminated"]
    # REAPER uses alternate quote delimiters rather than backslash escaping;
    # literal backslashes inside double quotes stop at the next double quote.
    assert split_rpp_tokens('NAME "a\\"b"') == ["NAME", "a\\", 'b"']


def test_lin_to_db_and_db_to_lin_roundtrip() -> None:
    assert lin_to_db(0.0) == -150.0
    assert lin_to_db(-1.0, floor_db=-120.0) == -120.0
    assert lin_to_db(1.0) == 0.0
    for db in (-60.0, -18.0, -6.0, -1.5, 0.0, 3.5, 12.0):
        lin = float(_db_to_lin_str(db))
        assert math.isclose(lin_to_db(lin), db, abs_tol=0.02)
    assert _db_to_lin_str(-150.0) == "0"


def test_new_guid_and_detect_eol(tmp_path: Path) -> None:
    g1, g2 = new_guid(), new_guid()
    assert g1 != g2
    assert g1.startswith("{") and g1.endswith("}") and g1 == g1.upper()
    assert len(g1) == 38

    lf = tmp_path / "lf.rpp"
    lf.write_bytes(b"<REAPER_PROJECT\n  SAMPLERATE 44100 0 0\n>\n")
    assert detect_eol(lf) == b"\n"

    crlf = tmp_path / "crlf.rpp"
    crlf.write_bytes(b"<REAPER_PROJECT\r\n  SAMPLERATE 44100 0 0\r\n>\r\n")
    assert detect_eol(crlf) == b"\r\n"


def test_validate_rpp_balance_cases(tmp_path: Path) -> None:
    good = tmp_path / "good.rpp"
    good.write_text('<REAPER_PROJECT 0.1\n  <TRACK\n    NAME "T1"\n  >\n>\n', encoding="utf-8")
    validate_rpp_balance(good)

    unclosed = tmp_path / "unclosed.rpp"
    unclosed.write_text("<REAPER_PROJECT 0.1\n  <TRACK\n    NAME A\n>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unbalanced"):
        validate_rpp_balance(unclosed)

    extra_close = tmp_path / "extra.rpp"
    extra_close.write_text("<REAPER_PROJECT 0.1\n>\n>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="closed early"):
        validate_rpp_balance(extra_close)

    leading_close = tmp_path / "lead_close.rpp"
    leading_close.write_text(">\n<REAPER_PROJECT\n>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unmatched"):
        validate_rpp_balance(leading_close)


def test_b64_helpers_and_subblocks(tmp_path: Path) -> None:
    assert b64_safe_decode([]) == b""
    assert b64_safe_decode(["A"]) == b""
    assert b64_safe_decode(["!@#!"]) == b""

    payload_a = struct.pack("<8i", *range(8))
    payload_b = bytes(range(120))  # Forces wrap at 128 base64 chars
    lines_a = encode_b64_lines(payload_a, indent=b"  ", eol=b"\n")
    lines_b = encode_b64_lines(payload_b, indent=b"  ", eol=b"\n")
    assert encode_b64_lines(b"") == []
    assert len(lines_b) >= 2

    raw_chunk = b'<VST "VST: Test"\n' + b"".join(lines_a) + b"".join(lines_b) + b">\n"
    rpp = tmp_path / "chunk.rpp"
    rpp.write_bytes(raw_chunk)

    blocks = read_fx_b64_blocks(rpp, 0, len(raw_chunk))
    assert blocks == [payload_a, payload_b]
    assert read_fx_b64_concat(rpp, 0, len(raw_chunk)) == payload_a + payload_b
    assert decode_fx_b64_concat(raw_chunk.splitlines(keepends=True)) == payload_a + payload_b

    spans = extract_b64_subblock_spans(raw_chunk.splitlines(keepends=True))
    assert len(spans) == 2
    assert spans[0][2] == payload_a
    assert spans[1][2] == payload_b

    # Non-b64 separator line splits contiguous blocks even when length == 128 without '='
    exact_96 = bytes(range(96))
    b64_128 = base64.b64encode(exact_96)
    assert len(b64_128) == 128 and not b64_128.endswith(b"=")
    split_lines = [
        b"<VST\n",
        b"  " + b64_128 + b"\n",
        b"  NOTE text\n",
        b"  " + b64_128 + b"\n",
        b">\n",
    ]
    split_spans = extract_b64_subblock_spans(split_lines)
    assert [s[2] for s in split_spans] == [exact_96, exact_96]


def test_splice_binary_and_rpp_byte_spans(tmp_path: Path) -> None:
    assert splice_binary_span(b"abcdef", 2, 4, b"XY") == b"abXYef"
    with pytest.raises(ValueError, match="Invalid binary splice span"):
        splice_binary_span(b"abc", 2, 1, b"")
    with pytest.raises(ValueError, match="Invalid binary splice span"):
        splice_binary_span(b"abc", 0, 5, b"")

    src = tmp_path / "src.rpp"
    dst = tmp_path / "dst.rpp"
    text = b'<REAPER_PROJECT 0.1\r\n  <TRACK\r\n    NAME "One"\r\n  >\r\n>\r\n'
    src.write_bytes(text)

    s1 = text.index(b"One")
    s2 = text.index(b"0.1")
    out = splice_rpp_byte_spans(
        src,
        dst,
        [(s1, s1 + 3, b"Two"), (s2, s2 + 3, b"0.2")],
        validate=True,
    )
    assert out == dst.resolve()
    assert dst.read_bytes() == b'<REAPER_PROJECT 0.2\r\n  <TRACK\r\n    NAME "Two"\r\n  >\r\n>\r\n'

    with pytest.raises(ValueError, match="overwrite source"):
        splice_rpp_byte_spans(src, src, [])
    with pytest.raises(ValueError, match="Overlapping"):
        splice_rpp_byte_spans(src, dst, [(0, 10, b"a"), (5, 12, b"b")])
    with pytest.raises(EOFError):
        splice_rpp_byte_spans(src, dst, [(len(text) + 50, len(text) + 51, b"x")])
    with pytest.raises(ValueError, match="unbalanced"):
        splice_rpp_byte_spans(src, dst, [(text.index(b">"), text.index(b">") + 1, b"")])


def test_find_block_close_offset() -> None:
    data = b"<A\n  <B\n    <C\n    >\n  >\n>\nTRAILING\n"
    end = find_block_close_offset(data, 0)
    assert data[:end].endswith(b">\n")
    assert data[end:] == b"TRAILING\n"
    b_off = data.index(b"  <B")
    b_end = find_block_close_offset(data, b_off)
    assert data[b_off:b_end] == b"  <B\n    <C\n    >\n  >\n"
    with pytest.raises(ValueError, match="Unclosed block"):
        find_block_close_offset(b"<A\n  <B\n  >\n", 0)


def test_block_builders_and_constants(tmp_path: Path) -> None:
    assert RENDER_CFG_WAV24 != RENDER_CFG_WAV32
    assert RENDER_STEMS_MODES["master"] == 0 and RENDER_STEMS_MODES["via-master"] == 128

    pts_in = wet_range_points(10.0, 20.0, ramp_s=0.5, inward=True)
    assert pts_in[0] == (0.0, 0.0, 0)
    assert pts_in[-1] == (20.0, 0.0, 0)
    assert all(pts_in[i][0] < pts_in[i + 1][0] for i in range(len(pts_in) - 1))

    pts_short = wet_range_points(1.0, 1.04, ramp_s=1.0, inward=True)
    assert all(pts_short[i][0] <= pts_short[i + 1][0] for i in range(len(pts_short) - 1))

    pts_out = wet_range_points(5.0, 10.0, ramp_s=0.2, inward=False)
    assert pts_out[0] == (0.0, 0.0, 0) and pts_out[-1][0] > 10.0

    pts_zero = wet_range_points(0.0, 5.0, ramp_s=0.1, inward=True)
    assert pts_zero[0] == (0.0, 1.0, 0)

    pe = build_parmenv_block("2:wet", pts_in, label="Wet / Test")
    assert b'<PARMENV 2:wet 0 1 0.5 "Wet / Test"' in pe and pe.endswith(b">\n")

    ve = build_volenv_block([(0.0, 1.0, 0), (1.0, 0.5, 0)], env_tag="VOLENV2")
    assert b"<VOLENV2" in ve and b"PT 1.000000 0.50000000 0" in ve

    jsfx_dir = tmp_path / "jsfx"
    (jsfx_dir / "custom").mkdir(parents=True)
    (jsfx_dir / "custom" / "gain.jsfx").write_text(
        "desc:Gain\nslider1:0<-12,12,0.1>Gain\nslider2:0<0,1,1>Mode\n@sample\n",
        encoding="utf-8",
    )
    js_blk = build_jsfx_block(
        "custom/gain",
        [1.5, 0],
        custom_name="My Gain",
        wet_range=(2.0, 6.0),
        search_path=JsfxSearchPath([jsfx_dir]),
    )
    assert b'<JS custom/gain "My Gain"' in js_blk
    assert b"<PARMENV 3:wet" in js_blk

    js_plain = build_jsfx_block("utility/volume", [-3.0], wet=0.5, bypassed=True, num_sliders=2)
    assert b"BYPASS 1 0 0" in js_plain and b"WET 0.500000" in js_plain

    wrapped = wrap_fxchain_block(js_plain)
    assert b"<FXCHAIN" in wrapped and wrapped.endswith(b"    >\n")

    raw_track = (
        b"  <TRACK {AAA}\n"
        b'    NAME "Unused"\n'
        b"    ISBUS 1 1\n"
        b"    TRACKID {AAA}\n"
        b"    <FXCHAIN\n    >\n"
        b"  >\n"
    )
    stub = make_muted_track_stub(raw_track, b"\n")
    assert b'NAME "Unused"' in stub and b"ISBUS 1 1" in stub and b"MUTESOLO 1 0 0" in stub
    assert b"<FXCHAIN" not in stub and b"MAINSEND 0 0" in stub

    gate, fade = build_gate_fade_pts(
        [(2.0, 4.0)], fade_s=0.1, pad_s=0.05, on_val=1.0, off_gate=0.0, on_gate=1.0
    )
    assert gate[0] == (0.0, 0.0, 1) and any(v == 1.0 for _, v, _ in fade)


def test_build_and_patch_reaeq_and_reacomp(tmp_path: Path) -> None:
    eq_bytes = build_reaeq_block(
        [
            {"type": "hpf", "freq_hz": 40.0, "gain_db": 0.0, "bw_oct": 0.71, "enabled": True},
            {"type": "bell", "freq_hz": 1000.0, "gain_db": 3.0, "bw_oct": 1.0, "enabled": True},
        ],
        custom_name="Test EQ",
        wet_range=(1.0, 4.0),
    )
    assert b"<PARMENV 8:wet" in eq_bytes
    rpp = tmp_path / "eq.rpp"
    rpp.write_bytes(eq_bytes)
    bands = decode_reaeq_chunk(rpp, 0, len(eq_bytes))
    assert len(bands) == 2
    assert bands[0]["type"] == "HPF" and math.isclose(bands[0]["freq_hz"], 40.0, abs_tol=0.1)
    assert bands[1]["type"] == "Band" and math.isclose(bands[1]["gain_db"], 3.0, abs_tol=0.05)

    # Extract only the <VST ...> lines for in-place byte patching
    eq_lines = eq_bytes.splitlines(keepends=True)
    vst_s = next(i for i, ln in enumerate(eq_lines) if ln.lstrip().startswith(b"<VST "))
    vst_e = next(i for i in range(vst_s + 1, len(eq_lines)) if eq_lines[i].strip() == b">") + 1
    vst_lines = eq_lines[vst_s:vst_e]
    orig_blocks = extract_b64_subblock_spans(vst_lines)
    assert len(orig_blocks) == 3
    s_li, e_li, repl, info = patch_reaeq_band_bytes(
        vst_lines, 2, freq_hz=2500.0, gain_db=-2.5, bw_oct=0.6, enabled=False, band_type="hs"
    )
    assert info["freq_hz"] == 2500.0 and info["gain_db"] == -2.5 and info["enabled"] is False
    patched_eq = b"".join(vst_lines[:s_li]) + repl + b"".join(vst_lines[e_li:])
    patched_blocks = extract_b64_subblock_spans(patched_eq.splitlines(keepends=True))
    assert len(patched_blocks) == len(orig_blocks) == 3
    assert [len(b[2]) for b in patched_blocks] == [len(b[2]) for b in orig_blocks]
    assert patched_blocks[0][2] == orig_blocks[0][2]
    assert patched_blocks[2][2] == orig_blocks[2][2]
    rpp_p = tmp_path / "eq_patched.rpp"
    rpp_p.write_bytes(patched_eq)
    pb = decode_reaeq_chunk(rpp_p, 0, len(patched_eq))
    assert pb[1]["type"] == "HighShelf" and pb[1]["enabled"] is False
    assert math.isclose(pb[1]["freq_hz"], 2500.0, abs_tol=0.1)
    assert math.isclose(pb[1]["gain_db"], -2.5, abs_tol=0.05)

    with pytest.raises(ValueError, match="band_num"):
        patch_reaeq_band_bytes(vst_lines, 9)

    rc_lines = [
        (ln + "\n").encode("utf-8")
        for ln in encode_reacomp_vst_lines(thresh_db=-18.0, ratio=2.0, indent="")
    ]
    cs, ce, crepl, cinfo = patch_reacomp_bytes(
        rc_lines,
        thresh_db=-12.0,
        ratio=4.0,
        attack_ms=20.0,
        release_ms=200.0,
        wet_db=-1.0,
        dry_db=-12.0,
        detector_input="sidechain",
    )
    assert cinfo["detector_id"] == 2
    patched_rc = b"".join(rc_lines[:cs]) + crepl + b"".join(rc_lines[ce:])
    rpp_c = tmp_path / "rc_patched.rpp"
    rpp_c.write_bytes(patched_rc)
    dec_c = decode_reacomp_chunk(rpp_c, 0, len(patched_rc))
    assert math.isclose(dec_c["thresh_db"], -12.0, abs_tol=0.1)
    assert math.isclose(dec_c["ratio"], 4.0, abs_tol=0.05)
    assert math.isclose(dec_c["attack_ms"], 20.0, abs_tol=0.1)
    assert dec_c["is_sidechain"] is True
