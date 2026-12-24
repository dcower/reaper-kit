"""Pure-stdlib, non-destructive REAPER .rpp timeline splicer (bit-exact byte-splice engine)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ProtectionPolicy
from .blocks import build_volenv_block
from .indexer import RppIndex, read_envelope_points
from .midi import is_drum_track, parse_stretch_marker_shift, slice_midi_source_lines
from .patcher import RppPatcher
from .routing import compute_routing_closure, eval_env_simple
from .tokens import new_guid

DEFAULT_ZONE_START_S = 18000.0
DEFAULT_REGION_SPACING_S = 90.0
DEFAULT_REGION_NUM_START = 101
PROJECT_BPM = 120.0
QN_PER_SEC = PROJECT_BPM / 60.0

_ITEM_HEADER_PREFIXES = (
    b"POSITION ", b"SNAPOFFS ", b"LENGTH ", b"LOOP ", b"ALLTAKES ",
    b"FADEIN ", b"FADEOUT ", b"MUTE ", b"SEL ", b"IGUID ", b"IID ",
    b"LOCK ", b"GROUP ", b"C_BEATATTACHMODE", b"NOTES", b"<NOTES", b"RESOURCEFN",
)


@dataclass
class SpliceSegment:
    """One copied source window [src_start, src_end] placed at dst_start."""

    src_start: float
    src_end: float
    dst_start: float
    track_idxs: list[int] | None = None
    midi_transpose_st: int = 0
    gain_db: float = 0.0
    gain_target_tracks: list[int] | None = None
    fadein_s: float = 0.010
    fadeout_s: float = 0.015
    label: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.src_end) - float(self.src_start))

    @property
    def dst_end(self) -> float:
        return float(self.dst_start) + self.duration_s


@dataclass
class AuditionRegion:
    """One named audition region at t >= 18000s built from 1+ SpliceSegments."""

    region_id: str
    region_name: str
    region_num: int
    dst_start: float
    dst_end: float
    segments: list[SpliceSegment] = field(default_factory=list)
    tail_ms: int = 2000
    meta: dict[str, Any] = field(default_factory=dict)


def _assert_safe_dst(src_path: Path, dst_path: Path, policy: ProtectionPolicy | None = None) -> None:
    s, d = src_path.expanduser().resolve(), dst_path.expanduser().resolve()
    if (True if policy is None else policy.no_overwrite_source) and d == s:
        raise ValueError(f"Refusing to overwrite source .rpp in place: {d}")
    if policy is not None and policy.is_path_protected(d):
        raise ValueError(f"Refusing to write to protected source .rpp: {d}")


def _split_item_blocks(lines: list[bytes]) -> tuple[list[bytes], list[list[bytes]], int]:
    """Split <ITEM> inner lines into (header_lines, takes_list, active_take_idx)."""
    item_header: list[bytes] = []
    takes: list[list[bytes]] = []
    cur_take: list[bytes] = []
    active_take_idx, in_takes, depth = 0, False, 0
    for ln in lines[1:-1]:
        s = ln.strip()
        if depth == 0:
            if s == b"TAKE" or s.startswith(b"TAKE "):
                if in_takes:
                    takes.append(cur_take)
                in_takes, cur_take = True, []
                if b"SEL" in s.split():
                    active_take_idx = len(takes)
                continue
            if not in_takes and s.startswith(_ITEM_HEADER_PREFIXES):
                item_header.append(ln)
            else:
                if not in_takes:
                    in_takes, cur_take = True, [ln]
                else:
                    cur_take.append(ln)
            if s.startswith(b"<"):
                depth += 1
        else:
            (cur_take if in_takes else item_header).append(ln)
            depth = depth + 1 if s.startswith(b"<") else (max(0, depth - 1) if s == b">" else depth)
    if in_takes and cur_take:
        takes.append(cur_take)
    return item_header, takes, (0 if active_take_idx >= len(takes) else active_take_idx)


def _format_fade_line(
    raw_stripped: bytes, tag: str, min_fade: float, new_len: float, body_indent: bytes, eol: bytes
) -> bytes:
    parts = raw_stripped.decode("ascii", errors="ignore").strip().split()
    cur_f = float(parts[2]) if len(parts) >= 3 else 0.0
    new_f = min(max(cur_f, min_fade), new_len * 0.25)
    if len(parts) >= 3:
        parts[2] = f"{new_f:.6g}"
        return body_indent + (" ".join(parts)).encode("ascii") + eol
    return body_indent + f"{tag} 1 {new_f:.6g} 0 1 0 0 0".encode("ascii") + eol


def _rebuild_item_header(
    item_header: list[bytes], body_indent: bytes, eol: bytes, is_midi: bool, loop_flag: bool,
    new_pos: float, new_len: float, new_iid: int, trim_left: float, trim_right: float,
    fadein_s: float, fadeout_s: float,
) -> list[bytes]:
    out: list[bytes] = []
    seen: set[bytes] = set()
    for ln in item_header:
        s = ln.lstrip(b" \t")
        if s.startswith((b"GROUP ", b"LOCK ")):
            continue
        if s.startswith(b"POSITION "):
            out.append(body_indent + f"POSITION {new_pos:.12f}".encode("ascii") + eol); seen.add(b"POSITION")
        elif s.startswith(b"LENGTH "):
            out.append(body_indent + f"LENGTH {new_len:.12f}".encode("ascii") + eol); seen.add(b"LENGTH")
        elif s.startswith(b"LOOP "):
            out.append(body_indent + f"LOOP {0 if is_midi else (1 if loop_flag else 0)}".encode("ascii") + eol); seen.add(b"LOOP")
        elif s.startswith(b"ALLTAKES "):
            out.append(body_indent + b"ALLTAKES 0" + eol); seen.add(b"ALLTAKES")
        elif s.startswith(b"MUTE "):
            out.append(body_indent + b"MUTE 0 0" + eol); seen.add(b"MUTE")
        elif s.startswith(b"SEL "):
            out.append(body_indent + b"SEL 0" + eol); seen.add(b"SEL")
        elif s.startswith(b"IGUID "):
            out.append(body_indent + f"IGUID {new_guid()}".encode("ascii") + eol); seen.add(b"IGUID")
        elif s.startswith(b"IID "):
            out.append(body_indent + f"IID {new_iid}".encode("ascii") + eol); seen.add(b"IID")
        elif s.startswith(b"FADEIN "):
            out.append(body_indent + b"FADEIN 1 0 0 1 0 0 0" + eol if is_midi else _format_fade_line(s, "FADEIN", fadein_s if trim_left > 1e-6 else 0.005, new_len, body_indent, eol))
            seen.add(b"FADEIN")
        elif s.startswith(b"FADEOUT "):
            out.append(body_indent + b"FADEOUT 1 0 0 1 0 0 0" + eol if is_midi else _format_fade_line(s, "FADEOUT", fadeout_s if trim_right > 1e-6 else 0.005, new_len, body_indent, eol))
            seen.add(b"FADEOUT")
        else:
            out.append(ln)
    if b"IGUID" not in seen:
        out.append(body_indent + f"IGUID {new_guid()}".encode("ascii") + eol)
    if b"IID" not in seen:
        out.append(body_indent + f"IID {new_iid}".encode("ascii") + eol)
    return out


def _read_take_volpan(take0_lines: list[bytes], sel_lines: list[bytes], active_idx: int) -> tuple[float, float, float, str]:
    item_vol, item_pan, take0_vol, pan_law = 1.0, 0.0, 1.0, "-1"
    for ln in take0_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"VOLPAN "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            if len(parts) >= 4:
                item_vol, item_pan, take0_vol = float(parts[1]), float(parts[2]), float(parts[3])
                pan_law = parts[4] if len(parts) >= 5 else pan_law
            break
    if active_idx == 0:
        return item_vol, item_pan, take0_vol, pan_law
    eff_take_vol, eff_pan = 1.0, item_pan
    for ln in sel_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"TAKEVOLPAN "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            if len(parts) >= 3:
                t_pan, eff_take_vol = float(parts[1]), float(parts[2])
                if abs(t_pan) > 1e-6:
                    eff_pan = t_pan
            break
    return item_vol, eff_pan, eff_take_vol, pan_law


def _consume_nested_block(lines: list[bytes], start_li: int) -> tuple[list[bytes], int]:
    blk, depth, li = [lines[start_li]], 1, start_li + 1
    while li < len(lines) and depth > 0:
        cln = lines[li]
        cs = cln.strip()
        blk.append(cln)
        depth += 1 if cs.startswith(b"<") else (-1 if cs == b">" else 0)
        li += 1
    return blk, li


def clone_and_slice_item(
    raw_item: bytes, orig_pos: float, orig_len: float, active_type: str,
    src_start: float, src_end: float, dst_start: float, new_iid: int,
    midi_transpose_st: int = 0, allow_midi_transpose: bool = False,
    fadein_s: float = 0.010, fadeout_s: float = 0.015, eol: bytes = b"\r\n", bpm: float = PROJECT_BPM,
) -> bytes | None:
    """Clone an <ITEM ...> block sliced cleanly to [src_start, src_end] -> dst_start."""
    orig_end = orig_pos + orig_len
    clip_start, clip_end = max(orig_pos, src_start), min(orig_end, src_end)
    new_len = clip_end - clip_start
    if new_len < 1e-3:
        return None
    trim_left, trim_right = max(0.0, clip_start - orig_pos), max(0.0, orig_end - clip_end)
    new_pos = dst_start + (clip_start - src_start)

    lines = raw_item.splitlines(keepends=True)
    if len(lines) < 3 or not lines[0].lstrip().startswith(b"<ITEM"):
        return None
    item_indent = lines[0][: len(lines[0]) - len(lines[0].lstrip(b" \t"))]
    body_indent = item_indent + b"  "
    item_header, takes, active_take_idx = _split_item_blocks(lines)
    if not takes:
        return None

    sel_lines = takes[active_take_idx]
    item_vol, eff_pan, eff_take_vol, pan_law = _read_take_volpan(takes[0], sel_lines, active_take_idx)
    is_midi = (active_type == "MIDI") or any(ln.lstrip(b" \t").startswith(b"<SOURCE MIDI") for ln in sel_lines)
    loop_flag = any(ln.strip().startswith(b"LOOP ") and len(ln.strip().split()) >= 2 and ln.strip().split()[1] == b"1" for ln in item_header)

    soffs_sec, soffs_qn, playrate = 0.0, None, 1.0
    for ln in sel_lines:
        s = ln.lstrip(b" \t")
        if s.startswith(b"SOFFS "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            soffs_sec = float(parts[1]) if len(parts) >= 2 else soffs_sec
            soffs_qn = float(parts[2]) if len(parts) >= 3 else soffs_qn
        elif s.startswith(b"PLAYRATE "):
            parts = s.decode("ascii", errors="ignore").strip().split()
            playrate = float(parts[1]) if len(parts) >= 2 else playrate

    new_header = _rebuild_item_header(
        item_header, body_indent, eol, is_midi, loop_flag,
        new_pos, new_len, new_iid, trim_left, trim_right, fadein_s, fadeout_s,
    )
    new_take_lines: list[bytes] = []
    volpan_emitted = False
    volpan_line = body_indent + f"VOLPAN {item_vol:.14g} {eff_pan:.6g} {eff_take_vol:.14g} {pan_law}".encode("ascii") + eol

    li = 0
    while li < len(sel_lines):
        ln = sel_lines[li]
        s = ln.lstrip(b" \t")
        if s.startswith((b"VOLPAN ", b"TAKEVOLPAN ")):
            if not volpan_emitted:
                new_take_lines.append(volpan_line); volpan_emitted = True
        elif s.startswith(b"SOFFS "):
            if not volpan_emitted:
                new_take_lines.append(volpan_line); volpan_emitted = True
            new_take_lines.append(body_indent + (b"SOFFS 0 0" if is_midi else f"SOFFS {soffs_sec + trim_left * playrate:.14g}".encode("ascii")) + eol)
        elif s.startswith(b"PLAYRATE "):
            new_take_lines.append(body_indent + b"PLAYRATE 1 1 0 -1 0 0.0025" + eol if is_midi else ln)
        elif s.startswith(b"GUID "):
            new_take_lines.append(body_indent + f"GUID {new_guid()}".encode("ascii") + eol)
        elif s.startswith(b"SM ") and not is_midi:
            new_take_lines.append(parse_stretch_marker_shift(ln, trim_left * playrate) if trim_left > 1e-7 else ln)
        elif s.startswith(b"<SOURCE "):
            src_blk, li = _consume_nested_block(sel_lines, li)
            if not volpan_emitted:
                new_take_lines.append(volpan_line); volpan_emitted = True
            if s.startswith(b"<SOURCE MIDI"):
                new_take_lines.extend(slice_midi_source_lines(
                    src_blk, soffs_sec=soffs_sec, soffs_qn=soffs_qn, playrate=playrate,
                    loop_flag=loop_flag, trim_left_s=trim_left, new_len_s=new_len,
                    transpose_st=midi_transpose_st, allow_transpose=allow_midi_transpose, bpm=bpm, eol=eol,
                ))
            else:
                new_take_lines.extend(src_blk)
            continue
        else:
            new_take_lines.append(ln)
        li += 1

    if not volpan_emitted:
        new_take_lines.insert(0, volpan_line)
    return b"".join([lines[0]] + new_header + new_take_lines + [lines[-1]])


def _append_points_to_envelope(raw_env: bytes, extra_pts: list[tuple[float, float, int]], eol: bytes) -> bytes:
    if not extra_pts:
        return raw_env
    lines = raw_env.splitlines(keepends=True)
    if len(lines) < 2:
        return raw_env
    pt_indent = next((ln[: len(ln) - len(ln.lstrip(b" \t"))] for ln in lines[1:-1] if ln.lstrip(b" \t").startswith(b"PT ")), b"      ")
    extra_lines = [pt_indent + f"PT {t:.6f} {v:.8f} {sh}".encode("ascii") + eol for t, v, sh in sorted(extra_pts, key=lambda x: x[0])]
    return b"".join(lines[:-1]) + b"".join(extra_lines) + lines[-1]


def _extract_shifted_env_points(
    orig_pts: list[tuple[float, float, int]], src_start: float, src_end: float,
    dst_start: float, is_step_env: bool = False, gain_mult: float = 1.0,
) -> list[tuple[float, float, int]]:
    sh_def = 1 if is_step_env else 0
    pts = [(dst_start, eval_env_simple(orig_pts, src_start, side="right") * gain_mult, sh_def)]
    pts.extend((dst_start + (t - src_start), v * gain_mult, sh) for t, v, sh in orig_pts if src_start + 1e-4 < t < src_end - 1e-4)
    pts.append((dst_start + (src_end - src_start), eval_env_simple(orig_pts, src_end, side="left") * gain_mult, sh_def))
    return pts


def _merge_region_envelopes(
    reg_env_contribs: dict[int, list[tuple[float, float, list[tuple[float, float, int]], bool, str]]],
    env_spans: dict[int, list[tuple[float, float, list[tuple[float, float, int]], bool, str]]],
) -> None:
    for eid, contribs in reg_env_contribs.items():
        if len(contribs) == 1:
            env_spans.setdefault(eid, []).append(contribs[0])
            continue
        contribs.sort(key=lambda c: c[0])
        if all(contribs[k + 1][0] >= contribs[k][1] - 1e-3 for k in range(len(contribs) - 1)):
            env_spans.setdefault(eid, []).extend(contribs)
            continue
        min_s, max_e = min(c[0] for c in contribs), max(c[1] for c in contribs)
        is_fx_b, etype = any(c[3] for c in contribs), contribs[0][4]
        is_step = etype in ("MUTEENV", "AUXMUTEENV")
        merged_pts: list[tuple[float, float, int]] = []
        for tg in sorted({p[0] for c in contribs for p in c[2]}):
            vals = [eval_env_simple(c[2], tg, side="right") for c in contribs if c[0] - 1e-4 <= tg <= c[1] + 1e-4]
            if vals:
                merged_pts.append((tg, max(vals) if etype in ("MUTEENV", "AUXMUTEENV", "VOLENV2", "VOLENV") else vals[0], 1 if is_step else 0))
        env_spans.setdefault(eid, []).append((min_s, max_e, merged_pts, is_fx_b, etype))


def build_spliced_rpp(
    src_rpp: str | Path, dst_rpp: str | Path, regions: list[AuditionRegion],
    neutral_anchor_t: float = 17990.0, *, policy: ProtectionPolicy | None = None,
    gain_target_map: Mapping[int, int] | None = None, bpm: float = PROJECT_BPM,
) -> dict[str, Any]:
    """Build a new non-destructive .rpp containing all original songs plus spliced audition regions."""
    src, dst = Path(src_rpp).expanduser().resolve(), Path(dst_rpp).expanduser().resolve()
    _assert_safe_dst(src, dst, policy=policy)
    if not regions:
        raise ValueError("build_spliced_rpp requires at least one AuditionRegion.")

    with RppIndex(src) as idx:
        tmap, tracks = idx.get_track_map(), idx.get_tracks()
        patcher = RppPatcher(src, policy=policy)
        eol = patcher.eol_bytes
        envs_by_track: dict[int, list[dict[str, Any]]] = {}
        env_orig_pts: dict[int, list[tuple[float, float, int]]] = {}
        for e in idx.get_all_envelopes(active_only=True):
            envs_by_track.setdefault(int(e["track_idx"]), []).append(e)
            env_orig_pts[int(e["id"])] = read_envelope_points(src, e["byte_start"], e["byte_end"])

        new_items_by_track: dict[int, list[bytes]] = {}
        env_spans: dict[int, list[tuple[float, float, list[tuple[float, float, int]], bool, str]]] = {}
        new_volenv_spans: dict[int, list[tuple[float, float, float]]] = {}
        master_vol_gain_spans: list[tuple[float, float, float]] = []
        all_used_leaf_tracks: set[int] = set()
        all_closure_tracks: set[int] = set()
        referenced_media: set[str] = set()
        iid_counter, total_items_cloned, midi_transposed_count = 9000001, 0, 0
        region_reports: list[dict[str, Any]] = []

        for reg in sorted(regions, key=lambda r: r.dst_start):
            reg_items, reg_leafs = 0, set()
            reg_env_contribs: dict[int, list[tuple[float, float, list[tuple[float, float, int]], bool, str]]] = {}
            for seg in reg.segments:
                allowed = set(seg.track_idxs) if seg.track_idxs is not None else None
                seg_leafs, seg_items = set(), []
                for it in idx.get_items_in_range(seg.src_start, seg.src_end, unmuted_only=True):
                    ti = int(it["track_idx"])
                    if ti not in tmap or tmap[ti].get("effective_muted") or (allowed is not None and ti not in allowed):
                        continue
                    t_mute = [e for e in envs_by_track.get(ti, []) if e["env_type"] == "MUTEENV"]
                    if t_mute:
                        mpts = env_orig_pts[int(t_mute[0]["id"])]
                        mid_t = 0.5 * (max(it["pos_s"], seg.src_start) + min(it["end_s"], seg.src_end))
                        if eval_env_simple(mpts, mid_t, side="right") < 0.5 and eval_env_simple(mpts, seg.src_start, side="right") < 0.5:
                            continue
                    seg_leafs.add(ti)
                    seg_items.append(it)

                closure, send_buses = compute_routing_closure(idx, seg_leafs)
                reg_leafs |= seg_leafs; all_used_leaf_tracks |= seg_leafs; all_closure_tracks |= closure

                for it in seg_items:
                    ti = int(it["track_idx"])
                    allow_tr = (seg.midi_transpose_st != 0) and (not is_drum_track(tmap[ti]["path"]))
                    cloned = clone_and_slice_item(
                        patcher._read_span(it["byte_start"], it["byte_end"]),
                        float(it["pos_s"]), float(it["len_s"]), str(it.get("active_type") or ""),
                        seg.src_start, seg.src_end, seg.dst_start, iid_counter,
                        midi_transpose_st=seg.midi_transpose_st, allow_midi_transpose=allow_tr,
                        fadein_s=seg.fadein_s, fadeout_s=seg.fadeout_s, eol=eol, bpm=bpm,
                    )
                    if cloned is not None:
                        iid_counter += 1; reg_items += 1; total_items_cloned += 1
                        new_items_by_track.setdefault(ti, []).append(cloned)
                        if allow_tr and str(it.get("active_type") or "") == "MIDI":
                            midi_transposed_count += 1
                        if it.get("active_file"):
                            referenced_media.add(str(it["active_file"]))

                gain_mult = 10.0 ** (seg.gain_db / 20.0) if abs(seg.gain_db) > 1e-4 else 1.0
                if abs(seg.gain_db) <= 1e-4:
                    gain_targets: set[int] = set()
                elif seg.gain_target_tracks is not None:
                    gain_targets = {int(x) for x in seg.gain_target_tracks}
                else:
                    gain_targets = {gain_target_map.get(lt, lt) if gain_target_map else lt for lt in seg_leafs}
                if 0 in gain_targets:
                    master_vol_gain_spans.append((seg.dst_start, seg.dst_end, gain_mult))

                for ti in sorted(closure):
                    is_gain_tgt, is_fx_bus, has_volenv = ti in gain_targets, ti in send_buses, False
                    for e in envs_by_track.get(ti, []):
                        eid, etype = int(e["id"]), str(e["env_type"])
                        is_step = etype in ("MUTEENV", "AUXMUTEENV") or str(e.get("param_idx") or "").endswith(":bypass")
                        is_vol = etype in ("VOLENV2", "VOLENV")
                        has_volenv = has_volenv or is_vol
                        pts = _extract_shifted_env_points(env_orig_pts[eid], seg.src_start, seg.src_end, seg.dst_start, is_step, gain_mult if (is_gain_tgt and is_vol) else 1.0)
                        reg_env_contribs.setdefault(eid, []).append((seg.dst_start, seg.dst_end, pts, is_fx_bus, etype))
                    if is_gain_tgt and not has_volenv:
                        new_volenv_spans.setdefault(ti, []).append((seg.dst_start, seg.dst_end, gain_mult))

            _merge_region_envelopes(reg_env_contribs, env_spans)
            region_reports.append({
                "region_id": reg.region_id, "region_name": reg.region_name, "region_num": reg.region_num,
                "dst_start": round(reg.dst_start, 4), "dst_end": round(reg.dst_end, 4),
                "duration_s": round(reg.dst_end - reg.dst_start, 4), "items_cloned": reg_items,
                "leaf_tracks": sorted(reg_leafs), "leaf_track_names": [f"#{ti} {tmap[ti]['path']}" for ti in sorted(reg_leafs)],
            })

        master_envs_patched = 0
        for e in envs_by_track.get(0, []):
            eid, etype = int(e["id"]), str(e["env_type"])
            pname, pidx = str(e.get("param_name") or "").lower(), str(e.get("param_idx") or "").lower()
            orig_pts = env_orig_pts[eid]
            last_t, last_v = (orig_pts[-1][0], orig_pts[-1][1]) if orig_pts else (0.0, 0.0)
            neutral_v = 1.0 if etype == "MASTERVOLENV2" else (0.0 if ("volume adjustment" in pname or pidx == "0" or ":wet" in pidx or "wet" in pname) else None)
            if neutral_v is not None and neutral_anchor_t > last_t + 1.0:
                extra = [(neutral_anchor_t - 0.1, last_v, 0), (neutral_anchor_t, neutral_v, 0)]
                if etype == "MASTERVOLENV2":
                    for gs, ge, glin in sorted(master_vol_gain_spans, key=lambda x: x[0]):
                        if gs - extra[-1][0] > 0.02:
                            extra.append((gs - 0.010, 1.0, 0))
                        extra.extend([(gs, glin, 0), (ge, glin, 0), (ge + 0.015, 1.0, 0)])
                patcher.replace_span(e["byte_start"], e["byte_end"], _append_points_to_envelope(patcher._read_span(e["byte_start"], e["byte_end"]), extra, eol))
                master_envs_patched += 1

        env_by_id = {int(e["id"]): e for elist in envs_by_track.values() for e in elist}
        for eid, spans in env_spans.items():
            e = env_by_id[eid]
            etype = str(e["env_type"])
            is_step = etype in ("MUTEENV", "AUXMUTEENV") or str(e.get("param_idx") or "").endswith(":bypass")
            sh_def = 1 if is_step else 0
            spans.sort(key=lambda x: x[0])
            extra_pts: list[tuple[float, float, int]] = []
            prev_val, prev_end = (env_orig_pts[eid][-1][1] if env_orig_pts[eid] else 0.0), neutral_anchor_t - 1.0
            for si, (ds, de, pts, is_fx_bus, _et) in enumerate(spans):
                if not pts:
                    continue
                if ds - prev_end > 0.05:
                    extra_pts.append((ds - (0.002 if is_step else 0.008), prev_val, sh_def))
                extra_pts.extend(pts)
                if (spans[si + 1][0] if si + 1 < len(spans) else 1e12) - de > 10.0 and is_fx_bus:
                    reset_v = 0.0 if etype in ("MUTEENV", "AUXMUTEENV", "VOLENV2", "VOLENV") else pts[-1][1]
                    extra_pts.extend([(de + 3.0, pts[-1][1], sh_def), (de + 4.0, reset_v, sh_def)])
                    prev_val, prev_end = reset_v, de + 4.0
                else:
                    prev_val, prev_end = pts[-1][1], de
            patcher.replace_span(e["byte_start"], e["byte_end"], _append_points_to_envelope(patcher._read_span(e["byte_start"], e["byte_end"]), extra_pts, eol))

        new_volenvs_created = 0
        for ti in sorted(set(new_items_by_track) | set(new_volenv_spans)):
            payload: list[bytes] = []
            if ti in new_volenv_spans:
                vpts: list[tuple[float, float, int]] = [(0.0, 1.0, 0)]
                for gs, ge, glin in sorted(new_volenv_spans[ti], key=lambda x: x[0]):
                    if gs - vpts[-1][0] > 0.02:
                        vpts.append((gs - 0.008, 1.0, 0))
                    vpts.extend([(gs, glin, 0), (ge, glin, 0), (ge + 0.008, 1.0, 0)])
                payload.append(build_volenv_block(vpts, env_tag="VOLENV2", indent="    ", eol=patcher.eol))
                new_volenvs_created += 1
            payload.extend(new_items_by_track.get(ti, []))
            if payload:
                patcher.insert_at(patcher._line_start_of_closing_gt(int(tmap[ti]["byte_end"])), b"".join(payload))

        first_t_start, marker_insert_off, off = int(tracks[0]["byte_start"]), -1, 0
        for ln in patcher._read_span(0, first_t_start).splitlines(keepends=True):
            if ln.lstrip(b" \t").startswith(b"MARKER "):
                marker_insert_off = off + len(ln)
            off += len(ln)
        marker_lines: list[bytes] = []
        for reg in sorted(regions, key=lambda r: r.dst_start):
            qname = f'"{reg.region_name}"' if (" " in reg.region_name or not reg.region_name) else reg.region_name
            marker_lines.append(f"  MARKER {reg.region_num} {reg.dst_start:.6f} {qname} 1 0 1 B {new_guid()} 0".encode("utf-8") + eol)
            marker_lines.append(f'  MARKER {reg.region_num} {reg.dst_end:.6f} "" 1'.encode("utf-8") + eol)
        patcher.insert_at(marker_insert_off if marker_insert_off >= 0 else first_t_start, b"".join(marker_lines))
        written = patcher.save_copy(dst)

    return {
        "src_rpp": str(src), "out_rpp": str(written), "out_mb": round(written.stat().st_size / 1048576.0, 2),
        "regions_built": len(regions), "total_items_cloned": total_items_cloned,
        "midi_transposed_items": midi_transposed_count, "used_leaf_tracks": sorted(all_used_leaf_tracks),
        "active_closure_tracks": sorted(all_closure_tracks), "master_envs_patched": master_envs_patched,
        "track_envs_patched": len(env_spans), "new_volenvs_created": new_volenvs_created,
        "referenced_media_count": len(referenced_media), "referenced_media": sorted(referenced_media),
        "regions": region_reports,
    }
