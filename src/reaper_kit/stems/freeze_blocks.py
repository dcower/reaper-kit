"""Low-level RPP track/item/FX block builders and recipe remapping for stem freezing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import ChunkCodecRegistry, ProtectionPolicy
from ..rpp import FxDict, RppIndex, RppPatcher, split_rpp_tokens
from .fingerprint import HygieneMismatchError
from .freeze_plan import FreezeStemTap, new_guid


def strip_fx_matching(
    rpp_path: str | Path,
    out_path: str | Path,
    predicate: Callable[[FxDict], bool],
    *,
    policy: ProtectionPolicy | None = None,
    codecs: ChunkCodecRegistry | None = None,
) -> list[str]:
    """Remove FX slots matching `predicate(fx_row)` using exact BYPASS..next-slot byte spans."""
    rpp_p, stripped = Path(rpp_path).expanduser().resolve(), []
    with RppIndex(rpp_p) as idx:
        patcher = RppPatcher(rpp_p, policy=policy, codecs=codecs)
        meta, tmap = idx.get_meta(), idx.get_track_map()
        fx_by_t: dict[int, list[FxDict]] = defaultdict(list)
        for f in idx.get_fx():
            fx_by_t[int(f["track_idx"])].append(f)

        def _find_byp(fx_bs: int) -> int | None:
            ws = max(0, fx_bs - 180)
            pre = patcher._read_span(ws, fx_bs)
            if (pos := pre.rfind(b"BYPASS ")) < 0:
                return None
            return ws + (nl + 1 if (nl := pre.rfind(b"\n", 0, pos)) >= 0 else 0)

        for ti, flist in fx_by_t.items():
            flist.sort(key=lambda x: int(x["slot_idx"]))
            chain_end = (
                int(meta.get("master_fx_byte_end") or 0)
                if ti == 0
                else int(tmap[ti].get("fxchain_byte_end") or 0)
            )
            if chain_end <= 0:
                continue
            closing_gt = patcher._line_start_of_closing_gt(chain_end)
            starts = [_find_byp(int(f["byte_start"])) for f in flist]
            for si, fx in enumerate(flist):
                if not predicate(fx) or (s_pos := starts[si]) is None:
                    continue
                e_pos = (
                    starts[si + 1]
                    if (si + 1 < len(flist) and starts[si + 1] is not None)
                    else closing_gt
                )
                if e_pos is not None and e_pos > s_pos:
                    patcher.replace_span(s_pos, e_pos, b"")
                    stripped.append(f"T{ti}#{int(fx['slot_idx']) + 1} ({fx['name']})")
        patcher.save_copy(out_path)
    return stripped


def strip_fx_slots_from_block(block: bytes, drop_slots: set[int]) -> bytes:
    """Drop zero-based FX slot indices from a raw `<TRACK>` or project header byte block."""
    if not drop_slots:
        return block
    out, in_ch, depth, slot, skip = [], False, 0, -1, False
    for ln in block.splitlines(keepends=True):
        s = ln.strip()
        if not in_ch:
            out.append(ln)
            if s.startswith((b"<FXCHAIN", b"<MASTERFXLIST")):
                in_ch, depth, slot, skip = True, 1, -1, False
            continue
        if depth == 1 and s.startswith(b"BYPASS "):
            slot += 1
            skip = slot in drop_slots
        if s.startswith(b"<"):
            depth += 1
            if not skip:
                out.append(ln)
        elif s == b">":
            depth -= 1
            if depth == 0:
                in_ch = skip = False
                out.append(ln)
            elif not skip:
                out.append(ln)
        elif not skip:
            out.append(ln)
    return b"".join(out)


def build_tap_track_block(
    stem: FreezeStemTap | Mapping[str, Any], *, indent: str = "  ", eol: str = "\n"
) -> bytes:
    """Build a non-destructive pre-bus freeze tap `<TRACK>` block (`MAINSEND 0`, `SEL 1`)."""
    sid = stem.stem_id if isinstance(stem, FreezeStemTap) else str(stem["stem_id"])
    taps = (
        [t.to_dict() for t in stem.taps] if isinstance(stem, FreezeStemTap) else list(stem["taps"])
    )
    tg = new_guid()
    lines = [
        f"{indent}<TRACK {tg}",
        f'{indent}  NAME "{sid}"',
        f"{indent}  VOLPAN 1 0 -1 -1 1",
        f"{indent}  MUTESOLO 0 0 0",
        f"{indent}  IPHASE 0",
        f"{indent}  ISBUS 0 0",
        f"{indent}  SEL 1",
        f"{indent}  NCHAN 2",
        f"{indent}  FX 1",
        f"{indent}  TRACKID {tg}",
        f"{indent}  MAINSEND 0 0",
    ]
    lines.extend(
        f"{indent}  AUXRECV {int(tp['src_track']) - 1} {int(tp.get('mode', 0))} {10.0 ** (float(tp.get('vol_db', 0.0)) / 20.0):.14g} 0 0 0 0 {int(tp.get('src_chan', 0))} 0 -1:U 0 -1 ''"
        for tp in taps
    )
    lines.append(f"{indent}>")
    return (eol.join(lines) + eol).encode("utf-8")


def _build_wav_item_block(
    wav_path: str, pos_s: float, length_s: float, iid: int, *, indent: str = "    ", eol: str = "\n"
) -> bytes:
    ig, tkg = new_guid(), new_guid()
    lines = [
        f"{indent}<ITEM",
        f"{indent}  POSITION {pos_s:.6f}",
        f"{indent}  SNAPOFFS 0",
        f"{indent}  LENGTH {length_s:.6f}",
        f"{indent}  LOOP 0",
        f"{indent}  ALLTAKES 0",
        f"{indent}  FADEIN 1 0 0 1 0 0 0",
        f"{indent}  FADEOUT 1 0 0 1 0 0 0",
        f"{indent}  MUTE 0 0",
        f"{indent}  SEL 0",
        f"{indent}  IGUID {ig}",
        f"{indent}  IID {iid}",
        f'{indent}  NAME "{Path(wav_path).name}"',
        f"{indent}  VOLPAN 1 0 1 -1",
        f"{indent}  SOFFS 0 0",
        f"{indent}  PLAYRATE 1 1 0 -1 0 0.0025",
        f"{indent}  CHANMODE 0",
        f"{indent}  GUID {tkg}",
        f"{indent}  <SOURCE WAVE",
        f'{indent}    FILE "{wav_path}"',
        f"{indent}  >",
        f"{indent}>",
    ]
    return (eol.join(lines) + eol).encode("utf-8")


def build_stem_track_block(
    stem_id: str,
    wav_path: str,
    pos_s: float,
    length_s: float,
    isbus: tuple[int, int],
    mainsend: int,
    iid: int,
    *,
    eol: str = "\n",
) -> bytes:
    """Build a `<TRACK>` block holding a single frozen stem WAV item."""
    tg = new_guid()
    hdr = [
        f"  <TRACK {tg}",
        f'    NAME "[FROZEN] {stem_id}"',
        "    VOLPAN 1 0 -1 -1 1",
        "    MUTESOLO 0 0 0",
        "    IPHASE 0",
        f"    ISBUS {isbus[0]} {isbus[1]}",
        "    SEL 0",
        "    NCHAN 2",
        "    FX 1",
        f"    TRACKID {tg}",
        f"    MAINSEND {int(mainsend)} 0",
    ]
    return (
        (eol.join(hdr) + eol).encode("utf-8")
        + _build_wav_item_block(wav_path, pos_s, length_s, iid, eol=eol)
        + f"  >{eol}".encode()
    )


def _group_fx_envs(envs: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    out: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for e in envs:
        if e.get("fx_id") is not None:
            out[int(e["fx_id"])].append(e)
    return out


def _is_op_baked_in_hygiene(
    op: Mapping[str, Any], baked_ops: Sequence[Mapping[str, Any]]
) -> tuple[bool, str | None]:
    t, kind = op.get("track"), op.get("op")
    for bo in baked_ops:
        if bo.get("track") != t or kind != bo.get("op"):
            continue
        if kind == "set_track_vol":
            if abs(float(op.get("vol_db", 0.0)) - float(bo.get("vol_db", 0.0))) < 0.02:
                return True, None
            return (
                False,
                f"Recipe sets T{t} vol={op.get('vol_db')} dB != baked {bo.get('vol_db')} dB",
            )
        if kind == "set_fx_bypass" and op.get("fx") == bo.get("fx"):
            if bool(op.get("bypassed")) == bool(bo.get("bypassed")):
                return True, None
            return (
                False,
                f"Recipe sets T{t} {op.get('fx')} bypassed={op.get('bypassed')} != baked {bo.get('bypassed')}",
            )
    return False, None


def _rewrite_live_track(
    track_bytes: bytes,
    new_isbus: tuple[int, int],
    orig_to_new: Mapping[int, int],
    drop_fx: set[int],
    extra_sc: Sequence[tuple[int, int]],
    *,
    strip_items: bool = True,
) -> bytes:
    cleaned = strip_fx_slots_from_block(track_bytes, drop_fx)
    min_nc = max([2] + [dc + 2 for _, dc in extra_sc])
    lines, out, i = cleaned.splitlines(keepends=True), [], 0
    while i < len(lines):
        ln = lines[i]
        st = ln.lstrip(b" \t")
        if strip_items and st.startswith(b"<ITEM"):
            depth, i = 1, i + 1
            while i < len(lines) and depth > 0:
                s = lines[i].strip()
                depth += 1 if s.startswith(b"<") else (-1 if s == b">" else 0)
                i += 1
            continue
        ind, eol = ln[: len(ln) - len(st)], (b"\r\n" if ln.endswith(b"\r\n") else b"\n")
        if st.startswith(b"ISBUS "):
            out.append(ind + f"ISBUS {new_isbus[0]} {new_isbus[1]}".encode("ascii") + eol)
        elif st.startswith(b"NCHAN "):
            toks = st.decode("ascii", errors="ignore").split()
            out.append(
                ind
                + f"NCHAN {max(int(toks[1]) if len(toks) >= 2 and toks[1].isdigit() else 2, min_nc)}".encode(
                    "ascii"
                )
                + eol
            )
        elif st.startswith(b"AUXRECV "):
            toks = split_rpp_tokens(st.decode("utf-8", errors="replace"))
            if (
                len(toks) >= 2
                and toks[1].lstrip("-").isdigit()
                and (int(toks[1]) + 1) in orig_to_new
            ):
                toks[1] = str(orig_to_new[int(toks[1]) + 1] - 1)
                out.append(ind + " ".join(toks).encode("utf-8") + eol)
        else:
            out.append(ln)
        i += 1
    res = b"".join(out)
    if extra_sc:
        cp = res.rfind(b">")
        res = (
            res[:cp]
            + "".join(
                f"    AUXRECV {sn - 1} 0 1 0 0 0 0 0 {dc} -1:U 0 -1 ''\n" for sn, dc in extra_sc
            ).encode("utf-8")
            + res[cp:]
        )
    return res


def _compute_isbus_flags(entries: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    n = len(entries)
    return [
        (1, 1)
        if (dn := int(entries[i + 1]["depth"]) if i + 1 < n else 0)
        > (dc := int(entries[i]["depth"]))
        else ((2, dn - dc) if dn < dc else (0, 0))
        for i in range(n)
    ]


def _remap_recipe_ops(
    raw_recipe: Mapping[str, Any],
    orig_to_new: Mapping[int, int],
    parent_map: Mapping[int, int],
    hygiene: Sequence[Mapping[str, Any]],
    post_fx_strip: set[int],
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    new_ops, skipped, promoted = [], 0, []
    for op in raw_recipe.get("ops", []):
        is_baked, mismatch = _is_op_baked_in_hygiene(op, hygiene)
        if mismatch:
            raise HygieneMismatchError(mismatch)
        if is_baked:
            skipped += 1
            continue
        oc, t_old = dict(op), op.get("track")
        if isinstance(t_old, int):
            if t_old not in orig_to_new:
                if (
                    str(oc.get("op")) == "insert_jsfx"
                    and str(oc.get("js_path", "")).lower() == "utility/volume"
                    and oc.get("wet_range")
                ):
                    anc = parent_map.get(t_old, 0)
                    while anc and anc not in orig_to_new:
                        anc = parent_map.get(anc, 0)
                    if not (anc and anc in orig_to_new):
                        continue
                    oc["track"] = orig_to_new[anc]
                    promoted.append(
                        {
                            "orig_track": t_old,
                            "host_orig_track": anc,
                            "op": oc.get("custom_name") or oc.get("op"),
                        }
                    )
                else:
                    continue
            else:
                oc["track"] = orig_to_new[t_old]
        if isinstance(oc.get("src_track"), int):
            if oc["src_track"] not in orig_to_new:
                raise ValueError(
                    f"Recipe send references frozen/removed src_track T{oc['src_track']}: {op}"
                )
            oc["src_track"] = orig_to_new[oc["src_track"]]
        if oc.get("op") == "set_fx_bypass" and t_old in post_fx_strip:
            skipped += 1
            continue
        new_ops.append(oc)
    return new_ops, skipped, promoted


__all__ = [
    "_build_wav_item_block",
    "_compute_isbus_flags",
    "_group_fx_envs",
    "_remap_recipe_ops",
    "_rewrite_live_track",
    "build_stem_track_block",
    "build_tap_track_block",
    "strip_fx_matching",
    "strip_fx_slots_from_block",
]
