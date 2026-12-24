"""Standalone `reaper-kit` CLI (pure-stdlib for inspect/lint/patch/slim/splice; lazy stems/render)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import PluginRegistry
from .rpp import (
    AuditionRegion,
    BlastRadiusError,
    RppIndex,
    SpliceSegment,
    analyze_album,
    analyze_album_matrix,
    analyze_arrangement,
    analyze_automation,
    analyze_bloat,
    analyze_eq_stack,
    analyze_gain_staging,
    analyze_meter,
    analyze_midi_cc,
    analyze_midi_drums,
    analyze_routing,
    analyze_song,
    analyze_stereo,
    analyze_stretch,
    apply_patch_recipe,
    audit_song,
    build_slim_clone,
    build_spliced_rpp,
    diff_projects,
    generate_stem_plan,
    inspect_fx,
    lint_recipe_file,
)


def _emit(data: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
        return
    if isinstance(data, dict):
        for k, v in data.items():
            print(f"{k}: ({len(v)} items)" if isinstance(v, (dict, list)) else f"{k}: {v}")
    else:
        print(data)


def _parse_remaps(items: Sequence[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--remap expects OLD=NEW, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _build_registry(jsfx_dirs: Sequence[str] | None) -> PluginRegistry | None:
    if not jsfx_dirs:
        return None
    reg = PluginRegistry.default()
    for d in jsfx_dirs:
        reg.add_search_dir(Path(d).expanduser())
    return reg


def _cmd_inspect(args: argparse.Namespace) -> int:
    sub = args.inspect_cmd
    if sub == "diff":
        with (
            RppIndex(args.old_rpp, rebuild=args.rebuild) as a,
            RppIndex(args.new_rpp, rebuild=args.rebuild) as b,
        ):
            _emit(diff_projects(a, b), as_json=args.json)
        return 0
    with RppIndex(args.rpp, rebuild=args.rebuild) as idx:
        if sub == "album":
            res = analyze_album(idx)
            if not args.json:
                print(
                    f"=== {Path(res['rpp_path']).name} ({res['rpp_size_mb']} MB, "
                    f"{res['total_songs']} songs, {res['unmuted_tracks']}/{res['total_tracks']} tracks) ==="
                )
                for s in res["songs"]:
                    print(
                        f"  R{s['region_num']:<3d} {s['name']:<24s} "
                        f"{s['duration_mmss']:>7s}  stage={s['stage']}"
                    )
                return 0
        else:
            dispatch_idx = {
                "song": lambda: analyze_song(idx, args.song),
                "routing": lambda: analyze_routing(idx, args.song),
                "audit": lambda: audit_song(idx, args.song),
                "bloat": lambda: analyze_bloat(
                    idx, song_query=args.song, scan_media_dir=not args.no_media_scan
                ),
                "automation": lambda: analyze_automation(idx, args.song),
                "eq-stack": lambda: analyze_eq_stack(idx, args.song, args.track),
                "gain-stage": lambda: analyze_gain_staging(idx, args.song, args.track),
                "arrangement": lambda: analyze_arrangement(idx, args.song, step_s=args.step),
                "fx": lambda: inspect_fx(
                    idx,
                    song_query=args.song,
                    track_query=args.track,
                    plugin_filter=args.plugin,
                ),
                "matrix": lambda: analyze_album_matrix(idx, blast_track=args.blast),
                "midi-cc": lambda: analyze_midi_cc(idx, song_query=args.song),
                "midi-drums": lambda: analyze_midi_drums(idx, args.song),
                "stretch": lambda: analyze_stretch(
                    idx, song_query=args.song, min_ratio=args.min_ratio
                ),
                "stereo": lambda: analyze_stereo(idx, song_query=args.song),
                "meter": lambda: analyze_meter(idx, song_query=args.song),
                "stem-plan": lambda: generate_stem_plan(idx, args.song),
            }
            if sub not in dispatch_idx:
                raise ValueError(f"Unknown inspect subcommand: {sub}")
            res = dispatch_idx[sub]()
    _emit(res, as_json=args.json)
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    report = lint_recipe_file(
        args.recipe,
        src_rpp=args.rpp,
        boundaries_json=args.boundaries,
        strict_budget=args.strict,
        plugins=_build_registry(args.jsfx_dir),
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report.get("passed") else "FAIL"
        n_err = len(report.get("errors", []))
        n_warn = len(report.get("warnings", []))
        print(f"LINT {status} | errors={n_err} warnings={n_warn}")
        for e in report.get("errors", []):
            print(f"  [ERROR] {e}")
        for w in report.get("warnings", []):
            print(f"  [WARN]  {w}")
    return 0 if report.get("passed") else 1


def _cmd_patch(args: argparse.Namespace) -> int:
    recipe = json.loads(Path(args.recipe).expanduser().read_text(encoding="utf-8"))
    try:
        res = apply_patch_recipe(
            args.rpp,
            args.out_rpp,
            recipe,
            allow_shared=args.allow_shared,
            dry_run=args.dry_run,
            plugins=_build_registry(args.jsfx_dir),
        )
    except BlastRadiusError as exc:
        print(f"ERROR (Blast-Radius Guard): {exc}", file=sys.stderr)
        return 2
    _emit(res, as_json=args.json)
    return 0


def _cmd_slim(args: argparse.Namespace) -> int:
    res = build_slim_clone(
        args.rpp,
        args.out_rpp,
        song_query=args.song,
        strip_inactive_fx=not args.keep_inactive_fx,
        strip_out_of_range_items=not args.keep_all_items,
        remap_media=_parse_remaps(args.remap),
        dry_run=args.dry_run,
    )
    _emit(res, as_json=args.json)
    return 0


def _cmd_splice(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.spec).expanduser().read_text(encoding="utf-8"))
    regions_raw = raw["regions"] if isinstance(raw, dict) else raw
    regions = [
        AuditionRegion(
            region_id=str(r["region_id"]),
            region_name=str(r["region_name"]),
            region_num=int(r["region_num"]),
            dst_start=float(r["dst_start"]),
            dst_end=float(r["dst_end"]),
            segments=[SpliceSegment(**s) for s in r.get("segments", [])],
            tail_ms=int(r.get("tail_ms", 2000)),
            meta=dict(r.get("meta", {})),
        )
        for r in regions_raw
    ]
    res = build_spliced_rpp(
        args.src_rpp,
        args.dst_rpp,
        regions,
        neutral_anchor_t=args.anchor_t,
        bpm=args.bpm,
    )
    _emit(res, as_json=args.json)
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    from .stems import (
        AutoDagPartitionStrategy,
        build_freeze_rpp,
        build_frozen_mix_rpp,
        check_freeze_status,
        format_status_table,
        record_freeze_manifest,
    )

    reg = _build_registry(args.jsfx_dir)
    sub = args.freeze_cmd
    if sub == "plan":
        payload = (
            AutoDagPartitionStrategy(plugins=reg)
            .plan(args.rpp, start_s=args.start, end_s=args.end, song_query=args.song)
            .to_dict()
        )
        if args.out:
            out_p = Path(args.out).expanduser()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.json or not args.out:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Wrote freeze plan ({payload['stem_count']} stems, "
                f"{payload['live_bus_count']} live buses) -> {args.out}"
            )
        return 0
    if sub == "status":
        st = check_freeze_status(
            args.rpp,
            freeze_dir=args.freeze_dir,
            song_query=args.song,
            start_s=args.start,
            end_s=args.end,
            plugins=reg,
        )
        if args.json:
            print(json.dumps({k: v for k, v in st.items() if k != "live_fingerprints"}, indent=2))
        else:
            print(format_status_table(st))
        return 0 if st["all_fresh"] else 1
    if sub == "build-rpp":
        sids = [s.strip() for s in args.stems.split(",") if s.strip()] or None
        res = build_freeze_rpp(
            args.rpp,
            args.out_rpp,
            out_dir=args.out_dir,
            song_query=args.song,
            start_s=args.start,
            end_s=args.end,
            freeze_dir=args.freeze_dir,
            only_stale=args.only_stale,
            stem_ids=sids,
            slim=args.slim,
            plugins=reg,
        )
        _emit(res, as_json=args.json)
        return 0
    if sub == "record":
        sids = [s.strip() for s in args.stems.split(",") if s.strip()] or None
        res = record_freeze_manifest(
            args.rpp,
            freeze_dir=args.freeze_dir,
            song_query=args.song,
            start_s=args.start,
            end_s=args.end,
            only_stems=sids,
            plugins=reg,
        )
        _emit(res, as_json=args.json)
        return 0
    if sub == "build-mix":
        res = build_frozen_mix_rpp(
            args.rpp,
            args.out_rpp,
            stems_dir=args.stems_dir,
            freeze_dir=args.freeze_dir,
            song_query=args.song,
            start_s=args.start,
            end_s=args.end,
            recipe_path=args.recipe,
            allow_stale=args.allow_stale,
            plugins=reg,
        )
        _emit(res, as_json=args.json)
        return 0
    raise ValueError(f"Unknown freeze subcommand: {sub}")


def _cmd_render(args: argparse.Namespace) -> int:
    import soundfile as sf

    from .render import Graph, Renderer

    reg = _build_registry(args.jsfx_dir)
    g = Graph.from_rpp(args.rpp, registry=reg)
    ren = Renderer(registry=reg, cache_mb=args.cache_mb)
    try:
        mix = ren.render(g, t0_s=args.start, dur_s=args.dur)["mix"]
    finally:
        ren.close()
    out_p = Path(args.out).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), mix, int(g.sr), subtype="FLOAT" if args.fmt == "wav32" else "PCM_24")
    _emit(
        {
            "out_wav": str(out_p),
            "sr": int(g.sr),
            "frames": len(mix),
            "dur_s": round(len(mix) / g.sr, 3),
        },
        as_json=args.json,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `reaper-kit` argparse CLI parser."""
    ap = argparse.ArgumentParser(prog="reaper-kit", description="Standalone REAPER .rpp SDK CLI")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild SQLite index cache")
    ap.add_argument(
        "--jsfx-dir",
        action="append",
        default=None,
        help="Additional JSFX search directory (repeatable)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    isub = sub.add_parser(
        "inspect", help="Inspect .rpp projects, routing, FX, MIDI, and bloat"
    ).add_subparsers(dest="inspect_cmd", required=True)
    isub.add_parser("album", help="Full album overview").add_argument("rpp")
    p_id = isub.add_parser("diff", help="Diff two .rpp snapshots")
    p_id.add_argument("old_rpp")
    p_id.add_argument("new_rpp")
    for nm, req in (
        ("song", True),
        ("routing", False),
        ("audit", False),
        ("midi-drums", True),
        ("stem-plan", True),
        ("automation", True),
        ("midi-cc", False),
        ("stereo", False),
        ("meter", False),
    ):
        p = isub.add_parser(nm, help=f"Inspect {nm}")
        p.add_argument("rpp")
        if req:
            p.add_argument("song")
        else:
            p.add_argument("song", nargs="?", default=None)
    p_bl = isub.add_parser("bloat", help="Byte-budget and media bloat audit")
    p_bl.add_argument("rpp")
    p_bl.add_argument("song", nargs="?", default=None)
    p_bl.add_argument("--no-media-scan", action="store_true")
    for nm in ("eq-stack", "gain-stage"):
        p = isub.add_parser(nm, help=f"Inspect {nm}")
        p.add_argument("rpp")
        p.add_argument("song")
        p.add_argument("track", nargs="?", default=None)
    p_arr = isub.add_parser("arrangement", help="Role-based arrangement heatmap")
    p_arr.add_argument("rpp")
    p_arr.add_argument("song")
    p_arr.add_argument("--step", type=float, default=15.0)
    p_fx = isub.add_parser("fx", help="Deep FX decoder inspection")
    p_fx.add_argument("rpp")
    p_fx.add_argument("song", nargs="?", default=None)
    p_fx.add_argument("--track", default=None)
    p_fx.add_argument("--plugin", default=None)
    p_mx = isub.add_parser("matrix", help="Cross-song shared-bus safety matrix")
    p_mx.add_argument("rpp")
    p_mx.add_argument("--blast", default=None)
    p_st = isub.add_parser("stretch", help="Playrate and stretch-marker audit")
    p_st.add_argument("rpp")
    p_st.add_argument("song", nargs="?", default=None)
    p_st.add_argument("--min-ratio", type=float, default=1.5)

    p_l = sub.add_parser("lint", help="Lint a JSON patch recipe")
    p_l.add_argument("recipe")
    p_l.add_argument("--rpp", default=None)
    p_l.add_argument("--boundaries", default=None)
    p_l.add_argument("--strict", action="store_true")

    p_p = sub.add_parser("patch", help="Apply a JSON patch recipe non-destructively")
    p_p.add_argument("rpp")
    p_p.add_argument("out_rpp")
    p_p.add_argument("--recipe", required=True)
    p_p.add_argument("--allow-shared", action="store_true")
    p_p.add_argument("--dry-run", action="store_true")

    p_sl = sub.add_parser("slim", help="Build a track-index-preserving slim .rpp clone")
    p_sl.add_argument("rpp")
    p_sl.add_argument("out_rpp")
    p_sl.add_argument("--song", default=None)
    p_sl.add_argument("--keep-inactive-fx", action="store_true")
    p_sl.add_argument("--keep-all-items", action="store_true")
    p_sl.add_argument("--remap", action="append", default=None)
    p_sl.add_argument("--dry-run", action="store_true")

    p_sp = sub.add_parser("splice", help="Build a spliced .rpp from a JSON regions spec")
    p_sp.add_argument("src_rpp")
    p_sp.add_argument("dst_rpp")
    p_sp.add_argument("--spec", required=True)
    p_sp.add_argument("--anchor-t", type=float, default=17990.0)
    p_sp.add_argument("--bpm", type=float, default=120.0)

    fsub = sub.add_parser("freeze", help="Pre-bus stem freeze workflow").add_subparsers(
        dest="freeze_cmd", required=True
    )
    for nm in ("plan", "status", "build-rpp", "record", "build-mix"):
        pf = fsub.add_parser(nm, help=f"Freeze {nm}")
        pf.add_argument("rpp")
        pf.add_argument("--song", default=None)
        pf.add_argument("--start", type=float, default=None)
        pf.add_argument("--end", type=float, default=None)
        if nm == "plan":
            pf.add_argument("--out", default=None)
        elif nm == "status":
            pf.add_argument("--freeze-dir", required=True)
        elif nm == "build-rpp":
            pf.add_argument("--out-rpp", required=True)
            pf.add_argument("--out-dir", required=True)
            pf.add_argument("--freeze-dir", default=None)
            pf.add_argument("--only-stale", action="store_true")
            pf.add_argument("--stems", default="")
            pf.add_argument("--slim", action="store_true")
        elif nm == "record":
            pf.add_argument("--freeze-dir", required=True)
            pf.add_argument("--stems", default="")
        elif nm == "build-mix":
            pf.add_argument("--out-rpp", required=True)
            pf.add_argument("--stems-dir", default=None)
            pf.add_argument("--freeze-dir", default=None)
            pf.add_argument("--recipe", default=None)
            pf.add_argument("--allow-stale", action="store_true")

    p_r = sub.add_parser("render", help="Headlessly render a frozen-stem .rpp window")
    p_r.add_argument("rpp")
    p_r.add_argument("--start", type=float, default=0.0)
    p_r.add_argument("--dur", type=float, default=15.0)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--fmt", choices=("wav24", "wav32"), default="wav24")
    p_r.add_argument("--cache-mb", type=float, default=256.0)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested `reaper-kit` subcommand."""
    args = build_parser().parse_args(argv)
    dispatch = {
        "inspect": _cmd_inspect,
        "lint": _cmd_lint,
        "patch": _cmd_patch,
        "slim": _cmd_slim,
        "splice": _cmd_splice,
        "freeze": _cmd_freeze,
        "render": _cmd_render,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
