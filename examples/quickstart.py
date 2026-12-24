"""Self-contained quickstart: synthetic .rpp + 4 stems -> index, lint, patch, headless render."""

from __future__ import annotations

import math
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from reaper_kit import ProtectionPolicy, RppIndex, apply_patch_recipe, lint_recipe
    from reaper_kit.render import Graph, Renderer
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from reaper_kit import ProtectionPolicy, RppIndex, apply_patch_recipe, lint_recipe
    from reaper_kit.render import Graph, Renderer

SR = 44100
DUR_S = 2.0


def _guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def _write_synthetic_project(work_dir: Path) -> Path:
    t = np.arange(int(SR * DUR_S), dtype=np.float32) / float(SR)
    stem_specs = [
        ("drums", 110.0, 0.25),
        ("bass", 82.41, 0.22),
        ("keys", 220.0, 0.14),
        ("lead", 329.63, 0.12),
    ]
    tracks: list[str] = []
    for i, (name, freq, amp) in enumerate(stem_specs, start=1):
        wav = work_dir / f"{name}.wav"
        mono = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
        sf.write(str(wav), np.stack([mono, mono], axis=1), SR, subtype="FLOAT")
        tg, ig, kg = _guid(), _guid(), _guid()
        tracks.append(
            f'  <TRACK {tg}\n    NAME "{name}"\n    VOLPAN 1 0 -1 -1 1\n    MUTESOLO 0 0 0\n'
            f"    IPHASE 0\n    ISBUS 0 0\n    SEL 0\n    NCHAN 2\n    FX 1\n    TRACKID {tg}\n"
            f"    MAINSEND 1 0\n    <ITEM\n      POSITION 0.0\n      LENGTH {DUR_S:.3f}\n"
            f"      LOOP 0\n      MUTE 0 0\n      IGUID {ig}\n      IID {i}\n"
            f'      NAME "{name}.wav"\n      VOLPAN 1 0 1 -1\n      GUID {kg}\n'
            f'      <SOURCE WAVE\n        FILE "{wav}"\n      >\n    >\n  >\n'
        )
    rpp = work_dir / "demo_session.rpp"
    rpp.write_text(
        f'<REAPER_PROJECT 0.1 "7.0" 1700000000\n  SAMPLERATE {SR} 1 0\n'
        f"  RENDER_RANGE 0 0.0 {DUR_S:.3f} 0 0\n"
        f'  MARKER 1 0.0 "Demo Song" 1 0 1 R\n  MARKER 1 {DUR_S:.3f} "" 1 0 1 R\n'
        + "".join(tracks)
        + ">\n",
        encoding="utf-8",
    )
    return rpp


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="reaper_kit_demo_") as td:
        work = Path(td)
        src_rpp = _write_synthetic_project(work)
        out_rpp = work / "demo_patched.rpp"
        with RppIndex(src_rpp, cache_dir=work / "cache") as idx:
            regions = idx.get_regions(songs_only=True)
            tracks = [t["name"] for t in idx.get_tracks() if t["idx"] > 0]
        recipe = {"ops": [{"op": "set_track_vol", "track": 1, "vol_db": -3.0}]}
        report = lint_recipe(
            recipe, src_rpp=src_rpp, policy=ProtectionPolicy(protect_automated_fx=True)
        )
        assert report["passed"], f"lint failed: {report['errors']}"
        apply_patch_recipe(src_rpp, out_rpp, recipe)
        g = Graph.from_rpp(out_rpp)
        ren = Renderer(cache_mb=32.0, disk_cache_dir=None)
        try:
            mix = ren.render(g, t0_s=0.0, dur_s=1.0)["mix"]
        finally:
            ren.close()
        peak_db = 20.0 * math.log10(max(float(np.max(np.abs(mix))), 1e-12))
        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(mix.astype(np.float64) ** 2))), 1e-12))
        print(f"regions={len(regions)} tracks={tracks}")
        print(f"lint=PASS errors={len(report['errors'])} warnings={len(report['warnings'])}")
        print(
            f"patched={out_rpp.name} frames={len(mix)} peak_dbfs={peak_db:.2f} rms_dbfs={rms_db:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
