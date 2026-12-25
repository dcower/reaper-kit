<p align="center">
  <img src="docs/assets/banner.svg" alt="reaper-kit" width="760">
</p>

<p align="center">
  <a href="https://github.com/dcower/reaper-kit/actions/workflows/ci.yml"><img src="https://github.com/dcower/reaper-kit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3b7be0" alt="Python 3.10–3.12"></a>
  <a href="#dependency-tier-matrix"><img src="https://img.shields.io/badge/core-pure--stdlib-34a886" alt="Pure-Stdlib Core"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-eab93c" alt="MIT License"></a>
</p>

Standalone Python library and CLI for inspecting, linting, patching, splicing, freezing, and headlessly rendering REAPER (`.rpp`) projects.

## Ecosystem

| Repository | Role |
|---|---|
| [`dcower/mix-alchemist`](https://github.com/dcower/mix-alchemist) | Multitrack mixing and mastering engine (re-exports `reaper-kit` at `mix_alchemist.reaper`) |
| [`dcower/dsp-graph`](https://github.com/dcower/dsp-graph) | Audio DSP graph compiler emitting real-time REAPER JSFX plugins |
| [`dcower/reaper-kit`](https://github.com/dcower/reaper-kit) | Pure-Python `.rpp` SDK, pre-bus stem freeze planner, and headless renderer *(this repo)* |
| [`dcower/mix-alchemist-site`](https://github.com/dcower/mix-alchemist-site) | Interactive browser A/B showcase and explainer |

## Highlights

- **Pure-stdlib `.rpp` core (`reaper_kit.rpp`)**: Streaming SQLite byte-offset indexing for large projects, lossless non-destructive patching, timeline/MIDI splicing, policy-driven recipe linting, Cockos/JSFX decoders, and bloat audits with **zero third-party dependencies**.
- **Headless stem-graph renderer (`reaper_kit.render`)**: ReaEQ SOS cascade, ReaComp (optional `numba` JIT with pure-NumPy fallback), REAPER envelopes, `ysfx` JSFX host, section-major parallel `Renderer`, and `MasterSession`.
- **Pre-bus stem freezing (`reaper_kit.stems`)**: Song-agnostic DAG min-cut freeze planner (`AutoDagPartitionStrategy`), content-addressed SHA-256 staleness tracking, and multi-bus loudness/width/punch metering.
- **Permissive licensing**: Core library uses MIT-licensed Python code and optional Apache-2.0 `jpcima/ysfx` native bridge source.

## Dependency-Tier Matrix

| Install Target | Subpackages | Dependencies | Capabilities |
|---|---|---|---|
| `reaper-kit` | `config`, `rpp`, `cli` | **Pure stdlib** (`dependencies = []`) | Streaming SQLite `.rpp` indexing, lossless patching, splicing, recipe linting, bloat/routing/FX audits |
| `reaper-kit[render]` | `render` | `numpy`, `scipy`, `soundfile` *(opt. `ysfx` bridge)* | Headless DSP graph rendering (`Renderer`, `MasterSession`), ReaEQ/ReaComp, REAPER envelopes, JSFX hosting |
| `reaper-kit[stems]` | `stems` | `numpy`, `scipy`, `soundfile`, `pyloudnorm` | `AutoDagPartitionStrategy` DAG min-cut freeze planning, SHA-256 staleness manifest, bus metering |
| `reaper-kit[numba]` | `render` *(accel)* | `numba` | JIT acceleration for ReaComp dynamics processing |
| `reaper-kit[dev]` | — | `pytest`, `ruff`, `mypy` | Test suite, linting, and type checking |

## Installation

```bash
# Pure-stdlib .rpp core only
pip install -e .

# With headless renderer and stem freeze/metering tools
pip install -e ".[render,stems]"

# Optional Numba acceleration for ReaComp
pip install -e ".[render,stems,numba]"

# Development & test suite
pip install -e ".[render,stems,dev]"
```

## Quickstart

Run the self-contained synthetic example (creates a temporary `.rpp` and 4 WAV stems):

```bash
python examples/quickstart.py
```

### 5-Line Python API

```python
from reaper_kit import ProtectionPolicy, RppIndex, apply_patch_recipe, lint_recipe
from reaper_kit.render import Graph, Renderer

with RppIndex("session.rpp") as idx:
    print(idx.get_regions(songs_only=True))

report = lint_recipe(recipe, src_rpp="session.rpp", policy=ProtectionPolicy(protect_automated_fx=True))
assert report["passed"], report["errors"]
apply_patch_recipe("session.rpp", "session_out.rpp", recipe)
```

## CLI (`reaper-kit`)

```bash
# Inspect album overview, songs, routing, FX, MIDI, and bloat
reaper-kit inspect album session.rpp

# Diff two .rpp snapshots (tracks, FX chains, parameters, sends)
reaper-kit inspect diff session_v1.rpp session_v2.rpp

# Lint a JSON patch recipe against protection policy & blast-radius rules
reaper-kit lint recipe.json --rpp session.rpp --strict

# Apply a patch recipe non-destructively (dry-run preview first)
reaper-kit patch session.rpp session_out.rpp --recipe recipe.json --dry-run

# Build a track-index-preserving slim clone for a single song
reaper-kit slim session.rpp session_slim.rpp --song "Track 01"

# Plan pre-bus stem freezing and headlessly render a window
reaper-kit freeze plan session.rpp --out freeze_plan.json
reaper-kit render frozen_mix.rpp --start 0 --dur 5 --out preview.wav
```

<details>
<summary>All <code>reaper-kit inspect</code> subcommands</summary>

| Subcommand | Description |
|---|---|
| `inspect album <rpp>` | Full album overview (regions, duration, track counts) |
| `inspect diff <old_rpp> <new_rpp>` | Diff two `.rpp` snapshots |
| `inspect song <rpp> <song>` | Single-song track, item, and region summary |
| `inspect routing <rpp> [song]` | Send/receive graph and bus topology |
| `inspect audit <rpp> [song]` | Mix hygiene and configuration audit |
| `inspect bloat <rpp> [song]` | Byte-budget and media directory bloat audit (`--no-media-scan`) |
| `inspect automation <rpp> <song>` | Track and FX envelope inventory |
| `inspect eq-stack <rpp> <song> [track]` | Stacked EQ band summary across signal path |
| `inspect gain-stage <rpp> <song> [track]` | Fader, trim, and clip-gain staging table |
| `inspect arrangement <rpp> <song>` | Role-based arrangement heatmap (`--step 15.0`) |
| `inspect fx <rpp> [song]` | Deep FX decoder inspection (`--track`, `--plugin`) |
| `inspect matrix <rpp>` | Cross-song shared-bus safety matrix (`--blast`) |
| `inspect midi-cc <rpp> [song]` | MIDI CC lane summary |
| `inspect midi-drums <rpp> <song>` | MIDI drum note and velocity breakdown |
| `inspect stretch <rpp> [song]` | Playrate and stretch-marker audit (`--min-ratio 1.5`) |
| `inspect stereo <rpp> [song]` | Panning and stereo width configuration |
| `inspect meter <rpp> [song]` | Track and master metering setup |
| `inspect stem-plan <rpp> <song>` | Candidate stem export grouping |

</details>

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="reaper-kit Architecture" width="100%">
</p>

<p align="center">
  <sub><strong>Figure 1.</strong> End-to-end <code>reaper-kit</code> systems architecture: (1) zero-dependency pure-stdlib <code>.rpp</code> streaming SQLite byte-offset indexing, policy-guarded lossless patching, chunk codecs, and 18 CLI inspectors; (2) song-agnostic DAG min-cut stem freezing with SHA-256 staleness tracking and multi-bus metering; and (3) level-wave parallel headless rendering with prefix/premaster LRU caching, ReaEQ/ReaComp/envelope DSP, optional C++ <code>ysfx_bridge</code> JSFX hosting, and <code>MasterSession</code> fast-path sweeps.</sub>
</p>

| Subpackage | Dependencies | Purpose |
|---|---|---|
| `reaper_kit.config` | stdlib | `ProtectionPolicy`, `PluginRegistry`, `JsfxSearchPath`, `ChunkCodecRegistry` |
| `reaper_kit.rpp` | stdlib | Streaming SQLite indexer, lossless patcher, linter, splicer, analyzers, decoders |
| `reaper_kit.render` | `numpy`, `scipy`, `soundfile` *(opt. `numba`, `ysfx`)* | Headless DSP graph, `Renderer`, `MasterSession` |
| `reaper_kit.stems` | `numpy`, `scipy`, `soundfile`, `pyloudnorm` | `AutoDagPartitionStrategy`, SHA-256 freeze manifest, bus meter |
| `reaper_kit.cli` | stdlib *(lazy `render`/`stems`)* | `reaper-kit` command-line entrypoint |

## Building the Optional Native `ysfx` Bridge

`src/reaper_kit/render/native/` ships source only (`ysfx_bridge.cpp` + `build.sh`). To compile the optional in-process JSFX engine using upstream Apache-2.0 `jpcima/ysfx`:

```bash
bash src/reaper_kit/render/native/build.sh
```

This produces `libysfx_bridge.dylib` (macOS) or `libysfx_bridge.so` (Linux). Set `REAPER_KIT_YSFX_LIB` to load a bridge from a custom path.

## Testing

```bash
pytest -q tests/
python tests/test_boundary_invariants.py
python examples/quickstart.py
```

## License

MIT License (optional upstream `jpcima/ysfx` native bridge is Apache-2.0).
