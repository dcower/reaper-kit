# `reaper-kit`

Standalone, zero-PyTorch Python SDK for inspecting, linting, patching, splicing, freezing, and headlessly rendering REAPER (`.rpp`) projects.

Part of the open-source audio tooling ecosystem alongside [`dcower/mix-alchemist`](https://github.com/dcower/mix-alchemist) and [`dcower/dsp-graph`](https://github.com/dcower/dsp-graph).

## Highlights

- **Pure-stdlib `.rpp` core (`reaper_kit.rpp`)**: Streaming SQLite byte-offset indexing for large projects, lossless non-destructive patching, timeline/MIDI splicing, policy-driven recipe linting, Cockos/JSFX decoders, and bloat audits with **zero third-party dependencies**.
- **Headless stem-graph renderer (`reaper_kit.render`)**: ReaEQ SOS cascade, ReaComp (optional `numba` JIT with pure-NumPy fallback), REAPER envelopes, `ysfx` JSFX host, section-major parallel `Renderer`, and `MasterSession`.
- **Pre-bus stem freezing (`reaper_kit.stems`)**: Song-agnostic DAG min-cut freeze planner (`AutoDagPartitionStrategy`), content-addressed SHA-256 staleness tracking, and multi-bus loudness/width/punch metering.
- **Zero PyTorch, zero GPL dependencies**: Core SDK uses MIT-licensed Python code and optional Apache-2.0 `jpcima/ysfx` native bridge source.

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
reaper-kit inspect album session.rpp
reaper-kit lint recipe.json --rpp session.rpp --strict
reaper-kit patch session.rpp session_out.rpp --recipe recipe.json --dry-run
reaper-kit slim session.rpp session_slim.rpp --song "Track 01"
reaper-kit freeze plan session.rpp --out freeze_plan.json
reaper-kit render frozen_mix.rpp --start 0 --dur 5 --out preview.wav
```

## Architecture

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
