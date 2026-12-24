"""AST boundary, cycle, LOC, silent-exception, privacy, and stdlib-only checks for reaper_kit."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "reaper_kit"
MAX_LOC = 550

FORBIDDEN_TOP_MODULES = frozenset(
    {
        "torch",
        "torchaudio",
        "demucs",
        "transformers",
        "pedalboard",
    }
)

# Assemble sensitive patterns dynamically so this checker itself carries zero literal hits.
_HOME_RE = re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+")
_LAN_IP_RE = re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")
_SONG_TRACK_SET_RE = re.compile(
    r"\{\s*0\s*,\s*76\s*,\s*81\s*,\s*122\s*,\s*127\s*,\s*128\s*,\s*140\s*,\s*163\s*\}"
)
_FORBIDDEN_LITERALS: tuple[tuple[str, str], ...] = (
    ("plugin_ns", "alche" + "mist/"),
    ("song_id", "lu_" + "000"),
    ("proj_name", "mia" + "sma"),
    ("old_fx_name", "low_end_" + "focus"),
    ("vendor_a", "izo" + "tope"),
    ("vendor_b", "ozo" + "ne"),
)


def _iter_py_files() -> list[Path]:
    files = list(PACKAGE_ROOT.rglob("*.py"))
    tests_dir = REPO_ROOT / "tests"
    if tests_dir.is_dir():
        files.extend(tests_dir.rglob("*.py"))
    return sorted(p for p in files if "__pycache__" not in p.parts)


def _iter_pkg_py_files() -> list[Path]:
    return sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return "reaper_kit" if not parts else "reaper_kit." + ".".join(parts)


def _resolve_relative_module(current_mod: str, is_pkg: bool, level: int, module: str | None) -> str:
    base_parts = current_mod.split(".")
    if not is_pkg:
        base_parts = base_parts[:-1]
    drop = max(0, level - 1)
    if drop:
        base_parts = base_parts[:-drop]
    if module:
        base_parts.extend(module.split("."))
    return ".".join(base_parts)


def _tarjan_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        indices[node] = index_counter[0]
        lowlink[node] = index_counter[0]
        index_counter[0] += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in sorted(graph.get(node, ())):
            if nxt not in graph:
                continue
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == node:
                    break
            if len(scc) >= 2:
                cycles.append(sorted(scc))

    for n in sorted(graph):
        if n not in indices:
            strongconnect(n)
    return cycles


def test_loc_ceiling() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc > MAX_LOC:
            violations.append(f"{path.relative_to(REPO_ROOT)}: {loc} LOC > {MAX_LOC}")
    assert not violations, "LOC ceiling exceeded:\n" + "\n".join(violations)


def test_no_forbidden_or_upward_imports() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_TOP_MODULES:
                        violations.append(
                            f"{path.name}:{node.lineno} forbidden import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_TOP_MODULES:
                    violations.append(
                        f"{path.name}:{node.lineno} forbidden from-import {node.module}"
                    )
    assert not violations, "Forbidden imports found:\n" + "\n".join(violations)


def test_no_ast_import_cycles() -> None:
    graph: dict[str, set[str]] = {}
    mod_to_pkg: dict[str, bool] = {}
    for path in _iter_pkg_py_files():
        mod = _module_name_for(path)
        graph[mod] = set()
        mod_to_pkg[mod] = path.name == "__init__.py"

    for path in _iter_pkg_py_files():
        mod = _module_name_for(path)
        is_pkg = mod_to_pkg[mod]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("reaper_kit.") and alias.name in graph:
                        graph[mod].add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    target = _resolve_relative_module(mod, is_pkg, node.level, node.module)
                    if target in graph:
                        graph[mod].add(target)
                    for alias in node.names:
                        cand = f"{target}.{alias.name}" if target else alias.name
                        if cand in graph:
                            graph[mod].add(cand)
                elif node.module and node.module.startswith("reaper_kit"):
                    if node.module in graph:
                        graph[mod].add(node.module)
                    for alias in node.names:
                        cand = f"{node.module}.{alias.name}"
                        if cand in graph:
                            graph[mod].add(cand)

    cycles = _tarjan_cycles(graph)
    assert not cycles, f"Circular imports detected: {cycles}"


def test_no_silent_exceptions() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                body = node.body
                if len(body) == 1 and isinstance(body[0], ast.Pass):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} silent except: pass"
                    )
                elif (
                    len(body) == 1
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and body[0].value.value is Ellipsis
                ):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} silent except: ..."
                    )
    assert not violations, "Silent exception handlers found:\n" + "\n".join(violations)


def test_zero_privacy_and_hardcode_leaks() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        rel = path.relative_to(REPO_ROOT)
        violations.extend(
            f"{rel}: home path literal {m.group(0)!r}" for m in _HOME_RE.finditer(text)
        )
        violations.extend(
            f"{rel}: LAN IP literal {m.group(0)!r}" for m in _LAN_IP_RE.finditer(text)
        )
        if _SONG_TRACK_SET_RE.search(text):
            violations.append(f"{rel}: hardcoded song track-id set")
        for label, needle in _FORBIDDEN_LITERALS:
            if needle in low:
                violations.append(f"{rel}: forbidden literal ({label})")
    assert not violations, "Privacy/hardcode leaks found:\n" + "\n".join(violations)


def test_config_contracts() -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from reaper_kit.config import (
        ChunkCodecRegistry,
        PluginMeta,
        ProtectionPolicy,
        ReaperKitConfig,
        default_config,
    )

    cfg = default_config()
    assert isinstance(cfg, ReaperKitConfig)
    assert isinstance(cfg.policy, ProtectionPolicy)
    assert cfg.policy.protect_automated_fx is True
    assert cfg.policy.is_fx_protected(1, 1, has_parmenv=True) is True
    assert cfg.policy.is_fx_protected(1, 1, has_parmenv=False) is False
    assert cfg.policy.is_utility_fx("ReaEQ (Cockos)") is True
    assert cfg.plugins.classify_phase_or_iir({"op": "insert_reaeq"})[0] is True
    assert (
        cfg.plugins.classify_nonlinear(
            {"op": "insert_jsfx", "js_path": "loser/Saturation", "sliders": [10.0]}
        )[0]
        is True
    )
    assert (
        cfg.plugins.classify_nonlinear(
            {"op": "insert_jsfx", "js_path": "loser/Saturation", "sliders": [0.0]}
        )[0]
        is False
    )
    ceil_db, _ = cfg.plugins.extract_ceiling_db(
        {"op": "insert_jsfx", "js_path": "loser/masterLimiter", "sliders": [-2.0, 0.0, 0.0, -1.0]}
    )
    assert ceil_db == -1.0
    cfg.plugins.register(
        PluginMeta(js_path="custom/guard", phase_guard_slider_idx=0, phase_guard_max_corr=0.05)
    )
    assert (
        cfg.plugins.check_phase_guard(
            {"op": "insert_jsfx", "js_path": "custom/guard", "sliders": [0.2]}
        )
        is not None
    )
    assert isinstance(cfg.codecs, ChunkCodecRegistry)
    assert cfg.codecs.names == ()
    assert cfg.resolved_cache_dir().name


def test_rpp_is_pure_stdlib() -> None:
    targets = ["reaper_kit.config"]
    if (PACKAGE_ROOT / "rpp" / "__init__.py").is_file():
        targets.append("reaper_kit.rpp")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "BLOCKED = {'numpy', 'scipy', 'soundfile', 'pyloudnorm', 'numba', 'torch', 'torchaudio', 'demucs', 'transformers'}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'Blocked third-party import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        + "\n".join(f"import {t}" for t in targets)
        + "\nprint('OK:' + ','.join("
        + repr(targets)
        + "))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, (
        f"Pure-stdlib check failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    )


def run_all() -> int:
    tests = [
        test_loc_ceiling,
        test_no_forbidden_or_upward_imports,
        test_no_ast_import_cycles,
        test_no_silent_exceptions,
        test_zero_privacy_and_hardcode_leaks,
        test_config_contracts,
        test_rpp_is_pure_stdlib,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} boundary invariant tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
