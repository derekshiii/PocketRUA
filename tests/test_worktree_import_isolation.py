import os
import subprocess
import sys
from pathlib import Path

import pytest

import fast_rua
import rua_harness
from fast_rua.sim.process import SimulatorProcess
from fast_rua.utils.worktree import assert_worktree_imports

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parents[1]
PREFIX = [
    str(ROOT / "src/fast_rua/utils/sitecustomize"),
    str(ROOT / "src"),
    str(ROOT / "harness/src"),
    str(ROOT),
    str(ROOT / "3rdparty/verl/src"),
]


def test_assert_worktree_imports_passes(monkeypatch):
    monkeypatch.setenv("FAST_RUA_ROOT", str(ROOT))
    paths = assert_worktree_imports()
    assert Path(paths["fast_rua"]).is_relative_to(ROOT / "src")
    assert Path(paths["rua_harness"]).is_relative_to(ROOT / "harness/src")


def test_assert_rejects_main_fast_rua(monkeypatch):
    monkeypatch.setenv("FAST_RUA_ROOT", str(ROOT))
    monkeypatch.setattr(fast_rua, "__file__", str(MAIN / "src/fast_rua/__init__.py"))
    with pytest.raises(RuntimeError, match="fast_rua imported from"):
        assert_worktree_imports()


def test_assert_rejects_main_harness(monkeypatch):
    monkeypatch.setenv("FAST_RUA_ROOT", str(ROOT))
    monkeypatch.setattr(rua_harness, "__file__", str(MAIN / "harness/src/rua_harness/__init__.py"))
    with pytest.raises(RuntimeError, match="rua_harness imported from"):
        assert_worktree_imports()


def test_worktree_env_displaces_hostile_main_path():
    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "PYTHONPATH": f"{MAIN / 'src'}:{MAIN / 'harness/src'}",
    }
    env.pop("FAST_RUA_ROOT", None)
    env.pop("RUA_HARNESS_ROOT", None)
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; source "$1"; printf "%s\\n" "$PYTHONPATH"; "$PYTHON_BIN" -c '
         '"from fast_rua.utils.worktree import assert_worktree_imports; print(assert_worktree_imports())"',
         "_", str(ROOT / "rl/scripts/worktree_env.sh")],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = result.stdout.splitlines()
    entries = lines[0].split(os.pathsep)
    assert entries[:5] == PREFIX
    assert entries.count(str(ROOT / "src")) == 1
    assert str(ROOT / "src") in lines[1]
    assert str(ROOT / "harness/src") in lines[1]


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("FAST_RUA_ROOT", MAIN, "FAST_RUA_ROOT"),
        ("RUA_HARNESS_ROOT", MAIN / "harness", "RUA_HARNESS_ROOT"),
    ],
)
def test_worktree_env_rejects_foreign_roots(name, value, message):
    env = {**os.environ, "PYTHON_BIN": sys.executable, name: str(value)}
    result = subprocess.run(
        ["bash", "-c", 'source "$1"', "_", str(ROOT / "rl/scripts/worktree_env.sh")],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert message in result.stderr


def test_source_directories_are_real():
    assert (ROOT / "src").is_dir() and not (ROOT / "src").is_symlink()
    assert (ROOT / "harness/src").is_dir() and not (ROOT / "harness/src").is_symlink()


def test_simulator_process_prepends_isolated_sources(monkeypatch, tmp_path):
    monkeypatch.setenv("FAST_RUA_ROOT", str(ROOT))

    class DummyEnv:
        pass

    process = SimulatorProcess(
        "dummy",
        DummyEnv,
        sys.executable,
        [],
        {"PYTHONPATH": str(ROOT / "harness/src")},
        ROOT,
        tmp_path,
    )
    assert process.variables["PYTHONPATH"].split(os.pathsep)[:3] == PREFIX[:3]
    assert process.variables["PYTHONPATH"].split(os.pathsep).count(str(ROOT / "harness/src")) == 1


@pytest.mark.parametrize(
    "relative",
    [
        "src/fast_rua/trainer/main.py",
        "src/fast_rua/eval/embodied.py",
        "src/fast_rua/utils/model_merger.py",
        "src/fast_rua/rollout/worker_extension.py",
        "src/fast_rua/envs/rua_harness/env.py",
        "src/fast_rua/sim/process.py",
    ],
)
def test_execution_boundaries_call_import_assertion(relative):
    assert "assert_worktree_imports()" in (ROOT / relative).read_text()
