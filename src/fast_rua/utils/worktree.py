"""Fail-closed import isolation for Fast-RUA worktrees."""

from __future__ import annotations

import os
from pathlib import Path

import fast_rua
import rua_harness


def assert_worktree_imports() -> dict[str, str]:
    """Fail unless both source packages come from the configured worktree."""
    configured = os.environ.get("FAST_RUA_ROOT")
    if not configured:
        raise RuntimeError("FAST_RUA_ROOT is required for worktree import isolation")
    root = Path(configured).resolve()
    fast_root = (root / "src").resolve()
    harness_root = (root / "harness/src").resolve()
    for source_root in (fast_root, harness_root):
        if not source_root.is_dir() or source_root.is_symlink():
            raise RuntimeError(f"Worktree source must be a real directory: {source_root}")

    fast_module = Path(fast_rua.__file__).resolve()
    harness_module = Path(rua_harness.__file__).resolve()
    if not fast_module.is_relative_to(fast_root):
        raise RuntimeError(f"fast_rua imported from {fast_module}, expected {fast_root}")
    if not harness_module.is_relative_to(harness_root):
        raise RuntimeError(f"rua_harness imported from {harness_module}, expected {harness_root}")
    return {"fast_rua": str(fast_module), "rua_harness": str(harness_module)}
