# shellcheck shell=bash
# Source from every worktree entry point before importing Fast-RUA or RuaHarness.
set -euo pipefail

WORKTREE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
if [[ -n "${FAST_RUA_ROOT:-}" ]]; then
  _caller_root=$(readlink -f "$FAST_RUA_ROOT")
  [[ "$_caller_root" == "$WORKTREE_ROOT" ]] || {
    echo "FAST_RUA_ROOT=$FAST_RUA_ROOT is outside $WORKTREE_ROOT" >&2
    exit 1
  }
fi
if [[ -n "${RUA_HARNESS_ROOT:-}" ]]; then
  _caller_harness=$(readlink -f "$RUA_HARNESS_ROOT")
  [[ "$_caller_harness" == "$WORKTREE_ROOT/harness" ]] || {
    echo "RUA_HARNESS_ROOT=$RUA_HARNESS_ROOT is outside $WORKTREE_ROOT/harness" >&2
    exit 1
  }
fi
for _source_dir in "$WORKTREE_ROOT/src" "$WORKTREE_ROOT/harness/src"; do
  [[ -d "$_source_dir" && ! -L "$_source_dir" ]] || {
    echo "Worktree source must be a real directory: $_source_dir" >&2
    exit 1
  }
done

export FAST_RUA_ROOT=$WORKTREE_ROOT
export RUA_HARNESS_ROOT=$WORKTREE_ROOT/harness
_WORKTREE_PYTHONPATH="$WORKTREE_ROOT/src/fast_rua/utils/sitecustomize:$WORKTREE_ROOT/src:$WORKTREE_ROOT/harness/src:$WORKTREE_ROOT:$WORKTREE_ROOT/3rdparty/verl/src"
case "${PYTHONPATH:-}" in
  "$_WORKTREE_PYTHONPATH"|"$_WORKTREE_PYTHONPATH":*) ;;
  *) export PYTHONPATH="$_WORKTREE_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
"${PYTHON_BIN:-python3}" -c 'from fast_rua.utils.worktree import assert_worktree_imports; assert_worktree_imports()'
