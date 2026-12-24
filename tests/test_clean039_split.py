"""Leakage guard for the clean 0-39 RL split."""
import json
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "src/fast_rua/envs/rua_harness/configs"


def _episodes(path):
    manifest = json.loads(path.read_text())
    env = manifest["env"]
    suites = [env["suite"]] if isinstance(env["suite"], str) else env["suite"]
    tasks = range(10) if env["task_id"] == "0-9" else [int(env["task_id"])]
    first, last = map(int, env["trial_id"].split("-"))
    return {(suite, task, trial) for suite in suites for task in tasks for trial in range(first, last + 1)}


def test_clean_split_is_disjoint_and_complete():
    train = _episodes(CONFIGS / "libero_all_train_0_39.json")
    val = _episodes(CONFIGS / "libero_all_val.json")
    assert len(train) == 1600
    assert len(val) == 400
    assert train.isdisjoint(val)
