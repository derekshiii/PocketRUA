import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("clean039_audit", Path(__file__).resolve().parents[1] / "scripts/audit_clean_rl.py")
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)


def test_audit_rejects_leak_and_bad_metrics(tmp_path):
    row = {"step": 1, "data": {
        "training/rollout/parse_failure_rate": 0.0, "actor/clip_frac": 0.001,
        "actor/ppo_kl": 0.001, "actor/policy_entropy": 0.3, "actor/grad_norm": 0.5,
        "training/filter_groups/non_degenerate_group_ratio": 0.7,
    }}
    (tmp_path / "metrics_test.jsonl").write_text(json.dumps(row) + "\n")
    ckpt = tmp_path / "ckpt/global_step_1"
    ckpt.mkdir(parents=True)
    key = json.dumps({"env": {"suite": "libero_goal", "task_id": 3, "trial_id": 41}})
    (ckpt / "initial_state_sampling.json").write_text(json.dumps({"states": {key: {}}}))
    report = audit_module.audit(tmp_path, 1)
    assert not report["passed"]
    assert any("leakage" in error for error in report["errors"])


def test_audit_passes_clean_run(tmp_path):
    row = {"step": 1, "data": {
        "training/rollout/parse_failure_rate": 0.0, "actor/clip_frac": 0.001,
        "actor/ppo_kl": 0.001, "actor/policy_entropy": 0.3, "actor/grad_norm": 0.5,
        "training/filter_groups/non_degenerate_group_ratio": 0.7,
    }}
    (tmp_path / "metrics_test.jsonl").write_text(json.dumps(row) + "\n")
    sim = tmp_path / "sim"
    sim.mkdir()
    (sim / "actions_1.jsonl").write_text(json.dumps({"env": {"suite": "libero_goal", "task_id": 3, "trial_id": 39}}) + "\n")
    assert audit_module.audit(tmp_path, 1)["passed"]


def test_audit_reports_high_gradient_without_locals_bug(tmp_path):
    row = {"step": 1, "data": {
        "training/rollout/parse_failure_rate": 0.0, "actor/clip_frac": 0.001,
        "actor/ppo_kl": 0.001, "actor/policy_entropy": 0.3, "actor/grad_norm": 3.1,
        "training/filter_groups/non_degenerate_group_ratio": 0.7,
    }}
    (tmp_path / "metrics_test.jsonl").write_text(json.dumps(row) + "\n")
    report = audit_module.audit(tmp_path, 1)
    assert report["passed"]
    assert any("grad=3.1" in warning for warning in report["warnings"])


def test_audit_hard_fails_gradient_above_five(tmp_path):
    row = {"step": 1, "data": {
        "training/rollout/parse_failure_rate": 0.0, "actor/clip_frac": 0.001,
        "actor/ppo_kl": 0.001, "actor/policy_entropy": 0.3, "actor/grad_norm": 5.1,
        "training/filter_groups/non_degenerate_group_ratio": 0.7,
    }}
    (tmp_path / "metrics_test.jsonl").write_text(json.dumps(row) + "\n")
    report = audit_module.audit(tmp_path, 1)
    assert not report["passed"]
    assert any("grad=5.1" in error for error in report["errors"])
