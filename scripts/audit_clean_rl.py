#!/usr/bin/env python3
"""Audit clean RL run metrics and sampled states; fail closed on leakage/instability."""
import argparse
import json
import math
from pathlib import Path


def rows(run):
    out = {}
    for path in sorted(run.glob("metrics_*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["step"]] = row["data"]
    return out


def audit(run, steps, final=False):
    data = rows(run)
    errors = []
    warnings = []
    summary = []
    low_entropy_streak = high_parse_streak = low_nondeg_streak = 0
    for step in range(1, steps + 1):
        d = data.get(step)
        if d is None:
            errors.append(f"missing step {step}")
            continue
        def value(key, default=float("nan")):
            return d.get(key, default)
        parse = value("training/rollout/parse_failure_rate")
        clip = value("actor/clip_frac")
        kl = value("actor/ppo_kl")
        entropy = value("actor/policy_entropy")
        grad = value("actor/grad_norm")
        nondeg = value("training/filter_groups/non_degenerate_group_ratio")
        checks = {
            "parse": parse < 0.05,
            "clip": clip < 0.03,
            "kl": abs(kl) < 0.01,
            "entropy": entropy > 0.15,
            "grad": grad < 5.0,
        }
        values = {"parse": parse, "clip": clip, "kl": kl, "entropy": entropy, "grad": grad, "nondeg": nondeg}
        errors.extend(f"step {step}: {name}={values[name]:.6g}" for name, ok in checks.items() if not ok)
        if 2.0 <= grad < 5.0:
            warnings.append(f"step {step}: grad={grad:.6g} (soft threshold 2.0)")
        low_entropy_streak = low_entropy_streak + 1 if entropy < 0.10 else 0
        high_parse_streak = high_parse_streak + 1 if parse > 0.10 else 0
        low_nondeg_streak = low_nondeg_streak + 1 if nondeg < 0.30 else 0
        if final and max(low_entropy_streak, high_parse_streak, low_nondeg_streak) >= 5:
            errors.append(f"step {step}: circuit-breaker streak reached 5")
        summary.append({"step": step, "reward": value("critic/score/mean"), "non_degenerate": nondeg,
                        "parse": parse, "entropy": entropy, "clip": clip, "kl": kl, "grad": grad,
                        "cache_hit": value("engine/cache_hit"), "ttft_s": value("engine/ttft_s"),
                        "step_s": value("timing_s/step"), "lr": value("actor/lr")})
    # Check every saved sampling state, including the initial state if present.
    sampling = sorted(run.glob("ckpt/global_step_*/initial_state_sampling.json"))
    max_trial = -1
    seen_states = 0
    for path in sampling:
        payload = json.loads(path.read_text())
        states = payload.get("states", {}) if isinstance(payload, dict) else {}
        for state_key in states:
            try:
                state = json.loads(state_key)
            except (TypeError, json.JSONDecodeError):
                errors.append(f"unparseable sampling state in {path}")
                continue
            trial = state.get("env", {}).get("trial_id")
            if isinstance(trial, int):
                max_trial = max(max_trial, trial)
                seen_states += 1
            else:
                errors.append(f"missing integer trial_id in {path}: {state_key}")
        for key, val in payload.items():
            if key == "trial_id" and isinstance(val, int):
                max_trial = max(max_trial, val)
                seen_states += 1
    # Independent proof from simulator action logs (every opened episode records its env).
    sim_envs = set()
    for path in sorted((run / "sim").glob("actions_*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            env = json.loads(line).get("env", {})
            sim_envs.add((env.get("suite"), env.get("task_id"), env.get("trial_id")))
    sim_trials = [trial for _, _, trial in sim_envs if isinstance(trial, int)]
    sim_max_trial = max(sim_trials, default=-1)
    if sim_max_trial > 39:
        errors.append(f"sim leakage: max trial_id={sim_max_trial}, envs={len(sim_envs)}")
    if seen_states and max_trial > 39:
        errors.append(f"leakage: max trial_id={max_trial}, states={seen_states}")
    report = {"passed": not errors, "errors": errors, "warnings": warnings, "steps": summary,
              "max_trial_id": max_trial, "sampled_trial_records": seen_states,
              "sim_max_trial_id": sim_max_trial, "sim_unique_envs": len(sim_envs),
              "sampling_files": [str(p) for p in sampling]}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("steps", type=int)
    p.add_argument("--final", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = audit(args.run, args.steps, args.final)
    output = args.output or args.run / "clean039_audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "errors": report["errors"], "warnings": report["warnings"], "report": str(output)}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
