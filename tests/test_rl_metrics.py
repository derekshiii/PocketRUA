from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from verl.trainer.ppo.core_algos import compute_policy_loss_reinforce

from fast_rua.monitor.metrics import ReplicaMetrics, ReplicaSample
from fast_rua.trainer.trainer import SessionCapMixin


def test_histogram_means_aggregate_counts_not_replica_means():
    windows = [
        (
            ReplicaSample(10.0, {"latency_sum": 12.0, "latency_count": 3.0}),
            ReplicaSample(0.0, {"latency_sum": 2.0, "latency_count": 1.0}),
        ),
        (
            ReplicaSample(10.0, {"latency_sum": 20.0, "latency_count": 10.0}),
            ReplicaSample(0.0, {"latency_sum": 0.0, "latency_count": 0.0}),
        ),
    ]
    assert ReplicaMetrics._histogram_mean(windows, "latency") == 30.0 / 12.0
    assert ReplicaMetrics._histogram_mean([], "latency") is None


def test_reinforce_reports_ratio_clip_fraction_without_clipping_loss():
    config = SimpleNamespace(
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        global_batch_info={},
    )
    rollout = torch.zeros(1, 3)
    current = torch.tensor([[0.1, 0.5, 0.0]], requires_grad=True)
    mask = torch.ones(1, 3)
    loss, metrics = compute_policy_loss_reinforce(
        rollout, current, torch.ones_like(current), mask, config=config
    )
    assert metrics["actor/clip_frac"] == pytest.approx(1.0 / 3.0)
    loss.backward()
    assert current.grad is not None


def test_unfiltered_evaluation_uses_default_refill_budget():
    trainer = SessionCapMixin.__new__(SessionCapMixin)
    trainer.config = OmegaConf.create(
        {
            "trainer": {"v1": {"sampler": {"max_inflight_sessions": None}}},
            "algorithm": {"filter_groups": {"max_num_gen_batches": 0}},
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    assert trainer._replay_buffer_kwargs({})["max_refill_batches"] == 4


def test_metrics_parser_accepts_negative_scientific_notation(monkeypatch):
    monkeypatch.setattr(
        ReplicaMetrics,
        "_get",
        staticmethod(lambda address, limit=None: b"vllm:request_queue_time_seconds_sum{engine=\"0\"} 6.469106301665306e-05\n"),
    )
    sample = ReplicaMetrics()._sample("127.0.0.1:1")
    assert sample.values["request_queue_time_seconds_sum"] == pytest.approx(6.469106301665306e-5)
