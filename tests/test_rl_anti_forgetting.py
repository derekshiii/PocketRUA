import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transfer_queue import KVBatchMeta

from fast_rua.models.qwen3_5.trainer.residual_stream import Fp32ResidualStream
from fast_rua.models.qwen3_5.trainer.vision_attention import BatchedVisionAttention
from fast_rua.trainer.initial_state_sampling import InitialStateSampling, initial_state_key
from fast_rua.trainer.replay_buffer import PearReplayBuffer
from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


def _key(suite: str, task_id: int = 0, trial_id: int = 0) -> str:
    return initial_state_key(
        {
            "env": {"suite": suite, "task_id": task_id, "trial_id": trial_id},
            "tool_selection": ["fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv"],
        }
    )


def test_initial_state_sampling_suite_floor_prevents_starvation():
    sampler = InitialStateSampling(
        skip_probability=0.99,
        recovery_groups=1,
        recovery_min_failures=1,
        suite_min_share=0.20,
        suite_window=20,
        seed=0,
    )
    obj_key = _key("libero_object", 0, 0)
    sampler.observe("u_obj", obj_key, [1.0] * 8, rollout_n=8)
    assert sampler.states[obj_key].downweighted is True

    # Seed rolling window with 16 non-object accepts so libero_object share is 0% (< 20%)
    for i in range(16):
        suite = "libero_goal" if i % 2 == 0 else "libero_spatial"
        assert sampler.accept(_key(suite, 0, i)) is True

    # Floor bypasses skip_probability=0.99 until libero_object reaches >= 20% share
    accepted_obj = 0
    for _ in range(4):
        assert sampler.accept(obj_key) is True
        accepted_obj += 1
    assert accepted_obj == 4
    assert sampler.metrics()["floor_accepts_total"] == 4


def test_initial_state_sampling_backward_compatible_state_dict():
    sampler = InitialStateSampling(skip_probability=0.5, recovery_groups=1, recovery_min_failures=1, suite_min_share=0.15)
    k = _key("libero_goal", 1, 2)
    sampler.observe("u1", k, [1.0] * 4, rollout_n=4)
    state = sampler.state_dict()
    # Simulate legacy v3 checkpoint without floor fields
    state.pop("floor_accepts_total", None)
    state.pop("recent_accepted_suites", None)

    restored = InitialStateSampling(skip_probability=0.5, recovery_groups=1, recovery_min_failures=1, suite_min_share=0.15)
    restored.load_state_dict(state)
    assert restored.states[k].downweighted is True
    assert restored.floor_accepts == 0
    assert list(restored.recent_accepted_suites) == []


def test_replay_buffer_logs_per_suite_effective_shares_including_zero_starvation():
    buf = PearReplayBuffer.__new__(PearReplayBuffer)
    buf.max_refill_batches = 4
    buf.gen_batch_size = 1
    buf.refill_fn = None
    buf.max_inflight_sessions = None
    buf.max_inflight_sessions_by_tool = {}
    buf.rollout_n = 8
    buf.filter_groups_metric = "reward"
    buf.initial_state_sampling = None
    buf.prompt_tool_selections = defaultdict(dict)
    buf.prompt_data_sources = defaultdict(dict)
    buf.prompt_group_rates = defaultdict(dict)
    buf.known_data_sources = defaultdict(set)
    buf._last_selected_uids = {}
    buf._group_pass_rates = defaultdict(list)
    buf._group_data_sources = defaultdict(list)
    buf._group_diagnostics = defaultdict(list)
    buf.prompt_initial_states = {}
    buf.partitions = defaultdict(dict)
    buf.pending_keys = defaultdict(set)
    buf.running_keys = defaultdict(set)
    buf.finished_keys = defaultdict(set)
    buf.failure_keys = defaultdict(set)
    buf._reset_refill_budget()

    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    buf.set_known_data_sources("train", suites)

    # 3 groups selected: 2 from libero_goal (1 mixed, 1 all-one), 1 from libero_spatial (mixed),
    # 0 from libero_object and 0 from libero_10 (gradient starvation!)
    uid_specs = [
        ("u1", "libero_goal", [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
        ("u2", "libero_goal", [1.0] * 8),
        ("u3", "libero_spatial", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    for uid, suite, rewards in uid_specs:
        buf._track_prompt(
            "train",
            uid,
            {"status": "finished", "data_source": suite, "tool_selection": ["LiberoGsoEnv"]},
        )
        with patch("fast_rua.trainer.replay_buffer.tq.kv_batch_get", return_value={"extra_fields": []}):
            buf._on_group_judged("train", uid, rewards)

    dummy_batch = KVBatchMeta(partition_id="train", keys=["u1_0_0"], tags=[{}])

    def fake_sample(self_arg, global_steps, partition_id, batch_size):
        buf._last_selected_uids[partition_id] = ["u1", "u2", "u3"]
        return dummy_batch, {}

    with patch.object(ReplayBufferAsync, "sample", fake_sample):
        _batch, metrics = buf.sample(1, "train", 3)

    assert metrics["training/actor_batch/groups"] == 3.0
    assert metrics["training/actor_batch/non_degenerate_group_ratio"] == pytest.approx(2.0 / 3.0)
    assert metrics["training/actor_batch/suite_group_count/libero_goal"] == 2.0
    assert metrics["training/actor_batch/suite_group_share/libero_goal"] == pytest.approx(2.0 / 3.0)
    assert metrics["training/actor_batch/suite_effective_group_share/libero_goal"] == pytest.approx(1.0 / 3.0)
    assert metrics["training/actor_batch/suite_group_share/libero_spatial"] == pytest.approx(1.0 / 3.0)
    assert metrics["training/actor_batch/suite_effective_group_share/libero_spatial"] == pytest.approx(1.0 / 3.0)
    # Starved suites explicitly report 0.0 rather than omitting keys
    assert metrics["training/actor_batch/suite_group_count/libero_object"] == 0.0
    assert metrics["training/actor_batch/suite_group_share/libero_object"] == 0.0
    assert metrics["training/actor_batch/suite_effective_group_share/libero_object"] == 0.0
    assert metrics["training/actor_batch/suite_group_count/libero_10"] == 0.0
    assert metrics["training/actor_batch/suite_effective_group_share/libero_10"] == 0.0


def test_training_kernels_install_idempotent():
    class DummyAttn:
        def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
            return "stock"

    BatchedVisionAttention.install(DummyAttn)
    first_fn = DummyAttn.forward
    BatchedVisionAttention.install(DummyAttn)
    assert DummyAttn.forward is first_fn

    class DummyEmbed(torch.nn.Module):
        def forward(self, input_ids):
            return torch.ones(1)

    class DummyModel:
        def get_input_embeddings(self):
            return self.embed

    m = DummyModel()
    m.embed = DummyEmbed()
    # Use a throwaway module namespace via modeling_qwen3_5 check
    from transformers.models.qwen3_5 import modeling_qwen3_5

    DummyModel.__module__ = modeling_qwen3_5.__name__
    Fp32ResidualStream.install(m)
    rot_fn = modeling_qwen3_5.apply_rotary_pos_emb
    Fp32ResidualStream.install(m)
    assert modeling_qwen3_5.apply_rotary_pos_emb is rot_fn
