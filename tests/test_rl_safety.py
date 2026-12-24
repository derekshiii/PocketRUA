import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast_rua.agent_loop.agent_loop import PearAgentLoop
from fast_rua.trainer.replay_buffer import PearReplayBuffer
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


def bare_buffer(cap=2):
    buf = PearReplayBuffer.__new__(PearReplayBuffer)
    buf.max_refill_batches = cap
    buf.gen_batch_size = 1
    buf.refill_fn = None
    buf.max_inflight_sessions = None
    buf.max_inflight_sessions_by_tool = {}
    buf.rollout_n = 4
    buf.filter_groups_metric = "reward"
    buf.initial_state_sampling = None
    buf.prompt_tool_selections = {"train": {}}
    buf.prompt_initial_states = {}
    buf._group_pass_rates = defaultdict(list)
    buf._group_diagnostics = defaultdict(list)
    buf.pending_keys = {"train": set()}
    buf.running_keys = {"train": set()}
    buf.finished_keys = {"train": set()}
    buf.failure_keys = {"train": set()}
    buf._reset_refill_budget()
    return buf


class ReplayBufferSafetyTest(unittest.TestCase):
    def test_refill_is_hard_capped(self):
        buf = bare_buffer(cap=2)
        calls = []
        buf.refill_fn = lambda count, **kwargs: calls.append(count) or count
        self.assertEqual(buf._refill_within_budget(5), 2)
        self.assertEqual(calls, [2])
        self.assertTrue(buf._refill_cap_hit)
        self.assertEqual(buf._refill_within_budget(1), 0)
        self.assertEqual(calls, [2])

    def test_zero_submissions_do_not_consume_batch_budget(self):
        buf = bare_buffer(cap=2)
        buf.refill_fn = lambda count, **kwargs: 0
        self.assertEqual(buf._refill_within_budget(1), 0)
        self.assertEqual(buf._refill_batches_used, 0)
        self.assertFalse(buf._refill_cap_hit)
        self.assertEqual(buf._refill_within_budget(1), 0)
        self.assertTrue(buf._refill_cap_hit)
        self.assertEqual(buf._refill_zero_attempts, 2)

    def test_cap_keeps_degenerate_groups_sampleable(self):
        buf = bare_buffer(cap=2)
        buf._refill_batches_used = 2
        reasons = ({"stale"}, {"degenerate"}, {"failed"}, {"degenerate": 1})
        with patch.object(ReplayBufferAsync, "_terminal_eviction_reasons", return_value=reasons):
            self.assertEqual(buf._terminal_eviction_reasons(1, "train"), ({"stale"}, set(), {"failed"}, reasons[3]))

    def test_cap_fails_instead_of_waiting_forever(self):
        buf = bare_buffer(cap=2)
        buf._refill_cap_hit = True
        buf._sample_target = 8
        with self.assertRaisesRegex(RuntimeError, "DAPO refill cap reached"):
            buf._refill_free_room("train")

    def test_session_cap_must_fit_one_group(self):
        buf = bare_buffer()
        buf.max_inflight_sessions = 2
        buf.rollout_n = 4
        with self.assertRaisesRegex(ValueError, "at least one rollout group"):
            buf._validate_mode_config()

    def test_direct_wait_sets_target_and_fails_at_cap(self):
        buf = bare_buffer()
        with (
            patch.object(buf, "_sync_metadata_from_transfer_queue", side_effect=lambda: setattr(buf, "_refill_cap_hit", True)),
            patch.object(ReplayBufferAsync, "_terminal_eviction_reasons", return_value=(set(), set(), set(), {})),
            patch.object(buf, "_evict_terminal_groups", return_value=(set(), 0, 0, {})),
            self.assertRaisesRegex(RuntimeError, "DAPO refill cap reached"),
        ):
            buf.wait_for_sampleable(1, "train", 8)

    def test_sample_preserves_budget_from_direct_wait(self):
        buf = bare_buffer()
        buf._wait_session_active = True
        buf._refill_batches_used = 3
        with patch.object(ReplayBufferAsync, "sample", return_value=(None, {})):
            buf.sample(1, "train", 8)
        self.assertEqual(buf._refill_batches_used, 3)
        self.assertFalse(buf._wait_session_active)

    def test_sam3_timing_prefers_new_spans(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            events = [
                {"kind": "timing", "component": "sam3", "duration_s": 1.25},
                {"kind": "timing", "component": "sam3", "duration_s": 0.75},
                {"kind": "sam3", "s": 99.0},
            ]
            path.write_text("".join(json.dumps(event) + "\n" for event in events))
            self.assertEqual(PearAgentLoop._sam3_seconds(directory), 2.0)

    def test_agent_loop_metrics_use_attributes(self):
        output = SimpleNamespace(metrics=AgentLoopMetrics(generate_sequences=1.5, tool_calls=2.5))
        timing = PearAgentLoop._timing(output, 0.0, {"simulator_s": 3.0}, 0.5)
        self.assertEqual(timing["vllm_s"], 1.5)
        self.assertEqual(timing["tool_calls_s"], 2.5)
        self.assertEqual(timing["simulator_s"], 3.0)
        self.assertEqual(timing["sam3_s"], 0.5)

    def test_timing_overlap_is_explicit(self):
        buf = bare_buffer()
        buf._group_pass_rates["train"] = [(0.5, None)]
        info = {"parse_failure": 0.0, "timing": {"vllm_s": 1.0, "tool_calls_s": 2.0, "sam3_s": 2.0, "simulator_s": 2.0}}
        buf._group_diagnostics["train"] = [info]
        metrics = buf._pass_rate_metrics("train")
        self.assertEqual(metrics["training/rollout/timing/overlap_s"], 2.0)
        self.assertEqual(metrics["training/rollout/timing/overlap_share"], 2.0 / 3.0)
        self.assertAlmostEqual(sum(metrics[key] for key in (
            "training/rollout/timing/vllm_share",
            "training/rollout/timing/sam3_client_share",
            "training/rollout/timing/mujoco_share",
            "training/rollout/timing/other_share",
        )), 1.0 + 2.0 / 3.0)

    def test_quality_and_timing_metrics(self):
        buf = bare_buffer()
        buf._refill_batches_used = 1
        buf._refill_prompts = 2
        buf._refill_cap_hit = True
        buf._group_pass_rates["train"] = [(0.0, None), (0.5, None), (1.0, None), (0.25, None)]
        info = {"parse_failure": 1.0, "timing": {"vllm_s": 4.0, "tool_calls_s": 6.0, "sam3_s": 1.0, "simulator_s": 2.0}}
        buf._group_diagnostics["train"] = [info, dict(info, parse_failure=0.0)]
        metrics = buf._pass_rate_metrics("train")
        self.assertAlmostEqual(metrics["training/filter_groups/non_degenerate_group_ratio"], 0.5)
        self.assertAlmostEqual(metrics["training/rollout/parse_failure_rate"], 0.5)
        self.assertAlmostEqual(metrics["training/rollout/timing/vllm_s"], 8.0)
        self.assertAlmostEqual(metrics["training/rollout/timing/mujoco_s"], 4.0)
        self.assertAlmostEqual(metrics["training/rollout/timing/vllm_share"], 0.4)
        self.assertAlmostEqual(metrics["training/rollout/timing/other_share"], 0.3)


if __name__ == "__main__":
    unittest.main()
