import asyncio
import os
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast_rua.envs.rua_harness.context import (
    fold_visual_messages,
    preserve_generated_fragments,
    realign_indices,
    slide_visual_messages,
)
from fast_rua.envs.rua_harness.env import RuaHarnessLiberoEnv
from fast_rua.envs.rua_harness.native_loop import NativeRuaHarnessAgentLoop
from rua_harness.robot.results import Mask
from rua_harness.vision.scene import Scene, _training_candidate_order


def picture(number):
    return {"type": "image", "image": number}


def conversation(count):
    return [{"role": "user", "content": [picture(i) for i in range(count)]}]


class CandidateShuffleTest(unittest.TestCase):
    def test_disabled_is_byte_identical(self):
        items = [object(), object(), object()]
        with patch.dict(os.environ, {"RUA_TRAIN_SHUFFLE_CANDIDATES": "0"}):
            self.assertIs(_training_candidate_order(items), items)

    def test_find_only_reorders_complete_masks(self):
        scene = Scene.__new__(Scene)
        view = SimpleNamespace(cam="head", seq=1, robot=np.zeros((2, 2), bool))
        segments = [SimpleNamespace(mask=np.eye(2, dtype=bool), score=0.9 - i / 10, area=2) for i in range(3)]
        scene.view = lambda cam: view
        scene.segment = lambda *a, **kw: segments
        scene.registered = []

        def register(view, pixels, label, score, prompt):
            mask = Mask(
                id=len(scene.registered), cam="head", label="cup", score=score,
                pixels=pixels, box=(0, 0, 1, 1), centroid=(0.5, 0.5), area=2,
            )
            scene.registered.append(mask)
            return mask

        scene.register = register
        with patch.dict(os.environ, {"RUA_TRAIN_SHUFFLE_CANDIDATES": "0"}):
            baseline = scene.find("head", "cup")
        expected = [(m.id, m.pixels.tobytes(), m.score, m.centroid) for m in baseline]
        scene.registered = []
        with patch.dict(os.environ, {"RUA_TRAIN_SHUFFLE_CANDIDATES": "1"}), \
                patch("rua_harness.vision.scene.random.random", return_value=0.0), \
                patch("rua_harness.vision.scene.random.sample", side_effect=lambda xs, n: list(reversed(xs))):
            shuffled = scene.find("head", "cup")
        actual = [(m.id, m.pixels.tobytes(), m.score, m.centroid) for m in shuffled]
        self.assertEqual(actual, list(reversed(expected)))
        self.assertEqual({m.pixels.tobytes() for m in baseline}, {m.pixels.tobytes() for m in shuffled})


class VisualFoldTest(unittest.TestCase):
    def test_limit_and_pinned_pictures(self):
        messages = conversation(15)
        folded, changed = fold_visual_messages(messages)
        self.assertTrue(changed)
        images = [b["image"] for m in folded for b in m["content"] if b["type"] == "image"]
        self.assertEqual(images, [0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        self.assertEqual(sum(b["type"] == "text" for b in folded[0]["content"]), 3)

    def test_sliding_window_drops_exactly_one_oldest_unpinned_image(self):
        folded, changed = slide_visual_messages(conversation(13))
        self.assertTrue(changed)
        images = [b["image"] for b in folded[0]["content"] if b["type"] == "image"]
        self.assertEqual(images, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        self.assertFalse(any(b["type"] == "text" for b in folded[0]["content"]))

    def test_default_context_mode_is_append_only(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={})
        loop.reply_limit = None
        loop.episode = SimpleNamespace(done=False, update=lambda result: None)
        loop._failed_attempts = Counter()
        loop._last_failure_at = None
        loop._record_physical_failure = lambda text: self.fail("default mode must stay append-only")
        calls = []

        async def step(episode, action):
            return [{"type": "text", "text": "Move left: BLOCKED — at (0.69, -0.05, 0.90)"}], {}

        async def resume(agent_data, *messages):
            calls.append(messages)
            return "generating"

        loop.tool.step = step
        loop._resume_generating = resume
        data = SimpleNamespace(
            tool_calls=[SimpleNamespace(name="move", arguments='{"direction":"left"}', tool_call_id="call_1")],
            assistant_turns=1, metrics={},
        )
        result = asyncio.run(loop._handle_processing_tools_state(data))
        self.assertEqual(result, "generating")
        self.assertEqual(calls[0][0]["content"], "Move left: BLOCKED — at (0.69, -0.05, 0.90)")

    def test_append_only_skips_failure_receipt_and_visual_rewrite(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.reply_limit = None
        loop.tool = SimpleNamespace(config={"context_mode": "append_only"})
        loop.episode = SimpleNamespace(done=False, update=lambda result: None)
        loop._failed_attempts = Counter()
        loop._last_failure_at = None
        loop._record_physical_failure = lambda text: self.fail("append-only recorded a failure")
        calls = []

        async def step(episode, action):
            return [{"type": "text", "text": "Move left: BLOCKED — at (0.69, -0.05, 0.90)"}], {}

        async def resume(agent_data, *messages):
            calls.append(messages)
            return "generating"

        loop.tool.step = step
        loop._resume_generating = resume
        data = SimpleNamespace(
            tool_calls=[SimpleNamespace(name="move", arguments='{"direction":"left"}', tool_call_id="call_1")],
            assistant_turns=1, metrics={},
        )
        result = asyncio.run(loop._handle_processing_tools_state(data))
        self.assertEqual(result, "generating")
        self.assertEqual(calls[0][0]["content"], "Move left: BLOCKED — at (0.69, -0.05, 0.90)")

    def test_no_fold_keeps_messages_unchanged(self):
        messages = conversation(14)
        folded, changed = fold_visual_messages(messages)
        self.assertFalse(changed)
        self.assertEqual(folded, messages)

    def test_token_realign_preserves_generated_metadata(self):
        old = [10, 11, 12, 13, 14, 15]
        mask = [0, 0, 1, 1, 0, 0]
        new = [10, 99, 12, 13, 14, 15]
        aligned, sources = realign_indices(old, mask, new)
        self.assertEqual(aligned, [0, 0, 1, 1, 0, 0])
        self.assertEqual([sources[i] for i in range(len(new)) if aligned[i]], [2, 3])
        with self.assertRaises(ValueError):
            realign_indices(old, mask, [10, 11, 13, 14, 15])

    def test_realign_matches_generated_fragment_despite_repeated_context(self):
        aligned, sources = realign_indices([1, 2, 1], [0, 1, 0], [1, 1, 2])
        self.assertEqual(aligned, [0, 0, 1])
        self.assertEqual(sources, [-1, -1, 1])

    def test_preserve_generated_fragments_replaces_rerendered_assistant_body(self):
        rendered = [99, 100, 8, 8, 101, 5]
        preserved = preserve_generated_fragments([1, 2, 3, 101], [0, 1, 1, 1], rendered, [[100]], 101)
        self.assertEqual(preserved, [99, 2, 3, 101, 5])

    def test_fold_rebuilds_once_and_keeps_response_tokens(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={"context_mode": "fold_receipt"})
        data = SimpleNamespace(
            messages=[*conversation(15), {"role": "assistant", "content": "old"}],
            prompt_ids=[1, 2, 3, 101], response_mask=[0, 1, 1, 1],
            response_logprobs=[0.0, -0.1, -0.2, 0.0], response_topk_ids=None,
            response_topk_log_probs=None, image_data=[], user_turns=0,
        )
        renders = []

        def render(messages, **kwargs):
            renders.append(messages)
            return [99, 100, 8, 8, 101, 5]

        tokenizer = SimpleNamespace(
            encode=lambda *a, **kw: [100], convert_tokens_to_ids=lambda token: 101
        )
        loop.continuous_token_builder = SimpleNamespace(_render_tokens=render, tokenizer=tokenizer)

        async def execute(fn, func):
            return func()

        loop.loop = SimpleNamespace(run_in_executor=execute)
        loop._prompt_tool_schemas = lambda agent_data: []
        loop.response_budget = 100
        result = asyncio.run(loop._resume_with_visual_fold(data, {"role": "tool", "content": "ok"}))
        self.assertEqual(result.value, "generating")
        self.assertEqual(len(renders), 1)
        self.assertEqual(data.prompt_ids, [99, 2, 3, 101, 5])
        self.assertEqual(data.response_mask, [0, 1, 1, 1, 0])
        self.assertEqual(data.response_logprobs, [0.0, -0.1, -0.2, 0.0, 0.0])
        self.assertEqual(sum(b["type"] == "image" for m in data.messages
                             if isinstance(m["content"], list) for b in m["content"]), 12)
        self.assertEqual(len(data.image_data), 12)

    def test_fold_discards_unaligned_optional_metadata(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={"context_mode": "fold_receipt"})
        data = SimpleNamespace(
            messages=[*conversation(15), {"role": "assistant", "content": "old"}],
            prompt_ids=[1, 2, 3, 101], response_mask=[0, 1, 1, 1],
            response_logprobs=[-0.1], response_topk_ids=np.zeros((2, 3), dtype=np.int32),
            response_topk_log_probs=np.zeros((2, 3), dtype=np.float32), image_data=[], user_turns=0,
        )
        tokenizer = SimpleNamespace(
            encode=lambda *a, **kw: [100], convert_tokens_to_ids=lambda token: 101
        )
        loop.continuous_token_builder = SimpleNamespace(
            _render_tokens=lambda *a, **kw: [99, 100, 8, 8, 101, 5], tokenizer=tokenizer
        )

        async def execute(fn, func):
            return func()

        loop.loop = SimpleNamespace(run_in_executor=execute)
        loop._prompt_tool_schemas = lambda agent_data: []
        loop.response_budget = 100
        asyncio.run(loop._resume_with_visual_fold(data, {"role": "tool", "content": "ok"}))
        self.assertEqual(data.response_logprobs, [0.0] * 5)
        self.assertEqual(data.response_topk_ids.shape, (5, 3))
        self.assertEqual(data.response_topk_log_probs.shape, (5, 3))

    def test_inconsistent_assistant_metadata_defers_fold(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={"context_mode": "fold_receipt"})
        data = SimpleNamespace(
            messages=[*conversation(15), {"role": "assistant", "content": "a"},
                      {"role": "assistant", "content": "b"}],
            prompt_ids=[1, 2, 3], response_mask=[0, 1, 1],
        )
        calls = []

        async def resume(agent_data, *messages):
            calls.append(messages)
            return "generating"

        loop._resume_generating = resume
        result = asyncio.run(loop._resume_with_visual_fold(data, {"role": "tool", "content": "ok"}))
        self.assertEqual(result, "generating")
        self.assertEqual(len(calls), 1)

    def test_nonfold_turn_remains_append_only(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={"context_mode": "fold_receipt"})
        data = SimpleNamespace(messages=conversation(4), prompt_ids=[1, 2], response_mask=[0, 1])
        calls = []

        async def resume(agent_data, *messages):
            calls.append((list(agent_data.prompt_ids), messages))
            return "generating"

        loop._resume_generating = resume
        result = asyncio.run(loop._resume_with_visual_fold(data, {"role": "tool", "content": "ok"}))
        self.assertEqual(result, "generating")
        self.assertEqual(calls[0][0], [1, 2])
        self.assertEqual(data.prompt_ids, [1, 2])


class SimulatorParallelismTest(unittest.TestCase):
    def test_processes_per_server_are_distinct_and_start_serially(self):
        context = SimpleNamespace(config={"processes_per_server": 3}, log_dir=Path("/tmp/pocketrua-test"))
        with patch.dict(os.environ, {"RUA_HARNESS_ROOT": "/tmp/harness", "LIBERO_MESA_DIR": "/tmp/mesa",
                                     "RUA_HARNESS_PYTHON": "/tmp/python", "FAST_RUA_ROOT": "/tmp/pocketrua"}), \
                patch("pathlib.Path.is_file", return_value=True), patch("pathlib.Path.mkdir"), \
                patch("fast_rua.sim.process.SimulatorProcess") as process:
            processes, start_permits = RuaHarnessLiberoEnv.setup_env(context)
        self.assertEqual(len(processes), 3)
        self.assertEqual(start_permits, 1)
        self.assertEqual([call.args[0] for call in process.call_args_list],
                         ["rua_harness_0", "rua_harness_1", "rua_harness_2"])


class FailureReceiptTest(unittest.TestCase):
    def test_deterministic_summary_after_two_failures(self):
        loop = NativeRuaHarnessAgentLoop.__new__(NativeRuaHarnessAgentLoop)
        loop.tool = SimpleNamespace(config={"context_mode": "fold_receipt"})
        loop._failed_attempts = Counter()
        loop._last_failure_at = None
        loop._record_physical_failure("Move left: BLOCKED — at (0.69, -0.05, 0.90)")
        loop._record_physical_failure("Move left: BLOCKED — at (0.70, -0.04, 0.91)")
        self.assertEqual(loop._failed_attempts, Counter(BLOCKED=2))
        self.assertEqual(loop._last_failure_at, "(0.70,-0.04,0.91)")


if __name__ == "__main__":
    unittest.main()
