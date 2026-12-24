"""Native RuaHarness tool calls on Fast-RUA's stateful simulator and continuous token stream."""

import json
import re
import time
from collections import Counter

from fast_rua.agent_loop.agent_loop import PearAgentLoop
from fast_rua.agent_loop.episode import EndReason
from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.envs.rua_harness.context import (
    fold_visual_messages,
    generated_fragment_count,
    preserve_generated_fragments,
    realign_indices,
    slide_visual_messages,
)
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from verl.utils.profiler import simple_timer


class NativeRuaHarnessAgentLoop(PearAgentLoop):
    reply_limit = None

    async def _open_episode(self):
        content, result = await super()._open_episode()
        self.tool_parser.set_tools(result["native_tools"])
        self.nudges_left = result["nudges"]
        self.nudge_text = result["nudge_text"]
        self._failed_attempts = Counter()
        self._last_failure_at = None
        self.reply_limit = result.get("reply_limit")
        if self.reply_limit is not None:
            self.deadline = time.monotonic() + result["seconds_remaining"]
        return content, result

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        if self.reply_limit is not None and (
            agent_data.assistant_turns >= self.reply_limit or time.monotonic() >= self.deadline
        ):
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        return await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)

    def _prompt_tool_schemas(self, agent_data):
        return self.tool_parser.schemas

    async def _handle_missing_call(self, agent_data):
        if self.nudges_left:
            self.nudges_left -= 1
            return await self._resume_generating(agent_data, {"role": "user", "content": self.nudge_text})
        return await super()._handle_missing_call(agent_data)

    def _build_assistant_message(self, content, agent_data):
        # The calls run sequentially on one robot, including when a reply contains several.
        message = {"role": "assistant", "content": content or ""}
        calls = []
        for index, call in enumerate(agent_data.tool_calls):
            if not call.tool_call_id:
                call.tool_call_id = f"call_{agent_data.assistant_turns}_{index}"
            try:
                arguments = json.loads(call.arguments)
            except ValueError:
                arguments = {}
            calls.append({
                "id": call.tool_call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": arguments if isinstance(arguments, dict) else {}},
            })
        if calls:
            message["tool_calls"] = calls
        return message

    async def _handle_processing_tools_state(self, agent_data):
        context_mode = self.tool.config.get("context_mode", "append_only")
        feedback = []
        pictures = []
        with simple_timer("tool_calls", agent_data.metrics):
            for call in agent_data.tool_calls:
                try:
                    action = {"name": call.name, "arguments": json.loads(call.arguments)}
                    if self.reply_limit is None:
                        content, result = await self.tool.step(self.episode, action)
                    else:
                        content, result = await self.tool.step(
                            self.episode, action, reply_number=agent_data.assistant_turns
                        )
                except (json.JSONDecodeError, InvalidAction) as exc:
                    text = str(exc)
                else:
                    self.episode.update(result)
                    if self.episode.done:
                        self.end_reason = EndReason.ENV
                        return AgentState.TERMINATED
                    text = content[0]["text"]
                    if context_mode == "fold_receipt":
                        self._record_physical_failure(text)
                    pictures.extend(content[1:])
                feedback.append({"role": "tool", "tool_call_id": call.tool_call_id, "content": text})
        if context_mode == "fold_receipt" and feedback and sum(self._failed_attempts.values()) >= 2:
            counts = ", ".join(f"{count}x {kind}" for kind, count in sorted(self._failed_attempts.items()))
            where = f" near {self._last_failure_at}" if self._last_failure_at else ""
            feedback[-1]["content"] += f"\n[Failed attempts so far: {counts}{where}]"
        if pictures:
            # Each simulator picture is a caption/image pair. Match the harness window per reply.
            intro = {"type": "text", "text": "Pictures from robot.look() in this turn:"}
            feedback.append({"role": "user", "content": [intro, *pictures[-16:]]})
        if context_mode == "append_only":
            return await self._resume_generating(agent_data, *feedback)
        return await self._resume_with_visual_fold(agent_data, *feedback)

    def _record_physical_failure(self, text):
        kinds = re.findall(r"\b(BLOCKED|NotExecuted|Dropped)\b", text)
        if not kinds:
            return
        self._failed_attempts[kinds[0]] += 1
        positions = re.findall(r"at \((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)", text)
        if positions:
            self._last_failure_at = "(" + ",".join(positions[-1]) + ")"

    async def _resume_with_visual_fold(self, agent_data, *messages):
        if self.tool.config.get("context_mode", "append_only") == "sliding_window":
            updated, folded = slide_visual_messages(
                [*agent_data.messages, *messages], limit=int(self.tool.config.get("visual_limit", 12))
            )
        else:
            updated, folded = fold_visual_messages(
                [*agent_data.messages, *messages],
                limit=int(self.tool.config.get("visual_limit", 14)),
                keep=int(self.tool.config.get("visual_keep", 12)),
            )
        if not folded:
            return await self._resume_generating(agent_data, *messages)
        assistant_messages = sum(message.get("role") == "assistant" for message in updated)
        if generated_fragment_count(agent_data.response_mask) != assistant_messages:
            return await self._resume_generating(agent_data, *messages)

        # A fold rewrites old image blocks, so rebuild once at the block boundary. Ordinary turns stay append-only.
        # Render marked assistant bodies, then restore the exact original generated tokens.
        # This avoids the chat template normalizing historical tool-call formatting.
        marked = []
        sentinels = []
        for index, message in enumerate(updated):
            if message.get("role") == "assistant":
                marker = f"RUA_FOLD_PLACEHOLDER_{index}"
                sentinels.append(marker)
                marked.append({"role": "assistant", "content": marker})
            else:
                marked.append(message)
        token_ids = await self.loop.run_in_executor(
            None,
            lambda: self.continuous_token_builder._render_tokens(
                marked, add_generation_prompt=True, tools=self._prompt_tool_schemas(agent_data)
            ),
        )
        tokenizer = self.continuous_token_builder.tokenizer
        sentinel_ids = [tokenizer.encode(text, add_special_tokens=False) for text in sentinels]
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        token_ids = preserve_generated_fragments(
            agent_data.prompt_ids, agent_data.response_mask, token_ids, sentinel_ids, im_end_id
        )
        if len(token_ids) >= self.response_budget:
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        response_mask, sources = realign_indices(agent_data.prompt_ids, agent_data.response_mask, token_ids)
        logprobs = agent_data.response_logprobs or None
        # Some rollups only start returning logprobs after an earlier turn omitted them;
        # that list is not aligned to the full prompt and cannot be remapped safely.
        if logprobs is not None and len(logprobs) != len(agent_data.prompt_ids):
            logprobs = [0.0] * len(agent_data.prompt_ids)
        if logprobs is not None:
            logprobs = [logprobs[i] if i >= 0 else 0.0 for i in sources]
        if agent_data.response_topk_ids is not None:
            import numpy as np

            k = agent_data.response_topk_ids.shape[1]
            if len(agent_data.response_topk_ids) != len(agent_data.prompt_ids):
                agent_data.response_topk_ids = np.broadcast_to(
                    np.arange(k, dtype=np.int32), (len(agent_data.prompt_ids), k)
                ).copy()
                agent_data.response_topk_log_probs = np.full(
                    (len(agent_data.prompt_ids), k), -np.log(k), dtype=np.float32
                )
            topk_ids = np.broadcast_to(np.arange(k, dtype=np.int32), (len(sources), k)).copy()
            topk_log_probs = np.full((len(sources), k), -np.log(k), dtype=np.float32)
            for new, old in enumerate(sources):
                if old >= 0:
                    topk_ids[new] = agent_data.response_topk_ids[old]
                    topk_log_probs[new] = agent_data.response_topk_log_probs[old]
            agent_data.response_topk_ids, agent_data.response_topk_log_probs = topk_ids, topk_log_probs
        self._add_messages(agent_data, *updated[len(agent_data.messages):])
        # Replace the historical messages in place: rollout postprocessing pairs these with image_data.
        agent_data.messages[:] = updated
        agent_data.image_data = [block["image"] for message in updated if isinstance(message.get("content"), list)
                                 for block in message["content"] if block.get("type") == "image"]
        agent_data.prompt_ids = token_ids
        agent_data.response_mask = response_mask
        agent_data.response_logprobs = logprobs
        agent_data.user_turns += 1
        return AgentState.GENERATING
