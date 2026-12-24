from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fast_rua.agent_loop.episode import EndReason, Episode
from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.agent_loop.tool_parser import NoToolCall
from fast_rua.monitor.progress_tracker import ProgressTracker
from fast_rua.sim.env import EpisodeLost
from fast_rua.utils.file_utils import append_line
from fast_rua.utils.logging_utils import get_logger
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.profiler import simple_timer

logger = get_logger(__name__)


def generation_token_budget(prompt_length: int, response_length: int, response_budget: int, max_total_tokens: int) -> int:
    """Tokens left for the next generation under both response and total-sequence caps."""
    return max(0, min(response_budget - response_length, max_total_tokens - prompt_length))


# Registered by src/fast_rua/agent_loop/config.yaml (name + _target_): verl keeps that whole entry in its registry; a
# code registration would overwrite it with a bare _target_ the moment this module is imported.
class PearAgentLoop(ToolAgentLoop):
    """``ToolAgentLoop`` with the environment family's turn structure (observations as user turns, chunked episodes)."""

    LOG_TAIL_CHARS = 300  # of the answer, logged when it has no usable json block
    # restarts of a trajectory whose environment state was lost (its environment process crashed): a third lost run
    # in a row fails the trajectory (and so its group)
    MAX_RESTARTS = 2

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # the trajectory's state (one loop instance per trajectory)
        self.tool = None  # the environment its row selects (run): one of the run's tools, a family's each, by env class
        self.response_budget: int | None = None  # the trajectory's response tokens (run): its tool's, else the run's
        self.max_total_tokens = int(os.environ.get("FAST_RUA_MAX_TOTAL_TOKENS", "65536"))
        self.initial_prompt_length = 0
        self.capped_over_65k = False
        self.episode: Episode | None = None  # created when a run of the trajectory starts (run)
        self.end_reason: EndReason | None = None  # how the episode ended, once it has

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        started = time.monotonic()
        # the row's tool (EpisodeDataset), the only one verl's run then parses the answers for
        self.tool = self.tools[kwargs["extra_info"]["tool_selection"][0]]
        # a family may stop its episodes before the run's response length (its tool config's response_budget)
        self.response_budget = int(self.tool.config.get("response_budget") or self.response_length)

        # each run of the trajectory is an episode of its own, from the row's env args (EpisodeDataset), which the
        # tool closes however the run ends; a run whose episode was lost (a stateful one) cannot go on: the
        # trajectory starts over in a new episode, the lost run discarded
        for restart in range(self.MAX_RESTARTS + 1):
            self.episode, self.end_reason = Episode(json.loads(kwargs["extra_info"]["env"])), None
            try:
                output = await super().run(sampling_params, **kwargs)
                break
            except EpisodeLost as exc:
                if restart == self.MAX_RESTARTS:
                    raise
                logger.warning(
                    "TRAJECTORY_RESTART env=%s uid=%s restart=%d: %s",
                    self.episode.env_args,
                    self.episode.uid,
                    restart + 1,
                    exc,
                )
            finally:
                await self.tool.close(self.episode)

        # the reward is the environment's success; with reward_score set here verl calls no reward function, and the
        # extra info becomes the val-aux/<data_source>/<key> metrics
        output.reward_score = float(self.episode.success)
        sam3_s = await self.loop.run_in_executor(None, self._sam3_seconds, self.episode.record_dir)
        timing = self._timing(output, started, self.episode.timings, sam3_s)
        output.extra_fields["reward_extra_info"] = {
            "success": float(self.episode.success),
            "done": float(self.episode.done),
            "parse_failure": float(self.end_reason == EndReason.PARSE),
            "timing": timing,
        }
        output.extra_fields["capped_over_65k_trajs"] = float(self.capped_over_65k)

        # the episode's record for the val dumps and the evaluation's records, as a dict (verl ships extra_fields as
        # JSON); written only now: verl takes an empty extra_fields as the mark of the first generation
        output.extra_fields["episode"] = self.episode.record()

        # uid is the prompt's id, shared by the n trajectories of a group; global_steps is the training step (both from
        # verl's batch)
        record = {
            "env": self.episode.env_args,
            "task": self.tool.env_class.task_name(self.episode.env_args),
            "success": self.episode.success,
            "done": self.episode.done,
            "end_reason": self.end_reason.value,
            "num_chunks": self.episode.num_chunks,
            "executed_steps": len(self.episode.actions),
            "uid": kwargs["uid"],
            "step": int(kwargs["global_steps"]),
        }
        logger.warning("EPISODE_END %s", record)
        ProgressTracker.report_trajectory(record)

        return output

    @staticmethod
    def _timing(output, started: float, episode_timings: dict, sam3_s: float | None) -> dict:
        timing = {
            "vllm_s": float(output.metrics.generate_sequences),
            "tool_calls_s": float(output.metrics.tool_calls),
            "wall_s": time.monotonic() - started,
            **episode_timings,
        }
        if sam3_s is not None:
            timing["sam3_s"] = sam3_s
        return timing

    @staticmethod
    def _sam3_seconds(record_dir: str | None) -> float | None:
        if not record_dir:
            return None
        path = Path(record_dir) / "events.jsonl"
        if not path.exists():
            return None
        timed = legacy = 0.0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("kind") == "timing" and event.get("component") == "sam3":
                timed += float(event.get("duration_s", 0.0))
            elif event.get("kind") == "sam3":
                legacy += float(event.get("s", 0.0))
        return timed if timed else legacy

    async def _open_episode(self):
        return await self.tool.open(self.episode)

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Opens the episode and builds the system and first user message from its initial observation."""
        if agent_data.messages:
            raise ValueError(
                f"the dataset row carries a prompt; EpisodeDataset rows must not: {agent_data.messages[:1]}"
            )

        # the initial observation: the task instruction and the first frames
        content, result = await self._open_episode()
        self.episode.record_dir = result.get("record_dir", self.episode.record_dir)
        self.episode.timings.update(result.get("timing") or {})

        agent_data.image_data = []
        self._add_messages(
            agent_data,
            {
                "role": "system",
                "content": self.tool.system_prompt(
                    result, enable_thinking=self.apply_chat_template_kwargs.get("enable_thinking")
                ),
            },
            {"role": "user", "content": content},
        )

        # The internal environment-routing schema must never be rendered as a policy tool.
        state = await super()._handle_pending_state(agent_data, sampling_params)
        self.initial_prompt_length = len(agent_data.prompt_ids)
        if self.initial_prompt_length > self.max_total_tokens:
            raise RuntimeError(
                f"initial prompt has {self.initial_prompt_length} tokens, exceeding FAST_RUA total cap {self.max_total_tokens}"
            )
        prompt = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.prompt_ids)
        if any(name in prompt for name in self.tools):
            raise RuntimeError(f"the prompt renders a tool schema ({sorted(self.tools)}): no prompt may carry one")

        return state

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        # verl's response so far = every token after the initial prompt (the mask has one entry per such token, 1 for
        # generated, 0 for injected); _resume_generating left room in it, so the turn gets at least one token. A turn
        # may use all of the episode's remaining budget: there is no cap per turn.
        max_tokens = generation_token_budget(
            len(agent_data.prompt_ids),
            len(agent_data.response_mask),
            self.response_budget,
            self.max_total_tokens,
        )
        if max_tokens <= 0:
            self.capped_over_65k = True
            self.end_reason = EndReason.BUDGET
            logger.warning(
                "CAPPED_OVER_65K uid=%s total=%d response=%d cap=%d",
                self.episode.uid,
                len(agent_data.prompt_ids),
                len(agent_data.response_mask),
                self.max_total_tokens,
            )
            return AgentState.TERMINATED
        await super()._handle_generating_state(
            agent_data, {**sampling_params, "max_tokens": max_tokens}, ignore_termination
        )
        if self._truncate_to_total_cap(agent_data):
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        await self._log_turn(agent_data)

        # the state the base class returned is not used: the turn's outcome is read from what it left, in this order
        if len(agent_data.response_mask) >= self.response_budget:  # this turn used up the episode's token budget
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED

        if not agent_data.tool_calls:
            return await self._handle_missing_call(agent_data)

        return AgentState.PROCESSING_TOOLS

    def _truncate_to_total_cap(self, agent_data: AgentData) -> bool:
        """Defensive tail truncation if a backend still returns more than the configured total cap."""
        overflow = len(agent_data.prompt_ids) - self.max_total_tokens
        if overflow <= 0:
            return False
        agent_data.prompt_ids = agent_data.prompt_ids[: self.max_total_tokens]
        response_keep = max(0, self.max_total_tokens - self.initial_prompt_length)
        agent_data.response_mask = agent_data.response_mask[:response_keep]
        if agent_data.response_logprobs:
            agent_data.response_logprobs = agent_data.response_logprobs[:response_keep]
        if agent_data.response_topk_ids is not None:
            agent_data.response_topk_ids = agent_data.response_topk_ids[:response_keep]
            agent_data.response_topk_log_probs = agent_data.response_topk_log_probs[:response_keep]
        self.capped_over_65k = True
        logger.warning(
            "CAPPED_OVER_65K uid=%s overflow=%d total=%d response=%d cap=%d",
            self.episode.uid,
            overflow,
            self.max_total_tokens,
            response_keep,
            self.max_total_tokens,
        )
        return True

    async def _handle_missing_call(self, agent_data: AgentData) -> AgentState:
        try:
            await self.tool_parser.parse(agent_data.response_ids, [self.tool.tool_schema])
        except NoToolCall as exc:
            logger.warning(
                "PARSE_FAILURE env=%s error=%r answer_tail=%r",
                self.episode.env_args, str(exc), exc.answer[-self.LOG_TAIL_CHARS :],
            )
        self.end_reason = EndReason.PARSE
        return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        with simple_timer("tool_calls", agent_data.metrics):
            action = json.loads(agent_data.tool_calls[0].arguments)
            try:
                content, result = await self.tool.step(self.episode, action)
            except InvalidAction as exc:  # the block is not a valid action: the tool's reason
                logger.warning("PARSE_FAILURE env=%s error=%r", self.episode.env_args, str(exc))
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        self.episode.update(result)

        if self.episode.done:
            self.end_reason = EndReason.ENV
            return AgentState.TERMINATED

        return await self._resume_generating(agent_data, {"role": "user", "content": content})

    def _prompt_tool_schemas(self, agent_data: AgentData) -> list[dict[str, Any]]:
        # verl's are those of the tools the row selects (extra_info.tool_selection): a prompt of Fast-RUA's renders none
        return []

    async def _log_turn(self, agent_data: AgentData) -> None:
        """Writes the turn the model just generated as one JSON line in $FAST_RUA_LOG_DIR/turns_<pid>.jsonl: the episode's
        uid and env args, the turn and the text."""
        # the reasoning can be read while the episodes run; the val dump has it only at the end of a validation
        if os.environ.get("FAST_RUA_LOG_TURNS") == "0":  # FAST_RUA_LOG_TURNS='0' in the workers' environment turns it off
            return

        try:  # a diagnostic: it never ends an episode
            text = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.response_ids)
            record = {
                "time": round(time.time(), 1),
                "uid": self.episode.uid,
                "env": self.episode.env_args,
                "turn": self.episode.num_chunks,
                "text": text,
            }
            append_line(os.path.join(os.environ["FAST_RUA_LOG_DIR"], f"turns_{os.getpid()}.jsonl"), json.dumps(record))
        except Exception as exc:
            logger.warning("turn log failed: %r", exc)

    async def _resume_generating(self, agent_data: AgentData, message: dict, *additional: dict) -> AgentState:
        """Returns to GENERATING with one more user message (tokenized incrementally, mask 0), or ends the episode when
        the message does not fit the budget, keeping nothing of it."""
        messages = (message, *additional)
        merge_result, response_mask, response_logprobs = await self.ct_merge_context_msg(
            agent_data.messages,
            agent_data.messages + list(messages),
            agent_data.prompt_ids,
            agent_data.response_mask,
            agent_data.response_logprobs or None,
            tools=self._prompt_tool_schemas(agent_data),
        )
        if len(merge_result.token_ids) > self.max_total_tokens:
            self.capped_over_65k = True
            self.end_reason = EndReason.BUDGET
            logger.warning(
                "CAPPED_OVER_65K uid=%s merged_total=%d cap=%d",
                self.episode.uid,
                len(merge_result.token_ids),
                self.max_total_tokens,
            )
            return AgentState.TERMINATED
        if len(response_mask) >= self.response_budget:
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED

        self._add_messages(agent_data, *messages)
        agent_data.prompt_ids = merge_result.token_ids
        agent_data.response_mask = response_mask
        if agent_data.response_logprobs:
            agent_data.response_logprobs = response_logprobs or []
        if agent_data.response_topk_ids is not None:  # score centering: the message's tokens get placeholder heads
            agent_data.response_topk_ids, agent_data.response_topk_log_probs = (
                self.continuous_token_builder.align_response_topk(
                    merge_result,
                    agent_data.response_topk_ids,
                    agent_data.response_topk_log_probs,
                )
            )

        agent_data.user_turns += 1

        return AgentState.GENERATING

    @staticmethod
    def _add_messages(agent_data: AgentData, *messages: dict) -> None:
        """Adds ``messages`` to the conversation with their images, which the replica and the trainer pair with the
        messages' image tokens."""
        # every message enters the conversation here: one added elsewhere would come without its images
        agent_data.messages.extend(messages)

        for message in messages:
            if isinstance(message["content"], list):  # the system prompt is plain text
                agent_data.image_data.extend(
                    block["image"] for block in message["content"] if block.get("type") == "image"
                )
