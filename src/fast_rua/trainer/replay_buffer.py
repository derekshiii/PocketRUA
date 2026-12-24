from collections import Counter, defaultdict

import numpy as np
import transfer_queue as tq
from transfer_queue import KVBatchMeta

from fast_rua.trainer.initial_state_sampling import InitialStateSampling, _suite_from_key, initial_state_key
from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync
from verl.utils import tensordict_utils as tu


class PearReplayBuffer(ReplayBufferAsync):
    """verl's asynchronous replay buffer under caps on the sessions in flight, overall and by tool, which also reports
    the pass rates of the groups it judges."""

    # the status of a restored prompt group that waits for room under the session cap, next to verl's own statuses
    QUEUED_STATUS = "queued"

    def __init__(
        self,
        *,
        rollout_n: int,
        max_inflight_sessions: int | None,
        max_inflight_sessions_by_tool: dict[str, int] | None,
        max_refill_batches: int = 4,
        initial_state_sampling: InitialStateSampling | None = None,
        **replay_buffer_kwargs,
    ) -> None:
        if not isinstance(max_refill_batches, int) or max_refill_batches <= 0:
            raise ValueError("max_refill_batches must be a positive integer")
        # set before the parent's constructor, which validates them (_validate_mode_config)
        self.rollout_n = rollout_n
        self.max_inflight_sessions = max_inflight_sessions
        self.max_inflight_sessions_by_tool = dict(max_inflight_sessions_by_tool or {})
        self.max_refill_batches = max_refill_batches
        self.initial_state_sampling = initial_state_sampling
        super().__init__(**replay_buffer_kwargs)

        # partition_id => {prompt_key: the tools its row selects}, which the session cap per tool counts it under
        self.prompt_tool_selections: dict[str, dict[str, list[str] | None]] = defaultdict(dict)
        self.prompt_data_sources: dict[str, dict[str, str | None]] = defaultdict(dict)
        self.prompt_group_rates: dict[str, dict[str, float]] = defaultdict(dict)
        self.known_data_sources: dict[str, set[str]] = defaultdict(set)
        self._last_selected_uids: dict[str, list[str]] = {}
        # pass rates of the groups judged since the last sample(), each with the tools its row selects
        self._group_pass_rates: dict[str, list[tuple[float, list[str] | None]]] = defaultdict(list)
        self._group_data_sources: dict[str, list[str | None]] = defaultdict(list)
        self._group_diagnostics: dict[str, list[dict]] = defaultdict(list)
        self.prompt_initial_states: dict[str, str | None] = {}
        self._reset_refill_budget()

    def set_known_data_sources(self, partition_id: str, data_sources: list[str] | set[str]) -> None:
        self.known_data_sources[partition_id].update(str(ds) for ds in data_sources if ds is not None)

    def _reset_refill_budget(self) -> None:
        self._refill_batches_used = 0
        self._refill_prompts = 0
        self._refill_zero_attempts = 0
        self._refill_cap_hit = False
        self._sample_target = 0
        self._in_sample = False
        self._wait_session_active = False

    def _validate_mode_config(self) -> None:
        if self.max_inflight_sessions is not None and self.max_inflight_sessions < self.rollout_n:
            raise ValueError("max_inflight_sessions must fit at least one rollout group")
        if self.max_inflight_sessions_by_tool and self.max_inflight_sessions is None:
            raise ValueError("max_inflight_sessions_by_tool caps tools within max_inflight_sessions, which it requires")

    def wait_for_sampleable(self, global_steps: int, partition_id: str, target_count: int) -> tuple[set[str], dict]:
        # Separate-async switchover can wait before sample(); both calls must share one refill budget.
        if not self._in_sample and not self._wait_session_active:
            self._reset_refill_budget()
        self._sample_target = target_count
        self._wait_session_active = True
        return super().wait_for_sampleable(global_steps, partition_id, target_count)

    def sample(self, global_steps: int, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
        if not self._wait_session_active:
            self._reset_refill_budget()
        self._sample_target = batch_size
        self._in_sample = True
        try:
            batch, metrics = super().sample(global_steps, partition_id, batch_size)
        finally:
            self._in_sample = False
            self._wait_session_active = False
        metrics.update(self._pass_rate_metrics(partition_id))
        if partition_id == "train":
            metrics.update(self._actor_batch_suite_metrics(partition_id))
        if self.initial_state_sampling is not None and partition_id == "train":
            metrics.update(
                {
                    f"training/initial_state_sampling/{name}": value
                    for name, value in self.initial_state_sampling.metrics().items()
                }
            )

        return batch, metrics

    def _select_prompt_uids(
        self, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
        selected_uids, partition_snapshot, prompt_global_steps_snapshot = super()._select_prompt_uids(
            partition_id, sampleable_keys, batch_size
        )
        if not hasattr(self, "_last_selected_uids"):
            self._last_selected_uids = {}
        self._last_selected_uids[partition_id] = list(selected_uids)
        return selected_uids, partition_snapshot, prompt_global_steps_snapshot

    def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
        super()._clear_groups(partition_id, uids)
        if hasattr(self, "prompt_group_rates") and partition_id in self.prompt_group_rates:
            for uid in uids:
                self.prompt_group_rates[partition_id].pop(uid, None)
        if hasattr(self, "prompt_data_sources") and partition_id in self.prompt_data_sources:
            for uid in uids:
                self.prompt_data_sources[partition_id].pop(uid, None)

    def _sync_metadata_from_transfer_queue(self) -> None:
        self.prompt_tool_selections.clear()
        if hasattr(self, "prompt_data_sources"):
            self.prompt_data_sources.clear()
        self.prompt_initial_states.clear()
        super()._sync_metadata_from_transfer_queue()
        if self.initial_state_sampling is not None:
            self.initial_state_sampling.observed_uids.intersection_update(self.prompt_initial_states)

    def _track_prompt(self, partition_id: str, key: str, tag: dict) -> None:
        self.prompt_tool_selections[partition_id][key] = tag.get("tool_selection")
        ds = tag.get("data_source") or _suite_from_key(tag.get("initial_state_key"))
        if ds is not None and hasattr(self, "prompt_data_sources"):
            ds_str = str(ds)
            self.prompt_data_sources[partition_id][key] = ds_str
            self.known_data_sources[partition_id].add(ds_str)
        if self.initial_state_sampling is not None and partition_id == "train":
            self.prompt_initial_states[key] = tag.get("initial_state_key")
        # not generating, so outside the in-flight count: the refill sends it under the cap
        if tag["status"] != self.QUEUED_STATUS:
            super()._track_prompt(partition_id, key, tag)

    def _on_group_judged(self, partition_id: str, uid: str, values: list[float]) -> None:
        if (
            partition_id == "train"
            and self.initial_state_sampling is not None
            and uid in self.initial_state_sampling.observed_uids
        ):
            # A finished group retained in the checkpoint may be classified again after resume. Its rewards
            # already contributed to the saved run's metrics as well as the initial-state feedback.
            return
        tool_selection = self.prompt_tool_selections[partition_id].get(uid)
        rate = float(np.mean(values))
        self._group_pass_rates[partition_id].append((rate, tool_selection))
        ds = getattr(self, "prompt_data_sources", {}).get(partition_id, {}).get(uid)
        if ds is None:
            ds = _suite_from_key(self.prompt_initial_states.get(uid))
        if hasattr(self, "_group_data_sources"):
            self._group_data_sources[partition_id].append(ds)
        if hasattr(self, "prompt_group_rates"):
            self.prompt_group_rates[partition_id][uid] = rate
            if ds is not None:
                self.known_data_sources[partition_id].add(ds)
        if partition_id == "train":
            keys = [key for key in self.partitions[partition_id] if key.split("_")[0] == uid]
            if keys:
                data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["extra_fields"])
                for value in data["extra_fields"]:
                    extra_fields = getattr(value, "data", value)
                    info = extra_fields.get("reward_extra_info", {}) if isinstance(extra_fields, dict) else {}
                    self._group_diagnostics[partition_id].append(info)
        if self.initial_state_sampling is not None and partition_id == "train":
            key = self.prompt_initial_states.get(uid)
            if key is None:
                # In-flight groups restored from a checkpoint made before this feature have no identity tag yet.
                prompt = tq.kv_batch_get(keys=[uid], partition_id=partition_id, select_fields=["extra_info"])
                key = initial_state_key(tu.get(prompt, "extra_info")[0])
                self.prompt_initial_states[uid] = key
            self.initial_state_sampling.observe(uid, key, values, rollout_n=self.rollout_n)

    def _terminal_eviction_reasons(self, global_steps, partition_id):
        reasons = super()._terminal_eviction_reasons(global_steps, partition_id)
        if partition_id == "train" and self.filter_groups_metric is not None:
            if self._refill_batches_used >= self.max_refill_batches:
                self._refill_cap_hit = True
            if self._refill_cap_hit:
                # Bounded fallback: keep degenerate finished groups sampleable so the step can finish and fail the
                # smoke gate visibly. Failed groups still cannot supply trajectories and remain evictable.
                stale_uids, _dapo_uids, failed_uids, dapo_counts = reasons
                return stale_uids, set(), failed_uids, dapo_counts
        return reasons

    def _refill_within_budget(self, count: int, **kwargs) -> int:
        if count <= 0 or self.refill_fn is None:
            return 0
        batch_size = self.gen_batch_size or 1
        remaining = self.max_refill_batches - self._refill_batches_used
        allowed = min(count, remaining * batch_size)
        if allowed <= 0:
            self._refill_cap_hit = True
            return 0
        submitted = int(self.refill_fn(allowed, **kwargs))
        if submitted <= 0:
            self._refill_zero_attempts += 1
            self._refill_cap_hit = self._refill_zero_attempts >= self.max_refill_batches
            return 0
        self._refill_zero_attempts = 0
        self._refill_prompts += submitted
        self._refill_batches_used += (submitted + batch_size - 1) // batch_size
        self._refill_cap_hit = submitted < allowed or self._refill_batches_used >= self.max_refill_batches
        return submitted

    def _refill_evicted(self, evicted_uids: set[str]) -> None:
        # with a session cap, finished and evicted groups alike free room that _refill_free_room refills up to the cap
        if self.max_inflight_sessions is None:
            self._refill_within_budget(len(evicted_uids))

    def _refill_free_room(self, partition_id: str) -> bool:
        if partition_id == "train" and self._refill_cap_hit:
            inflight = len(self.pending_keys[partition_id]) + len(self.running_keys[partition_id])
            if not inflight and len(self.finished_keys[partition_id]) < self._sample_target:
                raise RuntimeError(
                    "DAPO refill cap reached without enough sampleable groups: "
                    f"cap={self.max_refill_batches}, refilled_prompts={self._refill_prompts}, "
                    f"zero_submission_attempts={self._refill_zero_attempts}, "
                    f"finished={len(self.finished_keys[partition_id])}, target={self._sample_target}"
                )
            return False
        if self.max_inflight_sessions is None or partition_id == "val":
            return False

        free_groups = (self.max_inflight_sessions - self._inflight_sessions(partition_id)) // self.rollout_n
        refill_kwargs = {}
        if self.max_inflight_sessions_by_tool:  # each capped tool's room, which the refill fits its groups in
            refill_kwargs["free_sessions_by_tool"] = {
                tool: cap - self._inflight_sessions(partition_id, tool)
                for tool, cap in self.max_inflight_sessions_by_tool.items()
            }

        # a refill with no prompts left (a one-pass dataloader) submits nothing: sample and wait as uncapped
        return self._refill_within_budget(free_groups, **refill_kwargs) > 0

    def _inflight_sessions(self, partition_id: str, tool: str | None = None) -> int:
        """Sessions still generating: those of a pending or running group without a stored trajectory (with ``tool``,
        of the groups whose rows select it)."""
        stored_session_n = Counter(
            uid for uid, _ in {tuple(key.split("_")[:2]) for key in self.partitions[partition_id]}
        )
        # a restored group is pending with the sessions it stored before the checkpoint
        inflight_uids = self.pending_keys[partition_id] | self.running_keys[partition_id]
        if tool is not None:
            tool_selections = self.prompt_tool_selections[partition_id]
            inflight_uids = {uid for uid in inflight_uids if tool in (tool_selections.get(uid) or ())}

        return sum(self.rollout_n - stored_session_n[uid] for uid in inflight_uids)

    def _pass_rate_metrics(self, partition_id: str) -> dict:
        """The DAPO metric's per-group mean over the groups judged since the last sample, for a 0/1 reward: the
        policy's pass rate on this step's prompts (avg@n), also over each tool's groups (avg@n/<tool>), and the share of
        groups it never or always solved (what the filter evicts)."""
        group_pass_rates = self._group_pass_rates.pop(partition_id, [])
        group_data_sources = self._group_data_sources.pop(partition_id, []) if hasattr(self, "_group_data_sources") else []
        metrics = {}
        if self.initial_state_sampling is not None and partition_id == "train":
            metrics.update(
                {
                    f"training/initial_state_sampling/{name}": value
                    for name, value in self.initial_state_sampling.pass_rate_metrics(
                        [rate for rate, _ in group_pass_rates], rollout_n=self.rollout_n
                    ).items()
                }
            )
        if not group_pass_rates:
            return metrics

        rates = np.array([rate for rate, _ in group_pass_rates])
        prefix = self._metrics_prefix(partition_id)
        diagnostics = self._group_diagnostics.pop(partition_id, [])
        metrics.update(
            {
                f"{prefix}/filter_groups/avg@n": float(rates.mean()),
                f"{prefix}/filter_groups/passrate/zero": float((rates <= 0.0).mean()),
                f"{prefix}/filter_groups/passrate/one": float((rates >= 1.0).mean()),
                f"{prefix}/filter_groups/non_degenerate_group_ratio": float(((rates > 0.0) & (rates < 1.0)).mean()),
                f"{prefix}/filter_groups/refill_batches": self._refill_batches_used,
                f"{prefix}/filter_groups/refill_prompts": self._refill_prompts,
                f"{prefix}/filter_groups/refill_zero_submission_attempts": self._refill_zero_attempts,
                f"{prefix}/filter_groups/refill_cap_hit": float(self._refill_cap_hit),
            }
        )
        if diagnostics:
            metrics[f"{prefix}/rollout/parse_failure_rate"] = float(
                np.mean([float(info.get("parse_failure", 0.0)) for info in diagnostics])
            )
            timing = [info.get("timing", {}) for info in diagnostics]
            vllm_s = sum(float(row.get("vllm_s", 0.0)) for row in timing)
            tool_s = sum(float(row.get("tool_calls_s", 0.0)) for row in timing)
            sam3_s = sum(float(row.get("sam3_s", 0.0)) for row in timing)
            mujoco_s = sum(float(row.get("simulator_s", 0.0)) for row in timing)
            total_s = vllm_s + tool_s
            overlap_s = max(0.0, sam3_s + mujoco_s - tool_s)
            metrics.update(
                {
                    f"{prefix}/rollout/timing/vllm_s": vllm_s,
                    f"{prefix}/rollout/timing/tool_calls_s": tool_s,
                    f"{prefix}/rollout/timing/sam3_client_s": sam3_s,
                    f"{prefix}/rollout/timing/mujoco_s": mujoco_s,
                    f"{prefix}/rollout/timing/mujoco_wait_s": sum(
                        float(row.get("simulator_wait_s", 0.0)) for row in timing
                    ),
                    f"{prefix}/rollout/timing/overlap_s": overlap_s,
                    f"{prefix}/rollout/timing/vllm_share": vllm_s / total_s if total_s else 0.0,
                    f"{prefix}/rollout/timing/sam3_client_share": sam3_s / total_s if total_s else 0.0,
                    f"{prefix}/rollout/timing/mujoco_share": mujoco_s / total_s if total_s else 0.0,
                    f"{prefix}/rollout/timing/overlap_share": overlap_s / total_s if total_s else 0.0,
                    f"{prefix}/rollout/timing/other_share": (
                        max(0.0, tool_s - sam3_s - mujoco_s) / total_s if total_s else 0.0
                    ),
                }
            )

        for tool in sorted({tool for _, tool_selection in group_pass_rates for tool in tool_selection or ()}):
            tool_rates = [rate for rate, tool_selection in group_pass_rates if tool in (tool_selection or ())]
            metrics[f"{prefix}/filter_groups/avg@n/{tool}"] = float(np.mean(tool_rates))

        if len(group_data_sources) == len(group_pass_rates):
            all_sources = set(getattr(self, "known_data_sources", {}).get(partition_id, set())) | {
                ds for ds in group_data_sources if ds is not None
            }
            for ds in sorted(all_sources):
                ds_rates = np.array(
                    [rate for (rate, _), src in zip(group_pass_rates, group_data_sources) if src == ds],
                    dtype=float,
                )
                if len(ds_rates):
                    metrics[f"{prefix}/filter_groups/avg@n/{ds}"] = float(ds_rates.mean())
                    metrics[f"{prefix}/filter_groups/non_degenerate_ratio/{ds}"] = float(
                        ((ds_rates > 0.0) & (ds_rates < 1.0)).mean()
                    )

        return metrics

    def _actor_batch_suite_metrics(self, partition_id: str) -> dict:
        """Per-suite group counts and non-degenerate shares actually entering the actor update batch."""
        selected_uids = getattr(self, "_last_selected_uids", {}).pop(partition_id, [])
        if not selected_uids:
            return {}

        prefix = self._metrics_prefix(partition_id)
        ds_map = getattr(self, "prompt_data_sources", {}).get(partition_id, {})
        rate_map = getattr(self, "prompt_group_rates", {}).get(partition_id, {})

        selected_sources: list[str | None] = []
        selected_effective: list[bool] = []
        for uid in selected_uids:
            ds = ds_map.get(uid) or _suite_from_key(self.prompt_initial_states.get(uid))
            rate = rate_map.get(uid)
            selected_sources.append(ds)
            selected_effective.append(rate is not None and 0.0 < rate < 1.0)
            if hasattr(self, "prompt_group_rates"):
                self.prompt_group_rates[partition_id].pop(uid, None)
            if hasattr(self, "prompt_data_sources"):
                self.prompt_data_sources[partition_id].pop(uid, None)

        n_selected = len(selected_uids)
        metrics: dict[str, float] = {
            f"{prefix}/actor_batch/groups": float(n_selected),
            f"{prefix}/actor_batch/non_degenerate_group_ratio": sum(selected_effective) / n_selected,
        }
        all_sources = set(getattr(self, "known_data_sources", {}).get(partition_id, set())) | {
            ds for ds in selected_sources if ds is not None
        }
        for ds in sorted(all_sources):
            ds_idxs = [i for i, src in enumerate(selected_sources) if src == ds]
            eff_count = sum(1 for i in ds_idxs if selected_effective[i])
            metrics[f"{prefix}/actor_batch/suite_group_count/{ds}"] = float(len(ds_idxs))
            metrics[f"{prefix}/actor_batch/suite_group_share/{ds}"] = len(ds_idxs) / n_selected
            metrics[f"{prefix}/actor_batch/suite_non_degenerate_count/{ds}"] = float(eff_count)
            metrics[f"{prefix}/actor_batch/suite_effective_group_share/{ds}"] = eff_count / n_selected
        return metrics
