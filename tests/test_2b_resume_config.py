import importlib.util
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pocketrua_agent_loop", ROOT / "src/fast_rua/agent_loop/agent_loop.py")
agent_loop_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_loop_module)


def test_generation_token_budget_respects_both_caps():
    budget = agent_loop_module.generation_token_budget
    assert budget(1_000, 100, 53_248, 65_536) == 53_148
    assert budget(64_000, 100, 53_248, 65_536) == 1_536
    assert budget(65_536, 0, 53_248, 65_536) == 0
    assert budget(1_000, 53_248, 53_248, 65_536) == 0


def test_defensive_truncation_keeps_prompt_and_response_aligned():
    loop = object.__new__(agent_loop_module.PearAgentLoop)
    loop.max_total_tokens = 5
    loop.initial_prompt_length = 2
    loop.capped_over_65k = False
    loop.episode = SimpleNamespace(uid="test")
    data = SimpleNamespace(
        prompt_ids=list(range(8)),
        response_mask=[1] * 6,
        response_logprobs=[0.1] * 6,
        response_topk_ids=list(range(12)),
        response_topk_log_probs=[0.2] * 6,
    )
    assert loop._truncate_to_total_cap(data)
    assert data.prompt_ids == [0, 1, 2, 3, 4]
    assert data.response_mask == [1, 1, 1]
    assert data.response_logprobs == [0.1, 0.1, 0.1]
    assert data.response_topk_ids == [0, 1, 2]
    assert loop.capped_over_65k


def test_resume_config_restores_65k_and_checkpoint_policy():
    config = yaml.safe_load((ROOT / "rl/configs/libero_qwen3_5_2b_recipeb_resume30to50_65k.yaml").read_text())
    assert config["data"]["max_prompt_length"] + config["data"]["max_response_length"] == 65_536
    overrides = dict(line.split("=", 1) for line in config["hydra_overrides"])
    assert overrides["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == "65536"
    assert overrides["actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu"] == "65536"
    assert overrides["actor_rollout_ref.ref.log_prob_max_token_len_per_gpu"] == "65536"
    assert overrides["trainer.save_freq"] == "5"
    assert overrides["trainer.max_actor_ckpt_to_keep"] == "4"
