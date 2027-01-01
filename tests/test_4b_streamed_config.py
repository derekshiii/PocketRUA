"""CPU unit tests for the 4B StreamedAdamW(bf16) memory-bounded RL config and engine hooks."""

from pathlib import Path

import pytest
import yaml

from fast_rua.trainer.config import PearFSDPEngineConfig

ROOT = Path(__file__).resolve().parents[1]
CFG_4B_65K = ROOT / "rl/configs/libero_qwen3_5_4b_recipeb_kl_cosine_65k.yaml"


def test_pear_fsdp_streamed_optimizer_defaults():
    cfg = PearFSDPEngineConfig()
    assert cfg.streamed_optimizer is False
    assert cfg.streamed_optimizer_dtype == "fp32"


def test_4b_65k_config_integrity_and_oom_guards():
    raw = yaml.safe_load(CFG_4B_65K.read_text(encoding="utf-8"))
    assert raw["model_recipe"] == "rl/models/qwen3_5_4b.sh"
    assert raw["data"]["train_files"] == "src/fast_rua/envs/rua_harness/configs/libero_all_train_0_39.json"
    assert raw["data"]["val_files"] == "src/fast_rua/envs/rua_harness/configs/libero_all_val.json"
    assert raw["data"]["max_prompt_length"] + raw["data"]["max_response_length"] == 65536
    assert raw["data"]["enable_thinking"] is False
    assert raw["cluster"]["libero_servers_per_node"] == 4
    assert raw["rollout"]["sessions_per_replica"] == 4

    ov = set(raw["hydra_overrides"])
    required = {
        "+actor_rollout_ref.actor.fsdp_config.streamed_optimizer=true",
        "+actor_rollout_ref.actor.fsdp_config.streamed_optimizer_dtype=bf16",
        "actor_rollout_ref.ref.fsdp_config.model_dtype=bf16",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=65536",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "trainer.v1.sampler.initial_state_sampling.suite_min_share=0.15",
        "+ray_kwargs.ray_init.runtime_env.env_vars.MALLOC_ARENA_MAX='2'",
    }
    missing = required - ov
    assert not missing, f"Missing required 4B overrides: {sorted(missing)}"


def test_streamed_adamw_rejects_invalid_state_dtype():
    torch = pytest.importorskip("torch")
    from fast_rua.trainer.engine import StreamedAdamW

    p = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    opt = torch.optim.AdamW([p], lr=1e-5, foreach=True)
    with pytest.raises(ValueError, match="streamed_optimizer_dtype"):
        StreamedAdamW(opt, state_dtype="int8")
