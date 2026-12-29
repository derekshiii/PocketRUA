# PocketRUA Online Reinforcement Learning (`rl/`)

Online GRPO RL (`N=8` rollouts per initial state, terminal `1`/`0` completion reward) across all four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) over the `src/fast_rua/` RL engine and `harness/` 3D perception & control interface.

## Configs, Scripts & Model Recipes
- `configs/libero_qwen3_5_0_8b_grounding_inv.yaml`: **PocketRUA-0.8B (`65.77%` PRO-780 / `72.9%` LIBERO-2000)** strictly append-only Clean-RL recipe (`0–39` split, `shuffle_candidates: false`, `context_mode: append_only`, `low_var_kl` `0.001`, cosine LR `2.5e-6 → 5e-7`, 15% suite floor, `ppo_max_token_len_per_gpu=65536`, `mb=2`).
- `configs/libero_qwen3_5_0_8b_clean_kl_cosine_0_39.yaml`: Append-only `0.8B` Clean-RL baseline (`0–39` split, `81920` per-GPU cap).
- `configs/libero_qwen3_5_2b_recipeb_kl_cosine_0_39.yaml` + `resume30to50_65k.yaml` / `resume50to60_65k.yaml`: **PocketRUA-2B (`73.08%`)** strictly append-only Clean-RL recipe (`0–39` split, hard `FAST_RUA_MAX_TOTAL_TOKENS=65536` cap on resume).
- `configs/libero_qwen3_5_4b_recipeb_kl_cosine_0_39.yaml`: Optional `4B` Recipe B Clean-RL config.
- `configs/hardware/rtx4090.yaml`: `2 × RTX 4090 (48 GiB)` colocate preset (`TP1`, `FSDP2`, `sdpa`, offload).
- `models/{qwen3_5_0_8b,qwen3_5_2b,qwen3_5_4b}.sh`: Model recipe loaders; override with `MODEL_FILE=...` or `FAST_RUA_MODEL_RECIPE=...`.
- `scripts/run_rl_libero.sh`: Generic YAML-driven online GRPO launcher (`CONFIG=...`).
- `scripts/run_2b_recipeb_rl.sh`: Portable `PocketRUA-2B` launcher (sets `OBJECT_STORE_GB=16`, `FAST_RUA_MAX_TOTAL_TOKENS`).
- `scripts/eval_2b_recipeb_rl.sh` / `scripts/eval_libero.sh`: Evaluation launchers on LIBERO-400 / LIBERO-PRO-780.
- `scripts/_launch_grpo.sh`, `scripts/env_paths.sh`, `scripts/worktree_env.sh`, `scripts/libero_profile.sh`, `scripts/start_rollout_node.sh`: Shared Ray/verl helpers.
