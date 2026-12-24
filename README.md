# PocketRUA: Preserving In-Context Adaptation on the Accuracy–Efficiency Frontier of Compact Robot-Use Agents

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF 0.8B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--0.8B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-0.8B)
[![HF 2B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--2B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-2B)
[![ModelScope 0.8B](https://img.shields.io/badge/ModelScope-PocketRUA--0.8B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B)
[![ModelScope 2B](https://img.shields.io/badge/ModelScope-PocketRUA--2B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-2B)

**PocketRUA** pushes the **accuracy–efficiency Pareto frontier** of real-time **Robot-Use Agents (RUAs)** using compact Vision-Language Models (**Qwen3.5-0.8B / 2B**) trained on commodity **2 × RTX 4090 (48 GiB)** workstations with 3D perception and code-as-action execution (`rua_harness`).

<p align="center">
  <img src="assets/figure1_teaser.png" width="100%" alt="PocketRUA teaser: LIBERO-PRO vs. model scale, RL compute, edge latency, and perturbation breakdown" />
</p>

> **Headline Results — Full 16-Suite LIBERO-PRO (`780` episodes, zero-leakage evaluation):**
> - **`PocketRUA-2B`** reaches **`73.08%` (`570/780`)** with **`1,183.16`** mean generated tokens/episode and **`10.61`** mean decision turns/episode (`parse_failures = 0`).
> - **`PocketRUA-0.8B`** reaches **`65.77%` (`513/780`)** with **`1,358.59`** mean generated tokens/episode and **`13.09`** mean decision turns/episode (`parse_failures = 0`).
> - Paired comparison (`2B − 0.8B`): **`+7.31 pp`** (exact McNemar **`p = 8.33e-05`**, task-cluster 95% CI `[+3.08, +11.67]` pp).

---

## Model Weights

| Model | Base Model | LIBERO-PRO *(780)* | Size | Hugging Face | ModelScope |
|---|---|---:|---:|---|---|
| **`PocketRUA-0.8B`** | `Qwen/Qwen3.5-0.8B` | **65.77%** *(513/780)* | 1.8 GiB | [Derekshiii/PocketRUA-0.8B](https://huggingface.co/Derekshiii/PocketRUA-0.8B) | [derekShi/PocketRUA-0.8B](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B) |
| **`PocketRUA-2B`** | `Qwen/Qwen3.5-2B` | **73.08%** *(570/780)* | 4.8 GiB | [Derekshiii/PocketRUA-2B](https://huggingface.co/Derekshiii/PocketRUA-2B) | [derekShi/PocketRUA-2B](https://www.modelscope.cn/models/derekShi/PocketRUA-2B) |

```bash
# Download from Hugging Face
hf download Derekshiii/PocketRUA-0.8B --local-dir ./checkpoints/PocketRUA-0.8B
hf download Derekshiii/PocketRUA-2B   --local-dir ./checkpoints/PocketRUA-2B

# Or from ModelScope
modelscope download --model derekShi/PocketRUA-0.8B --local_dir ./checkpoints/PocketRUA-0.8B
modelscope download --model derekShi/PocketRUA-2B   --local_dir ./checkpoints/PocketRUA-2B
```

---

## Method Overview

<p align="center">
  <img src="assets/figure2_overview.png" width="100%" alt="PocketRUA overview: (a) Compact RUA closed loop, (b) Stage 1 Reasoning SFT, (c) Stage 2 Suite-Balanced Clean-RL" />
</p>

1. **Intact Append-Only Context (`rua_harness`)**: Acts via concise non-thinking rationales + executable Python tool calls (`SAM3 + 3D`, `IK Motion`, `Gripper`) over an unmodified append-only history at inference (and throughout `2B` RL), preserving KV prefix caching (`>93%` reuse) and in-context failure recovery.
2. **Stage 1 — Multi-Embodiment Action-Reasoning SFT**: Assistant-only cross-entropy supervision (`enable_thinking=False`) over distilled rationales and tool calls across **LIBERO**, **RoboCasa365**, **RoboTwin 2.0**, and **RoboDojo** (frozen vision encoder, trainable hybrid GDN/Full-Attention VLM backbone).
3. **Stage 2 — Anti-Forgetting Suite-Balanced Clean-RL**: Colocated GRPO on strictly held-in `trial_id 0–39` states with a **per-suite sampling floor** (`suite_min_share=0.15`), **low-variance k3 KL anchor** (`kl_loss_coef=0.001`), **cosine LR decay** (`2.5e-6 → 5e-7`), **zero length penalty**, and hard total-sequence budget capping (`FAST_RUA_MAX_TOTAL_TOKENS=65536`) for stable training on 2 × 4090 GPUs. `PocketRUA-2B` trains and evaluates strictly append-only; `PocketRUA-0.8B` (`65.77%`) adds candidate-order shuffling (`shuffle_candidates=true`) and receipt-preserving visual folding (`context_mode=fold_receipt`, `limit=14`, `keep=12`) during RL training and evaluates append-only.

---

## Results: LIBERO-PRO 16-Suite (`780` Episodes)

Evaluated with `src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json` (`16` suites, `trial_id 45–49`, excluding the `4` tasks without simulator init states → `156 tasks × 5 trials = 780 episodes/model`), unified non-thinking native loop (`N=1`, `MAX_PROMPT=16384`, `MAX_RESPONSE=65536`, `enable_thinking=false`, `kernels=null`, `parse_failures=0`), strictly disjoint from RL training states (`trial_id 0–39`).

### 1. Overall & Perturbation Breakdown

| Model | Overall *(780)* | Swap *(200)* | Object *(195)* | Lan *(200)* | Task *(185)* | Mean Gen Tok/ep | Mean Turns/ep | Parse Fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PocketRUA-0.8B`** | **65.77%** *(513/780)* | 60.50% *(121/200)* | 68.21% *(133/195)* | 73.50% *(147/200)* | 60.54% *(112/185)* | 1,358.59 | 13.09 | 0 |
| **`PocketRUA-2B`** | **73.08%** *(570/780)* | **67.50%** *(135/200)* | **71.28%** *(139/195)* | **80.00%** *(160/200)* | **73.51%** *(136/185)* | **1,183.16** | **10.61** | 0 |

### 2. Per-Suite Breakdown (`16` Suites)

| Suite | Episodes | `PocketRUA-0.8B` | `PocketRUA-2B` |
|---|---:|---:|---:|
| `libero_10_lan` | 50 | 44.00% *(22/50)* | **54.00%** *(27/50)* |
| `libero_10_object` | 45 | 37.78% *(17/45)* | **46.67%** *(21/45)* |
| `libero_10_swap` | 50 | 26.00% *(13/50)* | **38.00%** *(19/50)* |
| `libero_10_task` | 45 | 37.78% *(17/45)* | **42.22%** *(19/45)* |
| `libero_goal_lan` | 50 | 72.00% *(36/50)* | **86.00%** *(43/50)* |
| `libero_goal_object` | 50 | 74.00% *(37/50)* | 74.00% *(37/50)* |
| `libero_goal_swap` | 50 | **62.00%** *(31/50)* | 60.00% *(30/50)* |
| `libero_goal_task` | 50 | 72.00% *(36/50)* | **74.00%** *(37/50)* |
| `libero_object_lan` | 50 | 84.00% *(42/50)* | **90.00%** *(45/50)* |
| `libero_object_object` | 50 | 72.00% *(36/50)* | **78.00%** *(39/50)* |
| `libero_object_swap` | 50 | 82.00% *(41/50)* | **96.00%** *(48/50)* |
| `libero_object_task` | 50 | 62.00% *(31/50)* | **88.00%** *(44/50)* |
| `libero_spatial_lan` | 50 | **94.00%** *(47/50)* | 90.00% *(45/50)* |
| `libero_spatial_object` | 50 | **86.00%** *(43/50)* | 84.00% *(42/50)* |
| `libero_spatial_swap` | 50 | 72.00% *(36/50)* | **76.00%** *(38/50)* |
| `libero_spatial_task` | 40 | 70.00% *(28/40)* | **90.00%** *(36/40)* |

---

## Repository Structure

```text
PocketRUA/
├── assets/                   # README figures (figure1_teaser.png, figure2_overview.png)
├── 3rdparty/                 # Upstream commit pins + patches for verl & LMCache
├── src/fast_rua/             # Core agent loop, trainer, rollout, eval, configs & token-cap guard
├── harness/                  # 3D perception & code-as-action execution harness (Apache-2.0)
├── sft/                      # Stage 1 SFT code & configs (0.8B / 2B / 4B)
├── rl/                       # Stage 2 Clean-RL configs, model recipes, and launchers (0.8B / 2B / 4B)
├── serving/                  # vLLM serving helpers
├── scripts/                  # Install, Ray cluster, checkpoint export & zero-leakage RL auditor
└── tests/                    # Unit tests (split, audit, safety, anti-forgetting, grounding-inv, isolation)
```

> **Note on import naming**: The Python package remains `fast_rua` under `src/fast_rua/` for compatibility with upstream patches and scripts.

---

## Reproduction Guide

The sections below cover the exact environments, splits, configs, commands, and verification gates for reproducing PocketRUA's **Stage 1 (Action-Reasoning SFT)**, **Stage 2 (Anti-Forgetting Suite-Balanced Clean-RL)**, and **Evaluation** results on a commodity **2 × RTX 4090 (48 GiB)** workstation.

### 1. Environments & Dependencies

Each runtime uses its own isolated Python environment (do **not** set global `CUDA_HOME` or mix `PYTHONPATH` across environments):

| Environment | Purpose | Default Location |
|---|---|---|
| SFT env | DeepSpeed ZeRO-2 SFT (`torch + transformers + fla + deepspeed + accelerate`) | `PYTHON_BIN=/path/to/sft/bin/python` |
| `verl` env | Online GRPO RL + vLLM rollout + patched `verl` / `LMCache` | `$WORK_DIR/envs/verl` |
| `rua_harness` env | Policy-side 3D perception & tool harness (`harness/requirements.txt`) | `$WORK_DIR/envs/rua_harness` |
| `bench-libero` env | CPU MuJoCo / robosuite / `liberopro` simulator | `harness/.venvs/bench-libero` |
| `sam3` env | Local SAM3 segmentation HTTP service | `$WORK_DIR/envs/sam3` |

Install the RL stack and LIBERO-PRO simulator:

```bash
export WORK_DIR=${WORK_DIR:-$PWD/work}

# 1. Patched verl + vLLM + CUDA runtime
WORK_DIR="$WORK_DIR" bash scripts/install.sh verl

# 2. LIBERO-PRO simulator venv and assets
bash harness/scripts/setup/setup_libero.sh
```

> **Note on `setup_libero.sh`**: Upstream `*_task` suites omit init files for 4 tasks (`NO_INIT_STATES`). Those tasks are already excluded in `src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json` (`156 tasks × 5 trials = 780 episodes`).

> **Note on FlashInfer JIT**: If your system `/usr/bin/nvcc` is older than the venv's CUDA toolkit (e.g., CUDA 12.0 vs. 13.0), launch standalone vLLM serving with `VLLM_USE_FLASHINFER_SAMPLER=0` and `CUDA_HOME=<venv>/nvidia/cu13`.

Download base weights into `./data/` (and see [sft/README.md](sft/README.md) for dataset links):

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir data/models/Qwen3.5-0.8B
hf download Qwen/Qwen3.5-2B   --local-dir data/models/Qwen3.5-2B
```

### 2. Zero-Leakage Data Splits & Unit Tests

Verify disjoint train/eval splits **before** starting RL:
- **RL train split**: `src/fast_rua/envs/rua_harness/configs/libero_all_train_0_39.json` (`trial_id 0–39` across all 4 suites).
- **LIBERO-400 eval**: `src/fast_rua/envs/rua_harness/configs/libero_all_val.json` (`trial_id 40–49`).
- **LIBERO-PRO-780 eval**: `src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json` (16 suites, `trial_id 45–49`, excluding 4 tasks without init states).

```bash
PYTHONPATH="$PWD/src:$PWD/harness/src" pytest -q \
  tests/test_clean039_split.py \
  tests/test_clean039_audit.py \
  tests/test_rl_anti_forgetting.py \
  tests/test_rl_safety.py \
  tests/test_rl_metrics.py \
  tests/test_grounding_inv.py \
  tests/test_worktree_import_isolation.py \
  tests/test_2b_resume_config.py
```

### 3. Stage 1 — Action-Reasoning SFT

All SFT runs use assistant-only cross-entropy supervision (`enable_thinking=False`, frozen ViT, `gradient_checkpointing=1`).

#### 3.1 Qwen3.5-0.8B Recipe B (Full Multi-Embodiment Reasoning, 2 epochs)

```bash
# 25,860 train / 284 val turns, global_batch=16, lr=1e-5, max_length=65536 (3,234 steps)
CUDA_VISIBLE_DEVICES=0,1 PYTHON_BIN=/path/to/sft/bin/python \
MODEL_PATH=data/models/Qwen3.5-0.8B \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning \
OUTPUT_DIR=runs/sft-0.8b-recipeb \
CONFIG=sft/configs/qwen3_5_0.8b_recipeb.yaml \
  bash sft/scripts/run_sft_qwen35.sh 0.8B
```

*(For the `0.8B Action-Only` baseline: use `DATA_DIR=data/Fast-RUA-SFT-Action` and `CONFIG=sft/configs/qwen3_5_0.8b.yaml`.)*

#### 3.2 Qwen3.5-2B Recipe B (`<= 32k` Reasoning, 2-Stage Fresh-Optimizer Schedule)

Filter `Fast-RUA-SFT-Action-Reasoning` to sequences `<= 32,768` tokens (`24,849` train / `242` val turns), then run Epoch 1 followed by Epoch 2 with a fresh optimizer (`lr=4e-6`, `warmup_ratio=0.05`):

```bash
# Stage 1 (Epoch 1, lr=1e-5, DeepSpeed ZeRO-2 + CPU offload; set NPROC_PER_NODE=1 on a single 4090)
MODEL_PATH=data/models/Qwen3.5-2B \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning-le32k \
OUTPUT_DIR=runs/sft-2b-recipeb-ep1 \
CONFIG=sft/configs/qwen3_5_2b_recipeb_ep1.yaml \
  bash sft/scripts/run_sft_qwen35.sh 2B

# Stage 2 (Epoch 2, fresh optimizer, lr=4e-6)
MODEL_PATH=runs/sft-2b-recipeb-ep1/checkpoint-1554 \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning-le32k \
OUTPUT_DIR=runs/sft-2b-recipeb-ep2 \
CONFIG=sft/configs/qwen3_5_2b_recipeb_ep2.yaml \
  bash sft/scripts/run_sft_qwen35.sh 2B
```

*(Optional 4B Recipe B configs are provided at `sft/configs/qwen3_5_4b_recipeb_ep{1,2}.yaml`.)*

### 4. Stage 2 — Anti-Forgetting Suite-Balanced Clean-RL

#### 4.1 Start SAM3 Service (shared across training & evaluation)

```bash
SAM3_PYTHON=$WORK_DIR/envs/sam3/bin/python \
SAM3_CHECKPOINT_PATH=$WORK_DIR/models/sam3/sam3.pt \
  bash harness/scripts/sam3_service.sh start 0 18300
```

#### 4.2 Qwen3.5-0.8B Clean-RL (50 updates, `2 × RTX 4090`)

The reported **`PocketRUA-0.8B` (`65.77%`, `513/780` on LIBERO-PRO-780)** uses `libero_qwen3_5_0_8b_grounding_inv.yaml`:
- Tool config: `src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_grounding_inv.yaml` (`shuffle_candidates: true`, `processes_per_server: 3`, `context_mode: fold_receipt`, `visual_limit: 14`, `visual_keep: 12`).
- Actor memory settings: `ppo_max_token_len_per_gpu=65536`, `ppo_micro_batch_size_per_gpu=2` (matched by default `FAST_RUA_MAX_TOTAL_TOKENS=65536`).
- Optimization: `suite_min_share=0.15`, `suite_window=32`, `low_var_kl` `β=1e-3`, cosine LR `2.5e-6 → 5e-7`, 5% warmup.

```bash
# Terminal 1: Ray hybrid head
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=8 bash scripts/start_ray_node.sh hybrid

# Terminal 2: 50-update grounding-invariance GRPO (PocketRUA-0.8B 65.77% recipe; add DRY_RUN=1 to inspect)
MODEL=$PWD/runs/sft-0.8b-recipeb/checkpoint-3234 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_0_8b_grounding_inv.yaml \
RUN=$PWD/runs/pocketrua_08b_rl50 \
RUA_HARNESS_SERVER_N=8 \
  bash rl/scripts/run_rl_libero.sh
```

*(For the strictly append-only `0.8B` baseline without candidate shuffling or visual folding, swap `CONFIG` to `rl/configs/libero_qwen3_5_0_8b_clean_kl_cosine_0_39.yaml`.)*

#### 4.3 Qwen3.5-2B Recipe B Clean-RL (0 → 30 → 50 → 60 updates, `2 × RTX 4090`)

Key stability settings for 2B on 2 × 48 GiB GPUs:
- `LIBERO_SERVERS_PER_NODE=4`, `SESSIONS_PER_REPLICA=4`, `OBJECT_STORE_GB=16`, `ppo_micro_batch_size_per_gpu=1`.
- Steps `0–30`: `rl/configs/libero_qwen3_5_2b_recipeb_kl_cosine_0_39.yaml` (`81,920` per-GPU cap).
- Steps `30–50` and `50–60`: resume with `resume30to50_65k.yaml` / `resume50to60_65k.yaml` under the hard `65,536` total-sequence cap (`12,288` prompt + `53,248` response, enforced by `FAST_RUA_MAX_TOTAL_TOKENS=65536` in `src/fast_rua/agent_loop/agent_loop.py`).

```bash
# Terminal 1: Ray hybrid head (4 LIBERO servers)
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=4 OBJECT_STORE_GB=16 \
  PORT=6381 bash scripts/start_ray_node.sh hybrid

# Terminal 2: Initial run (steps 0 -> 30+; add DRY_RUN=1 to inspect)
MODEL=$PWD/runs/sft-2b-recipeb-ep2/checkpoint-1554 \
RUN=$PWD/runs/pocketrua_2b_rl \
  bash rl/scripts/run_2b_recipeb_rl.sh

# Optional resume (steps 30 -> 50 under strict 65,536 cap)
MODEL=$PWD/runs/sft-2b-recipeb-ep2/checkpoint-1554 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_2b_recipeb_resume30to50_65k.yaml \
RUN=$PWD/runs/pocketrua_2b_rl \
  bash rl/scripts/run_2b_recipeb_rl.sh \
  trainer.resume_mode=resume_path trainer.resume_from_path=$PWD/runs/pocketrua_2b_rl/ckpt/global_step_30

# Optional extension (steps 50 -> 60 under strict 65,536 cap)
MODEL=$PWD/runs/sft-2b-recipeb-ep2/checkpoint-1554 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_2b_recipeb_resume50to60_65k.yaml \
RUN=$PWD/runs/pocketrua_2b_rl \
  bash rl/scripts/run_2b_recipeb_rl.sh \
  trainer.resume_mode=resume_path trainer.resume_from_path=$PWD/runs/pocketrua_2b_rl/ckpt/global_step_50
```

> **Note on prompt wording**: Our internal `2B` and `0.8B` grounding-invariance RL runs carried a minor text wording edit in `harness/prompts/libero_concise/` (`"at most 14 in all; keeping 12"`). Runtime context behavior is controlled explicitly by `tool_config` (`context_mode: append_only` by default for `2B` and all evaluation configs; `context_mode: fold_receipt` with `visual_limit: 14`, `visual_keep: 12` in `tool_config_libero_gso_grounding_inv.yaml` for `0.8B` RL training). This open-source release keeps the upstream `"at most 20 in all"` prompt text so prompts stay consistent across SFT data, `0.8B`, and `2B`.

#### 4.4 Audit & Export Checkpoints

```bash
# Audit zero-leakage (max trial_id <= 39), entropy > 0.15, parse_failure == 0, kl, grad_norm
python3 scripts/audit_clean_rl.py runs/pocketrua_2b_rl 50 --final

# Merge FSDP shard into standalone HuggingFace format
bash scripts/export_checkpoint.sh runs/pocketrua_2b_rl/ckpt/global_step_50 runs/exported_2b_step50
```

### 5. Evaluation

```bash
# PocketRUA-2B: LIBERO-400 (trials 40–49)
MODEL=$PWD/runs/exported_2b_step50 STEP=50 bash rl/scripts/eval_2b_recipeb_rl.sh

# PocketRUA-2B: Full 16-suite LIBERO-PRO-780 (trials 45–49, 156 valid tasks; add DRY_RUN=1 to inspect)
MODEL=$PWD/runs/exported_2b_step50 STEP=50 \
EPISODES=src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json \
  bash rl/scripts/eval_2b_recipeb_rl.sh

# PocketRUA-0.8B: Full 16-suite LIBERO-PRO-780 (append-only evaluation, candidate shuffling off)
MODEL=$PWD/runs/exported_08b_step50 STEP=50 \
MODEL_FILE=$PWD/rl/models/qwen3_5_0_8b.sh \
TOOL_CONFIG=$PWD/src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_grounding_inv_append_only.yaml \
EPISODES=src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json \
  bash rl/scripts/eval_2b_recipeb_rl.sh
```

---

## Acknowledgements

We gratefully acknowledge the following works, open-source repositories, models, and benchmarks:

- **Fast-RUA**: Yanjiang Guo, Haodong Yan, Zhide Zhong, Tun Ban, Xiang Ji, Chenxin Liu, Yichen Liu, Qingzhou Lu, Yibo Ma, Chengming Shi, Qingyuan Yang, Puzhen Yuan, Shunkai Zhou, Xiang Zhu, Haoang Li, and Jianyu Chen. *Fast-RUA: Post-Training a Real-Time Robot-Use Agent*. arXiv:2612.06021, 2026. ([arXiv](https://arxiv.org/abs/2612.06021), [GitHub](https://github.com/roboterax/Fast-RUA))
- **Qwen3.5**: Base vision-language models `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`.
- **PEAR**: MIT HAN Lab. ([GitHub](https://github.com/mit-han-lab/pear))
- **HexaShell**: HexaFuture. ([GitHub](https://github.com/HexaFuture/HexaShell))
- **PyRUA-Lean** and **RPent**: See [harness/NOTICE](harness/NOTICE) for attribution details.
- **SAM3**: Meta (local segmentation service; weights not bundled).
- **Simulators & Benchmarks**: LIBERO / LIBERO-PRO, RoboCasa365, RoboTwin 2.0, RoboDojo, and RoboLab-120 (see [harness/NOTICE](harness/NOTICE) and [harness/THIRD_PARTY_VERSIONS.md](harness/THIRD_PARTY_VERSIONS.md)).

## License

This repository is released under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
