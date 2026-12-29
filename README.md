# PocketRUA: Preserving In-Context Adaptation on the Accuracy–Efficiency Frontier of Compact Robot-Use Agents

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF 0.8B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--0.8B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-0.8B)
[![HF 2B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--2B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-2B)
[![ModelScope 0.8B](https://img.shields.io/badge/ModelScope-PocketRUA--0.8B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B)
[![ModelScope 2B](https://img.shields.io/badge/ModelScope-PocketRUA--2B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-2B)
[![PocketRUA-2B Code Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-2b/type.svg)](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-2b/)
[![PocketRUA-2B Size Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-2b/size.svg)](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-2b/)
[![PocketRUA-0.8B Size Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-0-8b/size.svg)](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-0-8b/)
[![PocketRUA-0.8B Code Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-0-8b/type.svg)](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-0-8b/)

**PocketRUA** pushes the **accuracy–efficiency Pareto frontier** of real-time **Robot-Use Agents (RUAs)** using compact Vision-Language Models (**Qwen3.5-0.8B / 2B**) trained on commodity **2 × RTX 4090 (48 GiB)** workstations with 3D perception and code-as-action execution (`rua_harness`).

<p align="center">
  <img src="assets/figure1_teaser.png" width="100%" alt="PocketRUA teaser: LIBERO-PRO vs. model scale, RL compute, edge latency, and perturbation breakdown" />
</p>

> **Headline Results — Full 16-Suite LIBERO-PRO (`780` episodes, zero-leakage evaluation):**
> - **`PocketRUA-2B`** reaches **`73.08%` (`570/780`)** with **`1,183.16`** mean generated tokens/episode and **`10.61`** mean decision turns/episode (`parse_failures = 0`).
> - **`PocketRUA-0.8B`** reaches **`65.77%` (`513/780`)** with **`1,358.59`** mean generated tokens/episode and **`13.09`** mean decision turns/episode (`parse_failures = 0`).
> - Paired comparison (`2B − 0.8B`): **`+7.31 pp`** (exact McNemar **`p = 8.33e-05`**, task-cluster 95% CI `[+3.08, +11.67]` pp).
>
> **RUA Leaderboard — LIBERO (`2,000` episodes, Code-as-Action):**
> - **`PocketRUA-2B`** achieves **`77.0%` (`1,540/2,000`)** — **#3 among Code agents** (**#1 among `≤ 4B` Code agents**, **#3 among `2B` models**, **#8/20 overall**; [PR #15](https://github.com/Littleor/RUA-Leaderboards/pull/15)), beating `PEAR-Go-27B` (`76.5%`), `TurboRUA-RL` (`74.7%`), and `CaPtain-4B` (`73.6%`). Held-out `40–49`: **`76.00%`** (`304/400`).
> - **`PocketRUA-0.8B`** achieves **`72.9%` (`1,458/2,000`)** — **#1 among `0.8B` models** & **#5 among Code agents** (**#15/20 overall**; [PR #16](https://github.com/Littleor/RUA-Leaderboards/pull/16)), beating `TurboRUA-SFT` (`72.3%`), `Fast-RUA-4B-SFT` (`69.1%`), and `PyRUA-Lean-Coder-4B` (`63.1%`) with `5×` fewer parameters. Held-out `40–49`: **`73.75%`** (`295/400`, including **`50.0%`** on `LIBERO-Long`).

---

## Model Weights

| Model | Base Model | LIBERO-PRO *(780)* | RUA Leaderboard *(2000)* | Size | Hugging Face | ModelScope | Eval Traces |
|---|---|---:|---:|---:|---|---|---|
| **`PocketRUA-0.8B`** | `Qwen/Qwen3.5-0.8B` | **65.77%** *(513/780)* | **72.9%** *(1,458/2,000)* | 1.8 GiB | [Derekshiii/PocketRUA-0.8B](https://huggingface.co/Derekshiii/PocketRUA-0.8B) | [derekShi/PocketRUA-0.8B](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B) | [HF Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-0-8b-libero-eval-results) |
| **`PocketRUA-2B`** | `Qwen/Qwen3.5-2B` | **73.08%** *(570/780)* | **77.0%** *(1,540/2,000)* | 4.8 GiB | [Derekshiii/PocketRUA-2B](https://huggingface.co/Derekshiii/PocketRUA-2B) | [derekShi/PocketRUA-2B](https://www.modelscope.cn/models/derekShi/PocketRUA-2B) | [HF Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-2b-libero-eval-results) |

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

1. **Intact Append-Only Context (`rua_harness`)**: Acts via concise non-thinking rationales + executable Python tool calls (`SAM3 + 3D`, `IK Motion`, `Gripper`) over an unmodified append-only history during both training and inference, preserving KV prefix caching (`>93%` reuse) and in-context failure recovery.
2. **Stage 1 — Multi-Embodiment Action-Reasoning SFT**: Assistant-only cross-entropy supervision (`enable_thinking=False`) over distilled rationales and tool calls across **LIBERO**, **RoboCasa365**, **RoboTwin 2.0**, and **RoboDojo** (frozen vision encoder, trainable hybrid GDN/Full-Attention VLM backbone).
3. **Stage 2 — Anti-Forgetting Suite-Balanced Clean-RL**: Colocated GRPO on strictly held-in `trial_id 0–39` states with a **per-suite sampling floor** (`suite_min_share=0.15`), **low-variance k3 KL anchor** (`kl_loss_coef=0.001`), **cosine LR decay** (`2.5e-6 → 5e-7`), **zero length penalty**, and hard total-sequence budget capping (`FAST_RUA_MAX_TOTAL_TOKENS=65536`) for stable training on 2 × 4090 GPUs. Both `PocketRUA-0.8B` and `PocketRUA-2B` train and evaluate strictly append-only (`context_mode=append_only`, `shuffle_candidates=false`).

---

## Results: RUA Leaderboard — LIBERO (`2,000` Episodes)

Published on [Littleor/RUA-Leaderboards](https://github.com/Littleor/RUA-Leaderboards) under the **`Code`** interface (`4 suites × 10 tasks × 50 initial states = 2,000 episodes`, official `check.py` → **`READY to upload`**). Because RL training uses `trial_id 0–39`, `trial_id 40–49` (`400` episodes) are reported separately as strictly held-out unseen test states inside the same 2,000-episode run (`trained_on_eval_init_states: true`).

| Model | Rank | Status | Split | Average | Spatial | Object | Goal | Long | Traces & States |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **`PocketRUA-2B`** | **#3 Code** · #3 2B · #8 overall | [Merged (PR #15)](https://github.com/Littleor/RUA-Leaderboards/pull/15) · [Replay](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-2b/) | Full `2,000` (`0–49`) | **77.0%** *(1,540/2,000)* | 90.4% *(452/500)* | 88.0% *(440/500)* | 81.8% *(409/500)* | 47.8% *(239/500)* | [HF Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-2b-libero-eval-results) |
| **`PocketRUA-2B`** | — | *(same run)* | Held-out `400` (`40–49`) | **76.00%** *(304/400)* | 89.0% *(89/100)* | 86.0% *(86/100)* | 82.0% *(82/100)* | 47.0% *(47/100)* | — |
| **`PocketRUA-0.8B`** | **#1 0.8B** · **#5 Code** · #15 overall | [Merged (PR #16)](https://github.com/Littleor/RUA-Leaderboards/pull/16) · [Replay](https://littleor.github.io/RUA-Leaderboards/model/pocketrua-0-8b/) | Full `2,000` (`0–49`) | **72.9%** *(1,458/2,000)* | 86.6% *(433/500)* | 86.6% *(433/500)* | 73.4% *(367/500)* | 45.0% *(225/500)* | [HF Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-0-8b-libero-eval-results) |
| **`PocketRUA-0.8B`** | — | *(same run)* | Held-out `400` (`40–49`) | **73.75%** *(295/400)* | 86.0% *(86/100)* | 87.0% *(87/100)* | 72.0% *(72/100)* | **50.0%** *(50/100)* | — |

### Code-Interface Standing (`7` Agents, snapshot 2026-12-29)

| Rank (Code) | Agent | Params | Average | Spatial | Object | Goal | Long |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Native-RUA-9B` | 9B | 94.8% | 95.2% | 99.6% | 95.4% | 88.8% |
| 2 | `PyRUA-Coder-1.0` | 27B | 89.8% | 89.0% | 99.8% | 82.8% | 87.6% |
| **3** | **`PocketRUA-2B`** *(ours)* | **2B** | **77.0%** | **90.4%** | **88.0%** | **81.8%** | **47.8%** |
| 4 | `CaPtain-4B` | 4B | 73.6% | 95.8% | 95.0% | 64.4% | 39.2% |
| **5** | **`PocketRUA-0.8B`** *(ours)* | **0.8B** | **72.9%** | **86.6%** | **86.6%** | **73.4%** | **45.0%** |
| 6 | `Fast-RUA-4B-SFT` | 4B | 69.1% | 69.0% | 87.4% | 74.0% | 46.0% |
| 7 | `PyRUA-Lean-Coder-4B` | 4B | 63.1% | 78.0% | 68.4% | 69.6% | 36.4% |

- **Highlights on [RUA Leaderboard](https://github.com/Littleor/RUA-Leaderboards) (20 agents total)**:
  - **`PocketRUA-2B` (`77.0%`)** ranks **#3 among Code agents** (**#1 among all `≤ 4B` Code agents**, behind only 9B/27B), **#3 among `2B` models**, and **#8 overall** — outperforming `PEAR-Go-27B` (`76.5%`), `TurboRUA-RL` (`74.7%`), `PEAR-27B` (`74.4%`), `TinyAstral-4B` (`74.3%`), `Datum-4B-SFT` (`74.3%`), `CaPtain-4B` (`73.6%`), `Fast-RUA-4B-SFT` (`69.1%`), and `PyRUA-Lean-Coder-4B` (`63.1%`).
  - **`PocketRUA-0.8B` (`72.9%`)** ranks **#1 among `0.8B` models** (the smallest agent on the leaderboard), **#5 among Code agents**, and **#15 overall** — within `0.7 pp` of `CaPtain-4B` (`73.6%`) and ahead of `TurboRUA-SFT` (`72.3%`), `Fast-RUA-4B-SFT` (`69.1%`), and `PyRUA-Lean-Coder-4B` (`63.1%`) with **`5×` fewer parameters**.
- **Verification**: Both full 2,000-episode submissions passed official `check.py` (`READY to upload`) and a full 2,000-episode CPU MuJoCo replay audit (`2,000/2,000` right start with `body` diff `0.0`, `0` false failures, `0` unexplained mismatches).
- *Note on `0.8B` run & protocol fairness*: As noted on the leaderboard itself, scores reflect each agent together with its harness and training split (e.g., some high-scoring `JSON` agents train on most standard LIBERO init states). The `PocketRUA-0.8B` submission merges two strictly disjoint shards (`1,112 + 888 = 2,000`, `0` overlap, identical checkpoint SHA-256 and config) after an external host conda symlink interruption; no sample was dropped or re-run.

---

## Results: LIBERO-PRO 16-Suite (`780` Episodes)

Evaluated with `src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json` (`16` suites, `trial_id 45–49`, excluding the `4` tasks without simulator init states → `156 tasks × 5 trials = 780 episodes/model`), unified non-thinking native loop (`N=1`, `MAX_PROMPT=16384`, `MAX_RESPONSE=65536`, `enable_thinking=false`, `kernels=null`, `parse_failures=0`), strictly disjoint from RL training states (`trial_id 0–39`).

### Overall & Perturbation Breakdown

| Model | Overall *(780)* | Swap *(200)* | Object *(195)* | Lan *(200)* | Task *(185)* | Mean Gen Tok/ep | Mean Turns/ep | Parse Fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PocketRUA-0.8B`** | **65.77%** *(513/780)* | 60.50% *(121/200)* | 68.21% *(133/195)* | 73.50% *(147/200)* | 60.54% *(112/185)* | 1,358.59 | 13.09 | 0 |
| **`PocketRUA-2B`** | **73.08%** *(570/780)* | **67.50%** *(135/200)* | **71.28%** *(139/195)* | **80.00%** *(160/200)* | **73.51%** *(136/185)* | **1,183.16** | **10.61** | 0 |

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

The reported **`PocketRUA-0.8B` (`65.77%`, `513/780` on LIBERO-PRO-780; `72.9%`, `1,458/2,000` on LIBERO)** uses `libero_qwen3_5_0_8b_grounding_inv.yaml`:
- Tool config: `src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_grounding_inv.yaml` (`context_mode: append_only`, `shuffle_candidates: false`, `processes_per_server: 3`).
- Actor memory settings: `ppo_max_token_len_per_gpu=65536`, `ppo_micro_batch_size_per_gpu=2` (matched by default `FAST_RUA_MAX_TOTAL_TOKENS=65536`).
- Optimization: `suite_min_share=0.15`, `suite_window=32`, `low_var_kl` `β=1e-3`, cosine LR `2.5e-6 → 5e-7`, 5% warmup.

```bash
# Terminal 1: Ray hybrid head
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=8 bash scripts/start_ray_node.sh hybrid

# Terminal 2: 50-update Clean-RL GRPO (PocketRUA-0.8B recipe; add DRY_RUN=1 to inspect)
MODEL=$PWD/runs/sft-0.8b-recipeb/checkpoint-3234 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_0_8b_grounding_inv.yaml \
RUN=$PWD/runs/pocketrua_08b_rl50 \
RUA_HARNESS_SERVER_N=8 \
  bash rl/scripts/run_rl_libero.sh
```

*(For the `81920` per-GPU token-cap variant, swap `CONFIG` to `rl/configs/libero_qwen3_5_0_8b_clean_kl_cosine_0_39.yaml`.)*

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

> **Note on prompt wording**: Both `PocketRUA-0.8B` and `PocketRUA-2B` run with strictly append-only context (`context_mode: append_only`, `shuffle_candidates: false`) across training and evaluation. This open-source release keeps the upstream `"at most 20 in all"` prompt text in `harness/prompts/libero_concise/` so prompts stay consistent across SFT data, `0.8B`, and `2B`.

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
