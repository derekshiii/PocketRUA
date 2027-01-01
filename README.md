# PocketRUA

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF 0.8B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--0.8B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-0.8B)
[![HF 2B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--2B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-2B)
[![HF 4B](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-PocketRUA--4B-FFD21E)](https://huggingface.co/Derekshiii/PocketRUA-4B)
[![ModelScope 0.8B](https://img.shields.io/badge/ModelScope-PocketRUA--0.8B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B)
[![ModelScope 2B](https://img.shields.io/badge/ModelScope-PocketRUA--2B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-2B)
[![ModelScope 4B](https://img.shields.io/badge/ModelScope-PocketRUA--4B-624AFF)](https://www.modelscope.cn/models/derekShi/PocketRUA-4B)
[![PocketRUA-2B Code Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-2b/type.svg)](https://leaderboard.ieai.cc/model/pocketrua-2b/)
[![PocketRUA-2B Size Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-2b/size.svg)](https://leaderboard.ieai.cc/model/pocketrua-2b/)
[![PocketRUA-0.8B Size Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-0-8b/size.svg)](https://leaderboard.ieai.cc/model/pocketrua-0-8b/)
[![PocketRUA-0.8B Code Rank](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/libero/pocketrua-0-8b/type.svg)](https://leaderboard.ieai.cc/model/pocketrua-0-8b/)

**PocketRUA** trains compact Vision-Language Models (**Qwen3.5-0.8B / 2B / 4B**) into real-time **Robot-Use Agents (RUAs)** using 3D perception and code-as-action execution (`rua_harness`) on commodity **2 × RTX 4090 (48 GiB)** workstations.

<p align="center">
  <img src="assets/figure1_teaser.png" width="100%" alt="PocketRUA overview teaser" />
</p>

## Model Weights

| Model | Base | LIBERO (`2,000`) | Size | Hugging Face | ModelScope | Eval Traces |
|---|---|---:|---:|---|---|---|
| **`PocketRUA-0.8B`** | `Qwen/Qwen3.5-0.8B` | **72.9%** | 1.8 GiB | [HF](https://huggingface.co/Derekshiii/PocketRUA-0.8B) | [MS](https://www.modelscope.cn/models/derekShi/PocketRUA-0.8B) | [Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-0-8b-libero-eval-results) |
| **`PocketRUA-2B`** | `Qwen/Qwen3.5-2B` | **77.0%** | 4.8 GiB | [HF](https://huggingface.co/Derekshiii/PocketRUA-2B) | [MS](https://www.modelscope.cn/models/derekShi/PocketRUA-2B) | [Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-2b-libero-eval-results) |
| **`PocketRUA-4B`** | `Qwen/Qwen3.5-4B` | **83.9%** | 9.1 GiB | [HF](https://huggingface.co/Derekshiii/PocketRUA-4B) | [MS](https://www.modelscope.cn/models/derekShi/PocketRUA-4B) | [Dataset](https://huggingface.co/datasets/Derekshiii/pocketrua-4b-libero-eval-results) |

```bash
# Hugging Face
hf download Derekshiii/PocketRUA-0.8B --local-dir ./checkpoints/PocketRUA-0.8B
hf download Derekshiii/PocketRUA-2B   --local-dir ./checkpoints/PocketRUA-2B
hf download Derekshiii/PocketRUA-4B   --local-dir ./checkpoints/PocketRUA-4B

# ModelScope
modelscope download --model derekShi/PocketRUA-0.8B --local_dir ./checkpoints/PocketRUA-0.8B
modelscope download --model derekShi/PocketRUA-2B   --local_dir ./checkpoints/PocketRUA-2B
modelscope download --model derekShi/PocketRUA-4B   --local_dir ./checkpoints/PocketRUA-4B
```

## RUA Leaderboard Results (`LIBERO`, `2,000` Episodes)

Submitted to [Littleor/RUA-Leaderboards](https://github.com/Littleor/RUA-Leaderboards) under the `Code` interface (`4 suites × 10 tasks × 50 initial states = 2,000 episodes`). Since RL uses `trial_id 0–39`, `trial_id 40–49` (`400` episodes) are also listed as strictly held-out unseen states (`trained_on_eval_init_states: true`).

| Model | Status | Split | Avg | Spatial | Object | Goal | Long | Traces |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`PocketRUA-4B`** | [PR #20](https://github.com/Littleor/RUA-Leaderboards/pull/20) *(open)* | Full `2,000` | **83.9%** *(1,677/2,000)* | 91.4% | **97.6%** | **84.0%** | **62.4%** | [HF](https://huggingface.co/datasets/Derekshiii/pocketrua-4b-libero-eval-results) |
| **`PocketRUA-4B`** | *(same run)* | Held-out `400` | **84.75%** *(339/400)* | 91.0% | 96.0% | 87.0% | **65.0%** | — |
| **`PocketRUA-2B`** | [PR #15](https://github.com/Littleor/RUA-Leaderboards/pull/15) · [Replay](https://leaderboard.ieai.cc/model/pocketrua-2b/) | Full `2,000` | **77.0%** *(1,540/2,000)* | 90.4% | 88.0% | 81.8% | 47.8% | [HF](https://huggingface.co/datasets/Derekshiii/pocketrua-2b-libero-eval-results) |
| **`PocketRUA-2B`** | *(same run)* | Held-out `400` | **76.00%** *(304/400)* | 89.0% | 86.0% | 82.0% | 47.0% | — |
| **`PocketRUA-0.8B`** | [PR #16](https://github.com/Littleor/RUA-Leaderboards/pull/16) · [Replay](https://leaderboard.ieai.cc/model/pocketrua-0-8b/) | Full `2,000` | **72.9%** *(1,458/2,000)* | 86.6% | 86.6% | 73.4% | 45.0% | [HF](https://huggingface.co/datasets/Derekshiii/pocketrua-0-8b-libero-eval-results) |
| **`PocketRUA-0.8B`** | *(same run)* | Held-out `400` | **73.75%** *(295/400)* | 86.0% | 87.0% | 72.0% | **50.0%** | — |

- All three submissions pass official `check.py` (`0` errors, `0` warnings, `0` privacy hits). `PocketRUA-0.8B` and `PocketRUA-2B` also passed a full `2,000/2,000` CPU MuJoCo replay audit (`0` false failures, `0` unexplained mismatches). `PocketRUA-4B` uploads all `2,000/2,000` `mj_states`; its CPU MuJoCo replay audit has not yet been run.
- `PocketRUA-0.8B` merges two strictly disjoint shards (`1,112 + 888 = 2,000`, `0` overlap, identical checkpoint SHA-256) with no samples dropped or re-run.

## Method

<p align="center">
  <img src="assets/figure2_overview.png" width="100%" alt="PocketRUA method overview" />
</p>

1. **Append-Only Code-as-Action (`rua_harness`)**: Executes concise non-thinking rationales and Python tool calls (`SAM3 + 3D`, IK motion, gripper) over an unmodified append-only history, preserving KV prefix reuse (`>93%`) and in-context recovery.
2. **Stage 1 — Action-Reasoning SFT**: Assistant-only cross-entropy (`enable_thinking=False`, frozen ViT) over multi-embodiment reasoning + tool-call traces (`sft/`).
3. **Stage 2 — Suite-Balanced Clean-RL**: Colocated GRPO on `trial_id 0–39` with a per-suite floor (`suite_min_share=0.15`), `low_var_kl` anchor (`kl_loss_coef=0.001`), cosine LR (`2.5e-6 → 5e-7`), and strict `65,536`-token cap. For **4B** on `2 × 48 GiB` GPUs / `251 GiB` RAM, BF16 reference weights + double-buffered BF16 streamed AdamW moments keep peak host RAM at `197.45 GiB`.

## Repository Structure

```text
PocketRUA/
├── assets/       # README figures
├── 3rdparty/     # Upstream pins + patches for verl & LMCache
├── src/fast_rua/ # Agent loop, trainer (incl. StreamedAdamW), rollout, eval, configs
├── harness/      # 3D perception & code-as-action harness (Apache-2.0)
├── sft/          # Stage 1 SFT code & configs (0.8B / 2B / 4B)
├── rl/           # Stage 2 Clean-RL configs, recipes & launchers (0.8B / 2B / 4B)
├── serving/      # vLLM serving helpers
├── scripts/      # Install, Ray cluster, checkpoint export & RL auditor
└── tests/        # CPU unit tests
```

## Quick Start

### 1. Setup

Each runtime uses its own isolated Python environment (`verl`, `rua_harness`, `bench-libero`, `sam3`, and an SFT env with `torch + transformers + fla + deepspeed + accelerate`):

```bash
export WORK_DIR=${WORK_DIR:-$PWD/work}
WORK_DIR="$WORK_DIR" bash scripts/install.sh verl
bash harness/scripts/setup/setup_libero.sh

# Base weights (see sft/README.md for dataset links)
hf download Qwen/Qwen3.5-0.8B --local-dir data/models/Qwen3.5-0.8B
hf download Qwen/Qwen3.5-2B   --local-dir data/models/Qwen3.5-2B
hf download Qwen/Qwen3.5-4B   --local-dir data/models/Qwen3.5-4B
```

If `/usr/bin/nvcc` is older than your venv's CUDA toolkit, pass `VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=<venv>/nvidia/cu13` when serving with standalone vLLM.

### 2. Tests

```bash
PYTHONPATH="$PWD/src:$PWD/harness/src" pytest -q tests/
```

### 3. Stage 1 — SFT

```bash
# 0.8B Recipe B (2 epochs)
CUDA_VISIBLE_DEVICES=0,1 PYTHON_BIN=/path/to/sft/bin/python \
MODEL_PATH=data/models/Qwen3.5-0.8B \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning \
OUTPUT_DIR=runs/sft-0.8b-recipeb \
CONFIG=sft/configs/qwen3_5_0.8b_recipeb.yaml \
  bash sft/scripts/run_sft_qwen35.sh 0.8B

# 2B Recipe B (<=32k, 2-stage fresh optimizer; lr 1e-5 -> 4e-6)
MODEL_PATH=data/models/Qwen3.5-2B \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning-le32k \
OUTPUT_DIR=runs/sft-2b-recipeb-ep1 \
CONFIG=sft/configs/qwen3_5_2b_recipeb_ep1.yaml \
  bash sft/scripts/run_sft_qwen35.sh 2B

MODEL_PATH=runs/sft-2b-recipeb-ep1/checkpoint-1554 \
DATA_DIR=data/Fast-RUA-SFT-Action-Reasoning-le32k \
OUTPUT_DIR=runs/sft-2b-recipeb-ep2 \
CONFIG=sft/configs/qwen3_5_2b_recipeb_ep2.yaml \
  bash sft/scripts/run_sft_qwen35.sh 2B
```

4B SFT configs are in `sft/configs/qwen3_5_4b_recipeb_ep{1,2}.yaml` (`zero2_qwen27b_cpuoffload.json`, `max_length=32768`, `teacher_sample_percent=50`, `lr=1e-5 → 4e-6`).

### 4. Stage 2 — Clean-RL (`2 × RTX 4090`)

Start the shared SAM3 server first:

```bash
SAM3_PYTHON=$WORK_DIR/envs/sam3/bin/python \
SAM3_CHECKPOINT_PATH=$WORK_DIR/models/sam3/sam3.pt \
  bash harness/scripts/sam3_service.sh start 0 18300
```

Then start a Ray hybrid head and run the target model scale (add `DRY_RUN=1` to print the resolved Hydra command):

```bash
# --- 0.8B ---
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=8 bash scripts/start_ray_node.sh hybrid
MODEL=$PWD/runs/sft-0.8b-recipeb/checkpoint-3234 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_0_8b_grounding_inv.yaml \
RUN=$PWD/runs/pocketrua_08b_rl50 RUA_HARNESS_SERVER_N=8 \
  bash rl/scripts/run_rl_libero.sh

# --- 2B (0->30, then resume 30->50 under strict 65,536 cap) ---
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=4 OBJECT_STORE_GB=16 \
  PORT=6381 bash scripts/start_ray_node.sh hybrid
MODEL=$PWD/runs/sft-2b-recipeb-ep2/checkpoint-1554 \
RUN=$PWD/runs/pocketrua_2b_rl bash rl/scripts/run_2b_recipeb_rl.sh
MODEL=$PWD/runs/sft-2b-recipeb-ep2/checkpoint-1554 \
CONFIG=$PWD/rl/configs/libero_qwen3_5_2b_recipeb_resume30to50_65k.yaml \
RUN=$PWD/runs/pocketrua_2b_rl bash rl/scripts/run_2b_recipeb_rl.sh \
  trainer.resume_mode=resume_path trainer.resume_from_path=$PWD/runs/pocketrua_2b_rl/ckpt/global_step_30

# --- 4B (BF16 ref + BF16 StreamedAdamW + glibc arena guards) ---
WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=4 OBJECT_STORE_GB=8 \
  MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=65536 \
  RAY_memory_usage_threshold=0.96 PORT=6385 bash scripts/start_ray_node.sh hybrid
MODEL=$PWD/runs/sft-4b-recipeb-ep2/checkpoint-1554 \
RUN=$PWD/runs/pocketrua_4b_rl bash rl/scripts/run_4b_recipeb_rl.sh
```

> On machines with more than 2 visible GPUs, `scripts/start_ray_node.sh` counts `nvidia-smi -L` directly — start Ray with `--num-gpus=2 --resources='{"trainer": 2, "libero": 4}'` if restricting `CUDA_VISIBLE_DEVICES`.

Audit and export a checkpoint:

```bash
python3 scripts/audit_clean_rl.py runs/pocketrua_4b_rl 50 --final
bash scripts/export_checkpoint.sh runs/pocketrua_4b_rl/ckpt/global_step_50 runs/exported_4b_step50
```

### 5. Evaluation

```bash
# 4B (LIBERO-400 default; override EPISODES for full LIBERO-PRO-780)
MODEL=$PWD/runs/exported_4b_step50 STEP=50 bash rl/scripts/eval_4b_recipeb_rl.sh
MODEL=$PWD/runs/exported_4b_step50 STEP=50 \
EPISODES=src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json \
  bash rl/scripts/eval_4b_recipeb_rl.sh

# 2B
MODEL=$PWD/runs/exported_2b_step50 STEP=50 bash rl/scripts/eval_2b_recipeb_rl.sh

# 0.8B (append-only evaluation)
MODEL=$PWD/runs/exported_08b_step50 STEP=50 \
MODEL_FILE=$PWD/rl/models/qwen3_5_0_8b.sh \
TOOL_CONFIG=$PWD/src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_grounding_inv_append_only.yaml \
  bash rl/scripts/eval_2b_recipeb_rl.sh
```

## Acknowledgements

Built on [Fast-RUA](https://github.com/roboterax/Fast-RUA) ([arXiv:2612.06021](https://arxiv.org/abs/2612.06021)), [Qwen3.5](https://huggingface.co/Qwen) (`0.8B`, `2B`, `4B`), [PEAR](https://github.com/mit-han-lab/pear), [HexaShell](https://github.com/HexaFuture/HexaShell), SAM3, and the LIBERO / LIBERO-PRO, RoboCasa365, RoboTwin 2.0, RoboDojo, and RoboLab-120 benchmarks. See [harness/NOTICE](harness/NOTICE) and [harness/THIRD_PARTY_VERSIONS.md](harness/THIRD_PARTY_VERSIONS.md) for third-party attributions.

## License

Released under the **Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
