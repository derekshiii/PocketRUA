#!/usr/bin/env bash
# Portable launcher for PocketRUA Qwen3.5-4B (Recipe B) Clean-RL on 2 x RTX 4090 (48 GiB).
# Uses BF16 streamed AdamW moments + BF16 reference policy + glibc arena guards to stay ~197 / 251 GiB Host RAM.
#
# Usage:
#   # Terminal 1: Ray hybrid head (start with OBJECT_STORE_GB=8 and glibc guards)
#   WORK_DIR=$PWD/work LIBERO_SERVERS_PER_NODE=4 OBJECT_STORE_GB=8 \
#     MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=65536 \
#     RAY_memory_usage_threshold=0.96 PORT=6385 bash scripts/start_ray_node.sh hybrid
#
#   # Terminal 2: 50-step Clean-RL GRPO
#   MODEL=/path/to/sft-4b-recipeb-ep2 bash rl/scripts/run_4b_recipeb_rl.sh
#
# Resume from a saved checkpoint:
#   MODEL=/path/to/sft-4b-recipeb-ep2 RUN=./runs/pocketrua_4b_rl \
#     bash rl/scripts/run_4b_recipeb_rl.sh \
#     trainer.resume_mode=resume_path trainer.resume_from_path=/path/to/global_step_30
#
# Dry run (prints resolved Hydra command without launching Ray or touching GPUs):
#   DRY_RUN=1 MODEL=/path/to/sft-4b-recipeb-ep2 bash rl/scripts/run_4b_recipeb_rl.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/worktree_env.sh"

: "${MODEL:?Set MODEL to the Qwen3.5-4B Recipe-B SFT checkpoint directory}"

export WORK_DIR=${WORK_DIR:-$FAST_RUA_ROOT/work}
export VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/rua_harness/bin/python}
export RUA_HARNESS_LIBERO_PYTHON=${RUA_HARNESS_LIBERO_PYTHON:-$RUA_HARNESS_ROOT/.venvs/bench-libero/bin/python}
export RUA_HARNESS_LIBERO_ENV=${RUA_HARNESS_LIBERO_ENV:-$RUA_HARNESS_ROOT/.bench-data/libero-pro/env.sh}
export RUA_HARNESS_HOST_LIB=${RUA_HARNESS_HOST_LIB:-$WORK_DIR/envs/rua-harness-host/lib}
export SAM3_PYTHON=${SAM3_PYTHON:-$WORK_DIR/envs/sam3/bin/python}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$WORK_DIR/models/sam3/sam3.pt}
export SAM3_PORT=${SAM3_PORT:-18300}
export SAM3_SERVER_ARGS=${SAM3_SERVER_ARGS:---cache-images 8 --slack-mb 0}

export RAY_PORT=${RAY_PORT:-6385}
export RAY_ADDRESS=${RAY_ADDRESS:-127.0.0.1:$RAY_PORT}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pocketrua_4b}
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
# Tight Host RAM guards validated over a full 50-step 4B run (peak 197.45 / 251 GiB).
export OBJECT_STORE_GB=${OBJECT_STORE_GB:-8}
export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.96}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-131072}
export MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_:-65536}

export CONFIG=${CONFIG:-$ROOT/rl/configs/libero_qwen3_5_4b_recipeb_kl_cosine_65k.yaml}
export RUN=${RUN:-$ROOT/runs/pocketrua_4b_rl_$(date -u +%Y%m%dT%H%M%SZ)}
export GPU=${GPU:-rtx4090}
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-4}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-4}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export RUA_TRAIN_SHUFFLE_CANDIDATES=${RUA_TRAIN_SHUFFLE_CANDIDATES:-0}
export FAST_RUA_MAX_TOTAL_TOKENS=${FAST_RUA_MAX_TOTAL_TOKENS:-65536}

exec bash "$ROOT/rl/scripts/run_rl_libero.sh" "$@"
