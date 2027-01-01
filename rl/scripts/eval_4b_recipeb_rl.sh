#!/usr/bin/env bash
# Portable evaluation launcher for PocketRUA Qwen3.5-4B checkpoints on LIBERO-400 or LIBERO-PRO.
#
# Usage (LIBERO-400, default):
#   MODEL=/path/to/exported_step50 STEP=50 bash rl/scripts/eval_4b_recipeb_rl.sh
#
# Usage (Full 16-suite LIBERO-PRO 780 episodes):
#   MODEL=/path/to/exported_step50 STEP=50 \
#   EPISODES=src/fast_rua/envs/rua_harness/configs/libero_pro_16suites_45_49.json \
#     bash rl/scripts/eval_4b_recipeb_rl.sh
#
# Dry run:
#   DRY_RUN=1 MODEL=/path/to/exported_step50 bash rl/scripts/eval_4b_recipeb_rl.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/worktree_env.sh"

: "${MODEL:?Set MODEL to the exported HuggingFace Qwen3.5-4B checkpoint directory}"

export WORK_DIR=${WORK_DIR:-$FAST_RUA_ROOT/work}
export VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$WORK_DIR/envs/rua_harness/bin/python}
export RUA_HARNESS_LIBERO_PYTHON=${RUA_HARNESS_LIBERO_PYTHON:-$RUA_HARNESS_ROOT/.venvs/bench-libero/bin/python}
export RUA_HARNESS_LIBERO_ENV=${RUA_HARNESS_LIBERO_ENV:-$RUA_HARNESS_ROOT/.bench-data/libero-pro/env.sh}
export RUA_HARNESS_HOST_LIB=${RUA_HARNESS_HOST_LIB:-$WORK_DIR/envs/rua-harness-host/lib}
export SAM3_PYTHON=${SAM3_PYTHON:-$WORK_DIR/envs/sam3/bin/python}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$WORK_DIR/models/sam3/sam3.pt}
export SAM3_PORT=${SAM3_PORT:-18300}

export GPU=${GPU:-rtx4090}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export MODEL_FILE=${MODEL_FILE:-$ROOT/rl/models/qwen3_5_4b.sh}
export RUA_HARNESS_BENCH=${RUA_HARNESS_BENCH:-libero}
export EVAL_STEP=${STEP:-${EVAL_STEP:-0}}
export N=${N:-1}
export MAX_PROMPT=${MAX_PROMPT:-16384}
export MAX_RESPONSE=${MAX_RESPONSE:-65536}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-8}
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-16}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-$LIBERO_SERVERS_PER_NODE}
# 0.65 ensures enough KV cache for 81,920-token multimodal profiling on 48 GiB cards.
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}
export RUA_TRAIN_SHUFFLE_CANDIDATES=0

EPISODES_INPUT=${EPISODES:-src/fast_rua/envs/rua_harness/configs/libero_all_val.json}
if [[ "$EPISODES_INPUT" != /* ]]; then
  export EPISODES="$ROOT/$EPISODES_INPUT"
else
  export EPISODES="$EPISODES_INPUT"
fi
export RUN=${RUN:-$ROOT/runs/eval_4b_step${EVAL_STEP}_$(date -u +%Y%m%dT%H%M%SZ)}

if [[ ${DRY_RUN:-0} == 1 ]]; then
  echo "MODEL=$MODEL"
  echo "MODEL_FILE=$MODEL_FILE"
  echo "EPISODES=$EPISODES"
  echo "RUN=$RUN"
  echo "EVAL_STEP=$EVAL_STEP GPU=$GPU MAX_PROMPT=$MAX_PROMPT MAX_RESPONSE=$MAX_RESPONSE MEM_UTIL=$ROLLOUT_GPU_MEMORY_UTILIZATION"
  exit 0
fi

exec bash "$ROOT/rl/scripts/eval_libero.sh" \
  actor_rollout_ref.rollout.kernels=null \
  transfer_queue.backend.SimpleStorage.required_node_resource=rollout "$@"
