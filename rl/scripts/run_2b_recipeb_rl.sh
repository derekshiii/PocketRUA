#!/usr/bin/env bash
# Portable launcher for PocketRUA Qwen3.5-2B (Recipe B) Clean-RL on 2 x RTX 4090 (48 GiB).
#
# Usage:
#   MODEL=/path/to/sft-2b-recipeb-ep2 bash rl/scripts/run_2b_recipeb_rl.sh
#
# Resume from step 30 -> 50 or 50 -> 60 under the strict 65,536 total-sequence cap:
#   MODEL=/path/to/sft-2b-recipeb-ep2 \
#   CONFIG=rl/configs/libero_qwen3_5_2b_recipeb_resume30to50_65k.yaml \
#   RUN=./runs/pocketrua_2b_rl \
#     bash rl/scripts/run_2b_recipeb_rl.sh \
#     trainer.resume_mode=resume_path trainer.resume_from_path=/path/to/global_step_30
#
# Dry run (prints resolved Hydra command without launching Ray or touching GPUs):
#   DRY_RUN=1 MODEL=/path/to/sft-2b-recipeb-ep2 bash rl/scripts/run_2b_recipeb_rl.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/worktree_env.sh"

: "${MODEL:?Set MODEL to the Qwen3.5-2B Recipe-B SFT checkpoint directory}"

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

export RAY_PORT=${RAY_PORT:-6381}
export RAY_ADDRESS=${RAY_ADDRESS:-127.0.0.1:$RAY_PORT}
export LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pocketrua_2b}
export RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
# Keep Ray's shared-memory object store bounded on 256 GiB hosts to avoid OOM at long trajectories.
export OBJECT_STORE_GB=${OBJECT_STORE_GB:-16}

export CONFIG=${CONFIG:-$ROOT/rl/configs/libero_qwen3_5_2b_recipeb_kl_cosine_0_39.yaml}
export RUN=${RUN:-$ROOT/runs/pocketrua_2b_rl_$(date -u +%Y%m%dT%H%M%SZ)}
export GPU=${GPU:-rtx4090}
export LIBERO_SERVERS_PER_NODE=${LIBERO_SERVERS_PER_NODE:-4}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-4}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export RUA_TRAIN_SHUFFLE_CANDIDATES=${RUA_TRAIN_SHUFFLE_CANDIDATES:-0}

# Match the sequence-length cap passed via CONFIG (81920 for initial 0->30 run, 65536 for resume*_65k).
if [[ -z "${FAST_RUA_MAX_TOTAL_TOKENS:-}" ]]; then
  if [[ "$CONFIG" == *_65k.yaml ]]; then
    export FAST_RUA_MAX_TOTAL_TOKENS=65536
  else
    export FAST_RUA_MAX_TOTAL_TOKENS=81920
  fi
fi

exec bash "$ROOT/rl/scripts/run_rl_libero.sh" "$@"
