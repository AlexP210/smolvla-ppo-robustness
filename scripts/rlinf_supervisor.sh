#!/usr/bin/env bash
# Run train_rlinf_ppo.py on one shared GPU, unattended (the RLinf PPO counterpart of qc_supervisor.sh). Waits until
# the card has MIN_FREE_MIB free, restarts with --resume when the run dies, and stops at a wall-clock deadline or
# when training reports DONE. The env count is fixed (it must divide the episode counts), not sized to free memory.
# usage: rlinf_supervisor.sh GPU OUT_DIR DEADLINE_HOURS [extra train_rlinf_ppo.py flags...]
# env:   PY           python of the smolvla-flow-rl environment (default: python on PATH)
#        BASE_POLICY  downloaded HuggingFaceVLA/smolvla_libero directory (required)
#        NUM_ENVS     simulator workers (default 16)
#        CUDA_DEVICES CUDA_VISIBLE_DEVICES for the run, the training GPU first (default: GPU)
#        EGL_DEVICE   MUJOCO_EGL_DEVICE_ID (default: GPU). On a machine whose EGL lists the cards in reverse, keep
#                     every card visible and point EGL at the other index, e.g. GPU 0: CUDA_DEVICES=0,1 EGL_DEVICE=1
#        MIN_FREE_MIB free memory to wait for (default 20000)
#        TEE          1 to also show the training output on this terminal (robosuite macro warnings filtered out)
set -u
GPU=$1; OUT=$2; HOURS=$3; shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
: "${BASE_POLICY:?set BASE_POLICY to the downloaded policy directory}"
NUM_ENVS=${NUM_ENVS:-16}
MIN_FREE_MIB=${MIN_FREE_MIB:-20000}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${EGL_DEVICE:-$GPU}
mkdir -p "$OUT"; LOG=$OUT/supervisor.log
END=$(( $(date +%s) + $(awk "BEGIN{printf \"%d\", $HOURS*3600}") ))
attempt=0
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
while [ "$(date +%s)" -lt "$END" ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  if [ "$free" -lt "$MIN_FREE_MIB" ]; then say "gpu $GPU has only ${free} MiB free, waiting"; sleep 120; continue; fi
  attempt=$((attempt+1)); left=$(( END - $(date +%s) ))
  say "attempt $attempt: ${free} MiB free, $NUM_ENVS envs, EGL $MUJOCO_EGL_DEVICE_ID, ${left}s left"
  CUDA_VISIBLE_DEVICES=${CUDA_DEVICES:-$GPU} timeout "$left" "$PY" "$REPO/src/train_rlinf_ppo.py" --num_envs "$NUM_ENVS" \
    --base_policy "$BASE_POLICY" --output_dir "$OUT" --resume --wandb_run_name "$(basename "$OUT")_a$attempt" "$@" \
    2>&1 | if [ "${TEE:-0}" = 1 ]; then
      tee -a "$OUT/log.txt" | grep --line-buffered -v -E "robosuite|private macro|setup_macros"
    else cat >> "$OUT/log.txt"; fi
  rc=${PIPESTATUS[0]}
  if grep -q "^DONE" "$OUT/log.txt"; then say "training reported DONE"; exit 0; fi
  say "attempt $attempt exited rc=$rc, retrying in 90 s"; sleep 90
done
say "deadline reached"
