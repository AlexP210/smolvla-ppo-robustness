#!/usr/bin/env bash
# Run train_qc_bon.py on one shared GPU, unattended. Waits until the card has enough free memory, sizes the number
# of simulator workers to that memory, restarts with --resume when the run dies (another user filling the card is
# the usual cause), and stops at a wall-clock deadline or when training reports DONE.
# usage: qc_supervisor.sh GPU OUT_DIR UTD DEADLINE_HOURS [extra train_qc_bon.py flags...]
set -u
GPU=$1; OUT=$2; UTD=$3; HOURS=$4; shift 4
REPO=$(cd "$(dirname "$0")/.." && pwd)
source /user_data/akram/smolvla-ppo-robustness/env.sh
export PATH=/user_data/akram/miniforge3/envs/smolvla-flow-rl/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SNAP=$(ls -d /user_data/akram/surprise_vla_replan/cache/hf/hub/models--HuggingFaceVLA--smolvla_libero/snapshots/* | head -1)
mkdir -p "$OUT"; LOG=$OUT/supervisor.log
# every retry of this job logs into one wandb run instead of opening a new one
export WANDB_RUN_ID="$(basename "$OUT")_$(date +%m%d)" WANDB_RESUME=allow
END=$(( $(date +%s) + $(awk "BEGIN{printf \"%d\", $HOURS*3600}") ))
attempt=0
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
while [ "$(date +%s)" -lt "$END" ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  if   [ "$free" -ge 19500 ]; then envs=16
  elif [ "$free" -ge 13500 ]; then envs=10
  elif [ "$free" -ge 9000 ];  then envs=6
  elif [ "$free" -ge 5000 ];  then envs=3
  else say "gpu $GPU has only ${free} MiB free, waiting"; sleep 120; continue; fi
  attempt=$((attempt+1)); left=$(( END - $(date +%s) ))
  say "attempt $attempt: ${free} MiB free, $envs envs, ${left}s left"
  read -r CVD EGL < <("$REPO/scripts/egl_for_gpu.sh" "$GPU")
  MUJOCO_EGL_DEVICE_ID=$EGL CUDA_VISIBLE_DEVICES=$CVD timeout "$left" python "$REPO/src/train_qc_bon.py" --num_envs $envs --utd "$UTD" \
    --base_policy "$SNAP" --output_dir "$OUT" --resume --wandb_run_name "$(basename "$OUT")_a$attempt" "$@" \
    >> "$OUT/log.txt" 2>&1
  rc=$?
  if grep -q "^DONE" "$OUT/log.txt"; then say "training reported DONE"; exit 0; fi
  say "attempt $attempt exited rc=$rc, retrying in 90 s"; sleep 90
done
say "deadline reached"
