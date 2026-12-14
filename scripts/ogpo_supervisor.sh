#!/usr/bin/env bash
# Run train_ogpo.py on one shared GPU, unattended. Waits until the card has enough free memory, sizes the number
# of simulator workers to that memory, restarts with --resume when the run dies (another user filling the card is
# the usual cause), and stops at a wall-clock deadline or when training reports DONE.
# usage: ogpo_supervisor.sh GPU OUT_DIR DEADLINE_HOURS [extra train_ogpo.py flags...]
set -u
GPU=$1; OUT=$2; HOURS=$3; shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
SNAP=${OGPO_BASE_POLICY:-}
if [ -z "$SNAP" ]; then
  SNAP=$(PYTHONPATH="$REPO/scripts${PYTHONPATH:+:$PYTHONPATH}" python -c 'from run_ogpo import resolve_base_policy; print(resolve_base_policy(None))') || exit 1
fi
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
  MUJOCO_EGL_DEVICE_ID=$EGL CUDA_VISIBLE_DEVICES=$CVD timeout "$left" python "$REPO/src/train_ogpo.py" --num_envs $envs \
    --base_policy "$SNAP" --output_dir "$OUT" --resume --wandb_run_name "$(basename "$OUT")_a$attempt" "$@" \
    >> "$OUT/log.txt" 2>&1
  rc=$?
  if grep -q "^DONE" "$OUT/log.txt"; then say "training reported DONE"; exit 0; fi
  say "attempt $attempt exited rc=$rc, retrying in 90 s"; sleep 90
done
say "deadline reached"
