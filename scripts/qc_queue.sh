#!/usr/bin/env bash
# Queue of QC best-of-N jobs over the shared GPUs. One job per GPU at a time, a job starts on any GPU with enough
# free memory. Jobs are lines of a job file:
#   pilot T          short run (150 episodes, wandb off) on task T; writes PASS or FAIL from the warm-up success rate
#   train T S        800 episodes at UTD 4 on task T seed S, then the 100-episode paired eval (50 states x 2 draws)
#   ogpo T S         one row in the gated OGPO matrix (separate queue and run directories)
#   (train jobs for tasks 5 and 0 wait for pilot_tT/PASS; a FAIL blocks them and is reported in queue.log)
# usage: qc_queue.sh JOBFILE [GPU_LIST, default 0,1,2,3,4,5]
set -u
JOBS=$1
REPO=$(cd "$(dirname "$0")/.." && pwd)
FIRST_KIND=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$JOBS")
if [ "$FIRST_KIND" = ogpo ]; then
  exec python -u "$REPO/scripts/ogpo_queue.py" "$@"
fi
GPUS=${2:-0,1,2,3,4,5}
RUNS=${QC_RUNS:-/user_data/akram/smolvla-ppo-robustness/runs/qc_bon}
Q=$RUNS/queue; mkdir -p "$Q/locks" "$Q/done"
LOG=$Q/queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
MIN_FREE=5200

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }

run_eval() {  # GPU OUT TASK SEED
  local gpu=$1 out=$2 task=$3 seed=$4 envs free
  source /user_data/akram/smolvla-ppo-robustness/env.sh
  export PATH=/user_data/akram/miniforge3/envs/smolvla-flow-rl/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  local snap; snap=$(ls -d /user_data/akram/surprise_vla_replan/cache/hf/hub/models--HuggingFaceVLA--smolvla_libero/snapshots/* | head -1)
  for try in 1 2 3 4 5 6; do
    free=$(free_mb "$gpu")
    if   [ "$free" -ge 19500 ]; then envs=16; elif [ "$free" -ge 13500 ]; then envs=10
    elif [ "$free" -ge 9000 ]; then envs=6;  elif [ "$free" -ge 5000 ]; then envs=3
    else say "eval t${task}s${seed}: gpu $gpu has ${free} MiB, waiting"; sleep 120; continue; fi
    read -r CVD EGL < <("$REPO/scripts/egl_for_gpu.sh" "$gpu")
    MUJOCO_EGL_DEVICE_ID=$EGL CUDA_VISIBLE_DEVICES=$CVD python "$REPO/src/qc_eval.py" --task_id "$task" --seed "$seed" \
      --base_policy "$snap" --critic "$out/critic.pt" --output_dir "${out}_eval" --num_envs "$envs" --episodes "${EVAL_EPISODES:-100}" \
      --wandb_run_name "$(basename "$out")_eval" --wandb_mode "${QC_WANDB_MODE:-auto}" >> "${out}_eval.log" 2>&1 && [ -f "${out}_eval/summary.json" ] && return 0
    say "eval t${task}s${seed} try $try failed, retrying in 90 s"; sleep 90
  done
  return 1
}

run_job() {  # GPU KIND TASK [SEED]
  local gpu=$1 kind=$2 task=$3 seed=${4:-0}
  if [ "$kind" = pilot ]; then
    local out=$RUNS/pilot_t$task
    "$REPO/scripts/qc_supervisor.sh" "$gpu" "$out" 4 2 --task_id "$task" --seed 0 --max_episodes 150 --wandb_mode disabled \
      --gpu_note "pilot task $task"
    python3 - "$out" <<'E'
import json, sys
out = sys.argv[1]
eps = [json.loads(l) for l in open(out + "/metrics.jsonl") if '"type": "episode"' in l]
warm = [e["success"] for e in eps[:100]]
rate = sum(warm) / max(1, len(warm))
ok = len(warm) >= 100 and 0.05 <= rate <= 0.95
open(out + ("/PASS" if ok else "/FAIL"), "w").write("warmup n=%d success=%.3f\n" % (len(warm), rate))
E
    say "pilot t$task: $(cat "$out/PASS" "$out/FAIL" 2>/dev/null)"
  else
    local out=$RUNS/t${task}_s${seed}
    "$REPO/scripts/qc_supervisor.sh" "$gpu" "$out" 4 14 --task_id "$task" --seed "$seed" --max_episodes "${MAX_EPISODES:-800}" \
      --wandb_run_name "t${task}_s${seed}" --wandb_mode "${QC_WANDB_MODE:-auto}" --gpu_note "qc 3x3 task $task seed $seed"
    if grep -q "^DONE" "$out/log.txt" 2>/dev/null; then
      say "train t${task}s${seed} done, starting eval on gpu $gpu"
      if run_eval "$gpu" "$out" "$task" "$seed"; then say "eval t${task}s${seed} done: $(python3 -c "import json;d=json.load(open('${out}_eval/summary.json'));print(d['base']['successes'],'->',d['steered']['successes'])")"
      else say "eval t${task}s${seed} FAILED"; fi
    else say "train t${task}s${seed} did not finish"; fi
  fi
  touch "$Q/done/${kind}_${task}_${seed}"
}

say "queue start: jobs=$JOBS gpus=$GPUS"
IFS=',' read -ra GL <<< "$GPUS"
last_launch=0
while true; do
  pending=0
  while read -r kind task seed; do
    [ -z "${kind:-}" ] && continue; [[ "$kind" == \#* ]] && continue
    key="${kind}_${task}_${seed:-0}"
    [ -f "$Q/done/$key" ] && continue
    pending=$((pending+1))
    [ -f "$Q/locks/job_$key" ] && continue                       # running
    if [ "$kind" = train ] && [ "$task" != 2 ]; then
      if [ -f "$RUNS/pilot_t$task/FAIL" ]; then continue; fi
    fi
    [ $(( $(date +%s) - last_launch )) -lt 100 ] && break         # let a launch show up in nvidia-smi first
    for g in "${GL[@]}"; do
      [ -f "$Q/locks/gpu_$g" ] && continue
      [ "$(free_mb "$g")" -lt "$MIN_FREE" ] && continue
      touch "$Q/locks/gpu_$g" "$Q/locks/job_$key"
      say "launch $key on gpu $g ($(free_mb "$g") MiB free)"
      ( run_job "$g" "$kind" "$task" "${seed:-0}"; rm -f "$Q/locks/gpu_$g" "$Q/locks/job_$key" ) &
      last_launch=$(date +%s); break
    done
  done < "$JOBS"
  [ "$pending" -eq 0 ] && { say "queue empty, all done"; wait; exit 0; }
  sleep 30
done
