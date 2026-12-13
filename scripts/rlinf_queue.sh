#!/usr/bin/env bash
# One worker of a shared run queue for train_rlinf_ppo.py. Start one per GPU on the same JOBS file and RUNS_ROOT; each
# worker claims the next unclaimed job (an atomic mkdir under RUNS_ROOT/.claims) and runs it through
# rlinf_supervisor.sh, which resumes after crashes. A restarted worker first finishes the unfinished jobs it claimed
# before. Jobs whose log.txt already has DONE are skipped.
# usage: rlinf_queue.sh GPU RUNS_ROOT JOBS_FILE [DEADLINE_HOURS_PER_JOB]
#   JOBS_FILE: one job per line, "<run name> <train_rlinf_ppo.py flags...>"; blank lines and # comments ignored.
#   env: as rlinf_supervisor.sh (PY, BASE_POLICY, NUM_ENVS, CUDA_DEVICES, EGL_DEVICE, MIN_FREE_MIB, TEE), plus
#        WORKER, this worker's name in the claims (default: GPU). Give each worker its own when two share a card.
set -u
GPU=$1; ROOT=$2; JOBS=$3; HOURS=${4:-14}
HERE=$(cd "$(dirname "$0")" && pwd)
WORKER=${WORKER:-$GPU}
mkdir -p "$ROOT/.claims"
say() { echo "$(date '+%F %T') [queue $WORKER on gpu $GPU] $*" | tee -a "$ROOT/queue.log"; }
done_job() { grep -q "^DONE" "$ROOT/$1/log.txt" 2>/dev/null; }
run_job() {
  local name=$1; shift
  say "start $name: $*"
  "$HERE/rlinf_supervisor.sh" "$GPU" "$ROOT/$name" "$HOURS" "$@"
  if done_job "$name"; then say "done $name ($(grep '^DONE' "$ROOT/$name/log.txt" | tail -1))"
  else say "gave up on $name, see $ROOT/$name/supervisor.log"; fi
}
mapfile -t LINES < <(grep -v -E '^\s*(#|$)' "$JOBS")
# Unfinished jobs this worker claimed before a restart.
for line in "${LINES[@]}"; do
  read -r name flags <<< "$line"
  if [ "$(cat "$ROOT/.claims/$name/gpu" 2>/dev/null)" = "$WORKER" ] && ! done_job "$name"; then
    # shellcheck disable=SC2086
    run_job "$name" $flags
  fi
done
for line in "${LINES[@]}"; do
  read -r name flags <<< "$line"
  done_job "$name" && continue
  mkdir "$ROOT/.claims/$name" 2>/dev/null || continue
  echo "$WORKER" > "$ROOT/.claims/$name/gpu"
  # shellcheck disable=SC2086
  run_job "$name" $flags
done
say "no jobs left"
