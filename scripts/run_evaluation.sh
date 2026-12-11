#!/usr/bin/env bash
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
#
# Matched evaluation of one checkpoint with src/eval_cli.py.
#
# Defaults: all 10 libero_10 tasks, 50 episodes per task (one per stored initial state, since batch b uses state
# b % 50), horizon 520 (the suite limit), deterministic ODE sampling with seeded initial flow noise.
#
# Run it once per checkpoint with the same settings and the runs are paired: the same initial states, and the same
# x1 noise for each (env, batch, decision), because --policy_seed keys the noise on those alone.
# --env_seed is deliberately not passed: it would pin every env to one initial state (episode_id % 50) for every
# batch instead of covering all 50.
#
# Usage:
#   bash scripts/run_evaluation.sh --checkpoint <run>/step_000020.pt --base_policy <policy dir> \
#       --output_dir <dir> [--tasks ...] [--episodes N] [--horizon N] [--seed N] [--policy_seed N] \
#       [--denoise_steps N] [--action_steps N] [--regime R] [--gpu 0|1] [-- <extra eval_cli flags>]
#
# --checkpoint base scores the pretrained policy instead (eval_cli --base_only): the model is built under --regime
# with zero-initialised adapters, so it acts exactly as the pretrained policy, and records are labelled cycle 0.
# Give it the same --regime, --denoise_steps and --action_steps as the run it will be compared with.
#
# --parallel N runs N copies of each task side by side (N must divide --episodes): the same initial states and the
# same flow noise as N = 1, in fewer batches. --perturb NAME=SEVERITY (repeatable) applies a perturbation from
# src/perturbations.py, seeded by --perturbation_seed (default 0). Without --perturb the environment is the
# unperturbed one.
#
# --gpu N puts both the policy and the simulators' rendering on physical GPU N (as nvidia-smi numbers it). Without
# it, CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID are taken from the caller's environment. On the two-GPU lab
# machine EGL lists the GPUs in the opposite order to CUDA, so the same number for both renders on the other card;
# --gpu lists both cards, the chosen one first, and gives EGL the other index (robosuite requires the EGL id to
# appear in CUDA_VISIBLE_DEVICES).
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CHECKPOINT=""
BASE_POLICY=""
OUTPUT_DIR=""
TASKS="libero_10:0,libero_10:1,libero_10:2,libero_10:3,libero_10:4,libero_10:5,libero_10:6,libero_10:7,libero_10:8,libero_10:9"
EPISODES=50
HORIZON=520
SEED=0
POLICY_SEED=0
DENOISE_STEPS=10
ACTION_STEPS=1
REGIME="expert_full_vlm_lora"
PARALLEL=1
PERTURBATION_SEED=0
PERTURB=()
EXTRA=()
GPU=

usage () { awk 'NR >= 5 && !/^#/ {exit} NR >= 5 {sub(/^# ?/, ""); print}' "${BASH_SOURCE[0]}"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint)    CHECKPOINT="$2"; shift 2 ;;
    --base_policy)   BASE_POLICY="$2"; shift 2 ;;
    --output_dir)    OUTPUT_DIR="$2"; shift 2 ;;
    --tasks)         TASKS="$2"; shift 2 ;;
    --episodes)      EPISODES="$2"; shift 2 ;;
    --horizon)       HORIZON="$2"; shift 2 ;;
    --seed)          SEED="$2"; shift 2 ;;
    --policy_seed)   POLICY_SEED="$2"; shift 2 ;;
    --denoise_steps) DENOISE_STEPS="$2"; shift 2 ;;
    --action_steps)  ACTION_STEPS="$2"; shift 2 ;;
    --regime)        REGIME="$2"; shift 2 ;;
    --parallel)      PARALLEL="$2"; shift 2 ;;
    --perturb)       PERTURB+=(--perturb "$2"); shift 2 ;;
    --perturbation_seed) PERTURBATION_SEED="$2"; shift 2 ;;
    --gpu)           GPU="$2"; shift 2 ;;
    --env_seed)      echo "run_evaluation.sh: --env_seed is not supported here; it repeats one initial state per env" \
                          "for every batch. Call src/eval_cli.py directly if you really want it." >&2; exit 2 ;;
    -h|--help)       usage; exit 0 ;;
    --)              shift; EXTRA=("$@"); break ;;
    *)               echo "run_evaluation.sh: unknown argument $1 (put eval_cli flags after --)" >&2; exit 2 ;;
  esac
done

missing=()
[ -n "$CHECKPOINT" ]  || missing+=("--checkpoint")
[ -n "$BASE_POLICY" ] || missing+=("--base_policy")
[ -n "$OUTPUT_DIR" ]  || missing+=("--output_dir")
if [ ${#missing[@]} -gt 0 ]; then
  echo "run_evaluation.sh: missing ${missing[*]}" >&2
  usage >&2
  exit 2
fi

# Same headless settings as scripts/launch.sh: hardware EGL on the first visible GPU, and an allocator that does
# not fragment over a long evaluation. Each is overridable from the caller's environment.
case "$GPU" in
  "") ;;
  0) export CUDA_VISIBLE_DEVICES=0,1 MUJOCO_EGL_DEVICE_ID=1 ;;
  1) export CUDA_VISIBLE_DEVICES=1,0 MUJOCO_EGL_DEVICE_ID=0 ;;
  *) echo "run_evaluation.sh: --gpu must be 0 or 1" >&2; exit 2 ;;
esac
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
_egl_device=0
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && _egl_device=${CUDA_VISIBLE_DEVICES%%,*}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-$_egl_device}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PY="${EVAL_PY:-}"
[ -n "$PY" ] || { command -v python >/dev/null 2>&1 && PY=python || PY=python3; }

mkdir -p "$OUTPUT_DIR"
if [ "$CHECKPOINT" = "base" ]; then
  which=(--base_only)
else
  which=(--checkpoint "$CHECKPOINT")
fi
cmd=("$PY" "$ROOT/src/eval_cli.py"
     --tasks "$TASKS"
     --base_policy "$BASE_POLICY"
     "${which[@]}"
     --output_dir "$OUTPUT_DIR"
     --episodes "$EPISODES"
     --horizon "$HORIZON"
     --seed "$SEED"
     --policy_seed "$POLICY_SEED"
     --denoise_steps "$DENOISE_STEPS"
     --action_steps "$ACTION_STEPS"
     --regime "$REGIME"
     --parallel "$PARALLEL"
     --perturbation_seed "$PERTURBATION_SEED"
     ${PERTURB[@]+"${PERTURB[@]}"}
     ${EXTRA[@]+"${EXTRA[@]}"})

# Recorded next to the results so two output directories can be checked for matching settings.
printf '%q ' "${cmd[@]}" > "$OUTPUT_DIR/eval_command.txt"
echo >> "$OUTPUT_DIR/eval_command.txt"
echo "running: $(cat "$OUTPUT_DIR/eval_command.txt")"

exec "${cmd[@]}"
