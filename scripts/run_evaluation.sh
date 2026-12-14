#!/usr/bin/env bash
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
#
# Evaluate any method in this repository, with or without a perturbation. The work is done by
# scripts/eval_dispatch.py; this wrapper sets the headless rendering and threading environment first.
#
#   bash scripts/run_evaluation.sh --method base        --base_policy <dir> --output_dir <dir> [--tasks libero_10:2,...]
#   bash scripts/run_evaluation.sh --method ogpo        --checkpoint <run dir>      --base_policy <dir> --output_dir <dir>
#   bash scripts/run_evaluation.sh --method qc          --checkpoint <run dir>      ...
#   bash scripts/run_evaluation.sh --method ppo|grpo    --checkpoint <run dir|.pt>  ...
#   bash scripts/run_evaluation.sh --method flow_rl_ppo --checkpoint <step_N.pt|base> ...
#
# Common options: --episodes N (default 50: all 50 initial states once), --seed N (evaluation seed, default 0, the
# same for every checkpoint), --num_envs N (default 10), --force, --dry_run.
# Perturbation: --perturbation brightness|color_shift|joint_damping with --perturb_upto L (each episode draws its
# severity uniformly from 1 up to and including L) or --perturb_at L (every episode at L); --perturb_split
# seen|unseen (default seen); --perturbation_seed N (default 0).
#
# ogpo, qc, ppo and grpo are evaluated with the acting settings and task their run recorded in its summary.json;
# base defaults to the same 10 actions per decision (--action_steps to change). All of these share episodes:
# same initial states, reset seeds, initial flow noise and perturbations for every checkpoint. flow_rl_ppo keeps
# its own evaluator (src/eval_cli.py, 1 action per decision unless --action_steps) and is matched within itself.
# Without --method the original behaviour is kept: --checkpoint is evaluated as flow_rl_ppo.
# Results: <output_dir>/<nominal|perturbation label>/<suite>_task<N>/. See scripts/eval_dispatch.py for details.
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "${1:-}" in
  -h|--help) sed -n '5,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

# Hardware EGL on the first visible GPU, an allocator that does not fragment over a long evaluation, and one CPU
# thread per math library: image perturbations run on the CPU every step, and unbounded thread pools there
# oversubscribe a shared machine. Each is overridable from the caller's environment.
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
_egl_device=0
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && _egl_device=${CUDA_VISIBLE_DEVICES%%,*}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-$_egl_device}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
for _v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS; do
  export "$_v=${!_v:-1}"
done
export PYTHONDONTWRITEBYTECODE=${PYTHONDONTWRITEBYTECODE:-1}

PY="${EVAL_PY:-}"
[ -n "$PY" ] || { command -v python >/dev/null 2>&1 && PY=python || PY=python3; }

exec "$PY" "$ROOT/scripts/eval_dispatch.py" "$@"
