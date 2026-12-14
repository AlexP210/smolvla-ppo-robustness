#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""One evaluation entry point for every method in this repository; run through scripts/run_evaluation.sh.

    --method base         the pretrained SmolVLA alone        src/qc_eval.py --base_only
    --method ogpo         an OGPO+CA run                      src/ogpo_eval.py   (base, finetuned, steered arms)
    --method qc           a Q-chunking best-of-N critic run   src/qc_eval.py     (base, steered arms)
    --method ppo | grpo   an RLinf PPO / GRPO run             src/rlinf_eval.py  (base, trained arms)
    --method flow_rl_ppo  a run of the upstream trainer       src/eval_cli.py    (one arm per call)

Every method is evaluated the way it acts in training. For ogpo, qc, ppo and grpo the acting settings (actions per
decision, denoising steps, episode length, candidates, sigma0) and the task are read from the run's own
summary.json (`args`, written by its trainer) and passed to the evaluator; a --tasks that names another task is
refused. A run without summary.json (still training) is evaluated at its trainer's defaults, with a warning, and
then needs --tasks. flow_rl_ppo checkpoints record their own settings and eval_cli.py refuses a mismatch.

Matching. base, ogpo, qc, ppo and grpo all run through `qc_eval.run_eval`: episode i of an evaluation starts from
initial state i % 50 with reset seed and initial flow noise keyed on (--seed, i), and its perturbation keyed on
(--perturbation_seed, task, i). None of these depend on the checkpoint or the method, so every checkpoint of every
one of these methods is scored on the same episodes, and 50 episodes visit all 50 initial states. The evaluation
seed is --seed (default 0) for every checkpoint, never the run's training seed. flow_rl_ppo uses its own evaluator
(src/evaluate.py) with --noise_key task: its checkpoints are matched with each other and with
`--method flow_rl_ppo --checkpoint base`, but not episode for episode with the other methods.

Output: <output_dir>/<condition>/<suite>_task<N>/ (flow_rl_ppo: <output_dir>/<condition>/), where <condition> is
"nominal" or the perturbation label, e.g. color_shift_upto_seen3. Each holds the evaluator's records and summary,
plus eval_command.txt and eval_settings.json saying exactly what was run. An existing summary is not overwritten
unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
METHODS = ("base", "ogpo", "qc", "ppo", "grpo", "flow_rl_ppo")
PERTURB_NAMES = ("brightness", "color_shift", "joint_damping")
ALL_LIBERO_10 = ",".join("libero_10:%d" % i for i in range(10))

# Acting settings each method's trainer uses by default, and which of them its evaluator takes.
TRAIN_DEFAULTS = {
    "ogpo": {"chunk_h": 10, "denoise_steps": 10, "episode_length": 520, "n_candidates": 8, "sigma0": 0.05},
    "qc": {"chunk_h": 10, "denoise_steps": 10, "episode_length": 520, "n_candidates": 16},
    "rlinf": {"chunk_h": 10, "denoise_steps": 10, "episode_length": 520},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--method", choices=METHODS, default=None,
                   help="what is evaluated (omitted: flow_rl_ppo, the original behaviour of run_evaluation.sh)")
    p.add_argument("--checkpoint", default=None,
                   help="ogpo: run dir, checkpoint generation dir or actor.pt; qc: run dir or critic.pt; ppo/grpo: "
                        "run dir, its ckpt dir, or one .pt file (e.g. ckpt_ep000800.pt); flow_rl_ppo: one step_*.pt "
                        "or 'base'; base: none")
    p.add_argument("--base_policy", required=True, help="the downloaded HuggingFaceVLA/smolvla_libero directory")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--tasks", default=None,
                   help="suite:index list. Trained single-task methods default to the run's task; base and "
                        "flow_rl_ppo default to all 10 libero_10 tasks")
    p.add_argument("--episodes", type=int, default=50, help="episodes per task (50 visits all 50 initial states)")
    p.add_argument("--seed", type=int, default=0, help="evaluation seed, the same for every checkpoint")
    p.add_argument("--num_envs", type=int, default=10, help="simulator workers (not used by flow_rl_ppo)")
    p.add_argument("--action_steps", type=int, default=None,
                   help="base: actions executed per decision (default 10, as ogpo/qc/ppo/grpo act); "
                        "flow_rl_ppo: as eval_cli.py (default 1)")
    p.add_argument("--force", action="store_true", help="re-run a condition whose summary already exists")
    p.add_argument("--dry_run", action="store_true", help="print the commands without running them")
    # perturbation, passed through to every evaluator
    p.add_argument("--perturbation", choices=PERTURB_NAMES, default=None)
    level = p.add_mutually_exclusive_group()
    level.add_argument("--perturb_upto", type=int, choices=(1, 2, 3), default=None)
    level.add_argument("--perturb_at", type=int, choices=(1, 2, 3), default=None)
    p.add_argument("--perturb_split", choices=("seen", "unseen"), default="seen")
    p.add_argument("--perturbation_seed", type=int, default=0)
    # flow_rl_ppo only, as eval_cli.py takes them
    p.add_argument("--horizon", type=int, default=520)
    p.add_argument("--policy_seed", type=int, default=0)
    p.add_argument("--denoise_steps", type=int, default=10)
    p.add_argument("--regime", default="expert_full_vlm_lora")
    p.add_argument("--noise_key", choices=("task", "slot"), default="task")
    p.add_argument("extra", nargs="*", help="after --: extra flags for the underlying evaluator")
    args = p.parse_args(argv)
    if args.method is None:
        if args.checkpoint is None:
            p.error("--method is required (base, ogpo, qc, ppo, grpo, flow_rl_ppo)")
        args.method = "flow_rl_ppo"
        print("[eval] no --method given: evaluating as flow_rl_ppo, the original behaviour of this script",
              flush=True)
    if args.method == "base" and args.checkpoint is not None:
        p.error("--method base takes no --checkpoint")
    if args.method not in ("base",) and args.checkpoint is None:
        p.error("--method %s needs --checkpoint" % args.method)
    if args.action_steps is not None and args.method not in ("base", "flow_rl_ppo"):
        p.error("--action_steps is read from the run for --method %s; it is not set by hand" % args.method)
    level_value = args.perturb_upto if args.perturb_upto is not None else args.perturb_at
    if (args.perturbation is None) != (level_value is None):
        p.error("--perturbation needs exactly one of --perturb_upto L / --perturb_at L, and they need it")
    if args.episodes < 1:
        p.error("--episodes must be at least 1")
    return args


def condition_label(args) -> str:
    if args.perturbation is None:
        return "nominal"
    mode, level = ("upto", args.perturb_upto) if args.perturb_upto is not None else ("at", args.perturb_at)
    return "%s_%s_%s%d" % (args.perturbation, mode, args.perturb_split, level)


def perturbation_flags(args):
    if args.perturbation is None:
        return []
    flags = ["--perturbation", args.perturbation]
    flags += ["--perturb_upto", str(args.perturb_upto)] if args.perturb_upto is not None else \
             ["--perturb_at", str(args.perturb_at)]
    return flags + ["--perturb_split", args.perturb_split, "--perturbation_seed", str(args.perturbation_seed)]


def parse_tasks(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        suite, _, idx = part.partition(":")
        if not idx.isdigit():
            raise SystemExit("--tasks takes suite:index pairs, got %r" % part)
        out.append((suite, int(idx)))
    if not out:
        raise SystemExit("--tasks names no task")
    return out


def find_run_dir(path):
    """The training run directory: the nearest directory, at or above `path` (up to 4 levels), holding a
    summary.json; failing that, the nearest holding a train_state.json. Checkpoint generation directories carry
    their own train_state.json, so summary.json is looked for first."""
    start = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    levels, d = [], start
    for _ in range(4):
        levels.append(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    for name in ("summary.json", "train_state.json"):
        for d in levels:
            if os.path.isfile(os.path.join(d, name)):
                return d
    return None


def run_settings(run_dir, family):
    """(training args, source): the run's recorded args, or the trainer defaults when it has none yet."""
    if run_dir:
        path = os.path.join(run_dir, "summary.json")
        if os.path.isfile(path):
            with open(path) as fh:
                recorded = json.load(fh).get("args")
            if recorded:
                return recorded, path
    print("[eval] WARNING: no summary.json with training args found for this run (still training?). Using the %s "
          "trainer's defaults %s; pass --tasks to name the task." % (family, TRAIN_DEFAULTS[family]), flush=True)
    return dict(TRAIN_DEFAULTS[family]), "trainer defaults"


def resolve_task(args, recorded):
    """The single task a trained run is evaluated on: the run's own, or --tasks when the run does not say."""
    run_task = None
    if recorded.get("task_id") is not None:
        run_task = (recorded.get("suite", "libero_10"), int(recorded["task_id"]))
    asked = parse_tasks(args.tasks) if args.tasks else None
    if asked is not None and len(asked) != 1:
        raise SystemExit("--method %s evaluates the one task its run trained on; --tasks names %d"
                         % (args.method, len(asked)))
    if run_task and asked and asked[0] != run_task:
        raise SystemExit("--tasks %s:%d disagrees with the run, which trained on %s:%d"
                         % (asked[0] + run_task))
    task = run_task or (asked[0] if asked else None)
    if task is None:
        raise SystemExit("the run records no task; pass --tasks suite:index")
    return task


def resolve_ogpo(path):
    """(actor.pt, critic.pt, run dir), pinned to one checkpoint generation so a later save cannot swap it."""
    path = os.path.abspath(path)
    if os.path.isfile(path):
        gen = os.path.dirname(os.path.realpath(path))
    elif os.path.isdir(os.path.join(path, "checkpoint")):
        gen = os.path.realpath(os.path.join(path, "checkpoint"))
    else:
        gen = os.path.realpath(path)
    actor, critic = os.path.join(gen, "actor.pt"), os.path.join(gen, "critic.pt")
    for f in (actor, critic):
        if not os.path.isfile(f):
            raise SystemExit("OGPO checkpoint file missing: %s" % f)
    return actor, critic, find_run_dir(path)


def resolve_qc(path):
    path = os.path.abspath(path)
    critic = path if os.path.isfile(path) else os.path.join(path, "critic.pt")
    if not os.path.isfile(critic):
        raise SystemExit("QC critic missing: %s" % critic)
    return critic, find_run_dir(path)


def resolve_rlinf(path):
    """(flag, value, run dir): a file is loaded as named; a directory through its latest.txt."""
    path = os.path.abspath(path)
    if os.path.isfile(path):
        return "--checkpoint", path, find_run_dir(path)
    ckpt = path if os.path.isfile(os.path.join(path, "latest.txt")) else os.path.join(path, "ckpt")
    if not os.path.isfile(os.path.join(ckpt, "latest.txt")):
        raise SystemExit("no latest.txt in %s or %s/ckpt; name a checkpoint file instead" % (path, path))
    with open(os.path.join(ckpt, "latest.txt")) as fh:
        latest = os.path.join(ckpt, fh.read().strip())
    return "--checkpoint", latest, find_run_dir(path)  # pinned to the file latest.txt names now


def jobs(args):
    """(output dir, command, settings) for every evaluator call this request needs."""
    py, label = sys.executable, condition_label(args)
    pert, extra = perturbation_flags(args), list(args.extra)
    common = ["--base_policy", args.base_policy, "--episodes", str(args.episodes), "--seed", str(args.seed),
              "--num_envs", str(args.num_envs)]
    out = []

    def task_dir(suite, tid):
        return os.path.join(args.output_dir, label, "%s_task%d" % (suite, tid))

    if args.method == "base":
        chunk = 10 if args.action_steps is None else args.action_steps
        for suite, tid in parse_tasks(args.tasks or ALL_LIBERO_10):
            d = task_dir(suite, tid)
            cmd = [py, os.path.join(SRC, "qc_eval.py"), "--base_only", "--task_id", str(tid), "--suite", suite,
                   "--output_dir", d, "--chunk_h", str(chunk), "--denoise_steps", "10", "--episode_length", "520",
                   *common, *pert, *extra]
            out.append((d, cmd, {"acting": {"chunk_h": chunk, "denoise_steps": 10, "episode_length": 520},
                                 "settings_source": "base defaults"}))
    elif args.method == "ogpo":
        actor, critic, run_dir = resolve_ogpo(args.checkpoint)
        rec, source = run_settings(run_dir, "ogpo")
        suite, tid = resolve_task(args, rec)
        act = {k: rec.get(k, v) for k, v in TRAIN_DEFAULTS["ogpo"].items()}
        d = task_dir(suite, tid)
        cmd = [py, os.path.join(SRC, "ogpo_eval.py"), "--task_id", str(tid), "--suite", suite, "--output_dir", d,
               "--actor", actor, "--critic", critic, *sum((["--" + k, str(v)] for k, v in act.items()), []),
               *common, *pert, *extra]
        out.append((d, cmd, {"acting": act, "settings_source": source, "actor": actor, "critic": critic}))
    elif args.method == "qc":
        critic, run_dir = resolve_qc(args.checkpoint)
        rec, source = run_settings(run_dir, "qc")
        suite, tid = resolve_task(args, rec)
        act = {k: rec.get(k, v) for k, v in TRAIN_DEFAULTS["qc"].items()}
        d = task_dir(suite, tid)
        cmd = [py, os.path.join(SRC, "qc_eval.py"), "--task_id", str(tid), "--suite", suite, "--output_dir", d,
               "--critic", critic, *sum((["--" + k, str(v)] for k, v in act.items()), []), *common, *pert, *extra]
        out.append((d, cmd, {"acting": act, "settings_source": source, "critic": critic}))
    elif args.method in ("ppo", "grpo"):
        flag, ckpt, run_dir = resolve_rlinf(args.checkpoint)
        rec, source = run_settings(run_dir, "rlinf")
        recipe = rec.get("recipe")
        if recipe is not None and not str(recipe).startswith(args.method):
            raise SystemExit("--method %s, but the run was trained with --recipe %s" % (args.method, recipe))
        suite, tid = resolve_task(args, rec)
        act = {k: rec.get(k, v) for k, v in TRAIN_DEFAULTS["rlinf"].items()}
        d = task_dir(suite, tid)
        cmd = [py, os.path.join(SRC, "rlinf_eval.py"), "--task_id", str(tid), "--suite", suite, "--output_dir", d,
               flag, ckpt, *sum((["--" + k, str(v)] for k, v in act.items()), []), *common, *pert, *extra]
        out.append((d, cmd, {"acting": act, "settings_source": source, "checkpoint": ckpt, "recipe": recipe}))
    else:  # flow_rl_ppo
        d = os.path.join(args.output_dir, label)
        which = ["--base_only"] if args.checkpoint == "base" else ["--checkpoint", os.path.abspath(args.checkpoint)]
        cmd = [py, os.path.join(SRC, "eval_cli.py"), "--tasks", args.tasks or ALL_LIBERO_10,
               "--base_policy", args.base_policy, *which, "--output_dir", d, "--episodes", str(args.episodes),
               "--horizon", str(args.horizon), "--seed", str(args.seed), "--policy_seed", str(args.policy_seed),
               "--denoise_steps", str(args.denoise_steps),
               "--action_steps", str(1 if args.action_steps is None else args.action_steps),
               "--regime", args.regime, "--noise_key", args.noise_key, *pert, *extra]
        out.append((d, cmd, {"settings_source": "checked by eval_cli.py against the checkpoint"}))
    return out


def done_marker(d, method):
    if method == "flow_rl_ppo":
        return None  # eval_cli appends to a per-condition events file and gates on completeness itself
    return os.path.join(d, "summary.json")


def main(argv=None):
    args = parse_args(argv)
    todo = jobs(args)
    failed = 0
    for d, cmd, settings in todo:
        marker = done_marker(d, args.method)
        if marker and os.path.exists(marker) and not args.force:
            print("[eval] skip %s: %s exists (--force re-runs it)" % (d, marker), flush=True)
            continue
        line = " ".join(shlex.quote(c) for c in cmd)
        print("[eval] %s -> %s\n  %s" % (args.method, d, line), flush=True)
        if args.dry_run:
            continue
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "eval_command.txt"), "w") as fh:
            fh.write(line + "\n")
        with open(os.path.join(d, "eval_settings.json"), "w") as fh:
            json.dump({"method": args.method, "condition": condition_label(args), "episodes": args.episodes,
                       "eval_seed": args.seed, "perturbation_seed": args.perturbation_seed, **settings}, fh, indent=2)
        rc = subprocess.call(cmd, cwd=REPO)
        if rc != 0:
            failed += 1
            print("[eval] FAILED (rc=%d): %s" % (rc, d), flush=True)
    if args.dry_run:
        print("[eval] dry run: %d evaluation(s) listed, none run" % len(todo), flush=True)
    else:
        print("[eval] %d of %d evaluations failed" % (failed, len(todo)) if failed else
              "[eval] all %d evaluations finished" % len(todo), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
