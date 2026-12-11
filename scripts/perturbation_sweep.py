#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Success rate against severity, one perturbation at a time, on one task.

The policy is built once and the environments are built once. Between runs only the severities change, through
`PerturbationWrapper.set_severities`, which takes effect at the next reset; evaluate() resets at the start of every
batch, so each run is entirely at its own severity. Every run is the same evaluation as `src/eval_cli.py` would do
with `--parallel` and `--policy_seed`: episode e of the task starts from initial state e % 50 and draws the same flow
noise as episode e of any other evaluation keyed the same way, including the unperturbed one.

Each run writes its own events file, `<output_dir>/<perturbation>/s<severity>/events_eval.jsonl`, and a run whose
file already holds every episode is skipped, so an interrupted sweep can be relaunched with the same command.
`<output_dir>/summary.json` collects the rates.

Usage, from the repository root:

  python scripts/perturbation_sweep.py --base_policy /path/to/policy --checkpoint base \\
      --output_dir runs/sweep/task3 [--task libero_10:3] [--perturbations blur,object_mass] \\
      [--severities -1,-0.5,0.5,1] [--episodes 10] [--parallel 10]

Negative severities are run only for the perturbations whose slider goes both ways (RANGES in
src/perturbations.py); for the others they are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from action_model import SmolVLAConfig, SmolVLAForRLActionPrediction  # noqa: E402
from checkpoint import load_policy_only  # noqa: E402
from env_libero import build_env, get_task_prompts  # noqa: E402
from env_processors import make_processors  # noqa: E402
from evaluate import evaluate  # noqa: E402
from model_setup import build_model  # noqa: E402
from perturbations import FAMILY_IDS, RANGES, SEVERITY_ONE, validate_severities  # noqa: E402
from train_flow_rl import ADAPTER_ALPHA_DEFAULT, ADAPTER_RANK_DEFAULT, parse_tasks  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base_policy", required=True)
    p.add_argument("--checkpoint", required=True, help="a checkpoint file, or 'base' for the pretrained policy")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--task", default="libero_10:3")
    p.add_argument("--perturbations", default=",".join(sorted(FAMILY_IDS, key=FAMILY_IDS.get)))
    p.add_argument("--severities", default="-1,-0.75,-0.5,-0.25,0.25,0.5,0.75,1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--parallel", type=int, default=10)
    p.add_argument("--horizon", type=int, default=520)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy_seed", type=int, default=0)
    p.add_argument("--perturbation_seed", type=int, default=0)
    p.add_argument("--denoise_steps", type=int, default=10)
    p.add_argument("--action_steps", type=int, default=1)
    p.add_argument("--regime", default="expert_full_vlm_lora")
    return p.parse_args(argv)


def _complete(path: str, expected: int) -> bool:
    if not os.path.isfile(path):
        return False
    keys = {(r["task_idx"], r["batch"]) for r in map(json.loads, open(path))}
    return len(keys) >= expected


def _rate(path: str) -> dict:
    rows = [json.loads(line) for line in open(path)]
    by_episode = {}
    for r in rows:
        by_episode[r["batch"]] = r  # one record per episode; a rerun's duplicate is identical in key
    eps = sorted(by_episode.values(), key=lambda r: r["batch"])
    k = sum(bool(r["success"]) for r in eps)
    return {"successes": k, "episodes": len(eps), "rate": k / max(1, len(eps)),
            "success_steps": [r["succ_step"] for r in eps]}


def main(argv=None):
    args = parse_args(argv)
    families = [f.strip() for f in args.perturbations.split(",") if f.strip()]
    severities = [float(s) for s in args.severities.split(",") if s.strip()]
    plan = [(f, s) for f in families for s in severities if RANGES.get(f, (0.0, 1.0))[0] <= s]
    for f, s in plan:
        validate_severities({f: s})
    if args.episodes % args.parallel:
        raise SystemExit("--parallel %d must divide --episodes %d" % (args.parallel, args.episodes))
    task = parse_tasks(args.task)
    if len(task) != 1:
        raise SystemExit("--task takes one suite:index")
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    cfg = SmolVLAConfig(model_path=args.base_policy, num_steps=args.denoise_steps, noise_method="flow_ode",
                        noise_level=0.0, device=str(device), add_value_head=True)
    model = build_model(SmolVLAForRLActionPrediction, cfg, device, args.regime, ADAPTER_RANK_DEFAULT,
                        ADAPTER_ALPHA_DEFAULT, enforce_surface=False)
    if args.checkpoint != "base":
        step, changed, _ = load_policy_only(args.checkpoint, model)
        print("  [checkpoint] %s at step %d, %d tensors changed" % (args.checkpoint, step, changed), flush=True)
    else:
        step = 0
        print("  [checkpoint] base policy, zero-initialised adapters", flush=True)

    tasks = task * args.parallel
    ve, _, _, _ = build_env(tasks, args.horizon, args.seed,
                            perturbation={"severities": {}, "seed": args.perturbation_seed, "split": "eval"})
    env_pre, env_post = make_processors(tasks[0][0], model.lerobot_cfg)
    episode_ids = [tid for _suite, tid in tasks]

    summary_path = os.path.join(args.output_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.isfile(summary_path) else {"runs": {}}
    summary.update({"task": args.task, "checkpoint": args.checkpoint, "episodes": args.episodes,
                    "horizon": args.horizon, "policy_seed": args.policy_seed,
                    "perturbation_seed": args.perturbation_seed, "severity_one": SEVERITY_ONE})
    try:
        for fam, sev in plan:
            run_dir = os.path.join(args.output_dir, fam, "s%+.2f" % sev)
            events = os.path.join(run_dir, "events_eval.jsonl")
            if _complete(events, args.episodes):
                print("  [skip] %s %+.2f already complete" % (fam, sev), flush=True)
            else:
                os.makedirs(run_dir, exist_ok=True)
                if os.path.exists(events):
                    os.replace(events, events + ".partial.%d" % int(time.time()))
                ve.call("set_severities", {fam: sev})
                prompts = get_task_prompts(ve)
                with open(os.path.join(run_dir, "perturbation.json"), "w") as fh:
                    json.dump({"severities": {fam: sev}, "perturbation_seed": args.perturbation_seed,
                               "split": "eval", "severity_one": {fam: SEVERITY_ONE[fam]},
                               "instruction": prompts[0]}, fh, indent=2)
                t0 = time.time()
                evaluate(model, ve, env_pre, env_post, prompts, tasks, episodes_per_task=args.episodes,
                         seed=args.seed, horizon=args.horizon, device=device, events_path=events,
                         n_action_steps=args.action_steps, cycle=step, policy_seed=args.policy_seed,
                         episode_ids=episode_ids, copies_per_task=args.parallel)
                print("  [run] %s %+.2f done in %.0f s" % (fam, sev, time.time() - t0), flush=True)
            r = _rate(events)
            summary["runs"]["%s@%+.2f" % (fam, sev)] = {"perturbation": fam, "severity": sev, **r}
            print("  %-17s s=%+.2f  %2d/%2d  %.2f" % (fam, sev, r["successes"], r["episodes"], r["rate"]),
                  flush=True)
            with open(summary_path, "w") as fh:
                json.dump(summary, fh, indent=2)
    finally:
        ve.close()
    print("SWEEP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
