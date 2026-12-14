# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Paired evaluation of an OGPO+CA run against the original SmolVLA on the same episodes.

Every episode id fixes the initial state (id % 50), the simulator reset seed and the pinned noise of candidate 0 at each
decision, exactly as `qc_eval.py` does, so the base arm here is the same arm QC is compared against. Three arms:

  base       original SmolVLA weights, deterministic chain, candidate 0 (identical to the QC base arm)
  finetuned  OGPO expert (EMA weights), deterministic chain, candidate 0, no critic: the policy on its own
  steered    OGPO expert (EMA weights), stochastic chain, N=8 candidates (candidate 0 on the pinned noise), the target
             critic's pick: how the method acts during training

`summary.json` carries the paired statistics of steered and of finetuned, each against base.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_perturbation import add_cli_args as add_perturbation_args, from_cli_args, task_key  # noqa: E402
from init_states import parse_states  # noqa: E402
from ogpo_agent import ExpertEMA, OgpoCritic, enable_sdpa, expert_params, sample_candidates_ogpo  # noqa: E402
from qc_eval import build_frozen_model, run_eval, set_egl_device_from_cuda_visible, summarize  # noqa: E402
from qc_wandb import WandbLogger, add_wandb_args  # noqa: E402


def main(argv=None, *, env_factory=None) -> int:
    ap = argparse.ArgumentParser(description="Paired base / finetuned / steered evaluation of an OGPO+CA run")
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--base_policy", required=True)
    ap.add_argument("--critic", required=True, help="critic.pt written by train_ogpo")
    ap.add_argument("--actor", required=True, help="actor.pt written by train_ogpo")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--chunk_h", type=int, default=10)
    ap.add_argument("--n_candidates", type=int, default=8)
    ap.add_argument("--sigma0", type=float, default=0.05)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--episode_length", type=int, default=520)
    ap.add_argument("--denoise_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_states", default=None)
    add_perturbation_args(ap)
    add_wandb_args(ap)
    args = ap.parse_args(argv)
    condition = from_cli_args(args, ap.error)  # validated before any work; attached after the logger copies args
    init_states = parse_states(args.init_states)
    os.makedirs(args.output_dir, exist_ok=True)
    wb = WandbLogger(args, args.output_dir, mode=args.wandb_mode, project=args.wandb_project,
                     run_name=args.wandb_run_name)
    args.perturbation_condition = condition
    try:
        return _main(args, init_states, wb, env_factory=env_factory)
    finally:
        wb.finish(summary_path=os.path.join(args.output_dir, "summary.json"), critic_path=args.critic)


def _main(args, init_states, wb, *, env_factory=None) -> int:
    set_egl_device_from_cuda_visible()
    from env_libero import build_env, get_task_prompts
    from env_processors import make_processors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    memory_budget = os.environ.get("OGPO_CUDA_BUDGET_MIB")
    if memory_budget:
        if device.type != "cuda":
            raise RuntimeError("CUDA is unavailable for this scheduled run")
        total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1, int(memory_budget) / total_mib), 0)
    model = build_frozen_model(args.base_policy, device, args.denoise_steps)
    ck = torch.load(args.actor, map_location="cpu", weights_only=False)
    ema_state = {"live": ck["expert"]["ema"], "ema": ck["expert"]["ema"]}   # evaluation uses the EMA weights
    critic = OgpoCritic.load(args.critic, device=device)
    tasks = [(args.suite, args.task_id)] * args.num_envs
    ve, _, _, _ = (env_factory or build_env)(tasks, args.episode_length, args.seed)
    try:
        env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
        base, finetuned, steered, seconds = evaluate_arms(
            args, model, ema_state, critic, ve, env_pre, env_post, get_task_prompts(ve), device,
            init_states=init_states,
        )
    finally:
        ve.close()

    summary = summarize(base, steered)
    summary["finetuned_vs_base"] = {k: v for k, v in summarize(base, finetuned).items() if k != "per_init_state"}
    summary["seconds"] = seconds
    cond = args.perturbation_condition
    summary["perturbation"] = None if cond is None else cond.describe()
    summary["args"] = {k: v for k, v in vars(args).items() if k != "perturbation_condition"}
    with open(os.path.join(args.output_dir, "eval_records.jsonl"), "w") as fh:
        for r in base + finetuned + steered:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.output_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    wb.log_eval(summary, 0, 0)
    print("DONE", json.dumps({"base": summary["base"], "steered": summary["steered"],
                              "finetuned": summary["finetuned_vs_base"]["steered"]}), flush=True)
    return 0


def evaluate_arms(args, model, ema_state, critic, ve, env_pre, env_post, prompts, device, *, init_states=None):
    """Evaluate three paired arms on a caller-owned LIBERO vector environment.

    The model starts with the pretrained expert. This replaces its expert with
    the EMA weights after evaluating the base arm.
    """
    ids = list(range(args.episodes))
    common = dict(episode_ids=ids, n_candidates=1, chunk_h=args.chunk_h, horizon=args.episode_length,
                  policy_seed=args.seed, env_seed=args.seed, device=device, init_states=init_states,
                  perturbation=getattr(args, "perturbation_condition", None),
                  task_key=task_key(args.suite, args.task_id))
    t0 = time.time()

    # arm 1: original weights, run before the expert is cast to float32 so it is numerically the QC base arm
    base = run_eval(model, None, ve, env_pre, env_post, prompts, mode="base", **common)
    print(f"  [eval] base arm complete ({len(base)} episodes)", flush=True)

    # arms 2 and 3 use the OGPO expert (float32 master weights, as in training)
    if os.environ.get("OGPO_SDPA") == "1":
        enable_sdpa(model)
    params = expert_params(model)
    ema = ExpertEMA(params, 0.0)
    ema.load_state_dict(ema_state)
    ema.load_into_live()
    finetuned = run_eval(model, None, ve, env_pre, env_post, prompts, mode="base", **common)
    print(f"  [eval] fine-tuned EMA arm complete ({len(finetuned)} episodes)", flush=True)
    for r in finetuned:
        r["mode"] = "finetuned"

    def sample_fn(obs, n, h, base_noise, gen):
        return sample_candidates_ogpo(model, None, obs, args.n_candidates, h, sigma0=args.sigma0,
                                      base_noise=base_noise, generator=gen)

    def select_fn(res, gen):
        idx, _ = critic.select_bon(res["features"], res["state"], res["candidates"], generator=gen)
        return idx.to(res["candidates"].device)

    steered = run_eval(model, None, ve, env_pre, env_post, prompts, mode="steered", sample_fn=sample_fn,
                       select_fn=select_fn, **{**common, "n_candidates": args.n_candidates})
    return base, finetuned, steered, time.time() - t0


if __name__ == "__main__":
    raise SystemExit(main())
