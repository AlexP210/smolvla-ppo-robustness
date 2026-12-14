# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Paired evaluation of an RLinf-PPO fine-tuned SmolVLA against the pretrained policy, on QC's episodes.

Both arms run through `qc_eval.run_eval` in its single-candidate ("base") mode: every episode id fixes the initial
state, the simulator reset seed and the initial flow noise at each decision, and the chunk is integrated with the
deterministic Euler path. The pretrained arm is therefore exactly the base arm of the QC best-of-N evaluation, and
the fine-tuned arm differs from it only in the action expert's weights. `summarize` reports the fine-tuned arm under
the key `steered` (QC's name for the arm being tested); `trained` is an alias.

The model is built here too, so training and evaluation construct the trainable surface the same way.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Optional, Sequence

import torch

try:
    from .eval_perturbation import add_cli_args as add_perturbation_args, from_cli_args, task_key
    from .init_states import parse_states
    from .qc_eval import build_frozen_model, run_eval, set_egl_device_from_cuda_visible, summarize
except ImportError:
    from eval_perturbation import add_cli_args as add_perturbation_args, from_cli_args, task_key
    from init_states import parse_states
    from qc_eval import build_frozen_model, run_eval, set_egl_device_from_cuda_visible, summarize

# Parameters opened in the RLinf port. RLinf's `train_expert_only` trains the action expert and the projections
# around it while the vision-language model stays frozen. SmolVLA embeds the proprio state into the backbone's
# prefix (pi0 puts it in the expert's suffix), so `state_proj` stays frozen with the backbone: training it would
# mean back-propagating through the whole frozen backbone.
FROZEN_HEAD_KEYS = ("state_proj",)


def build_policy(base_policy: str, device, *, denoise_steps: int, noise_level: float, train: bool = True):
    """The SmolVLA policy with a value head; when `train`, the action expert and action head are trainable."""
    try:
        from .action_model import SmolVLAConfig, SmolVLAForRLActionPrediction
        from .model_setup import build_model, open_action_head, print_manifest
    except ImportError:
        from action_model import SmolVLAConfig, SmolVLAForRLActionPrediction
        from model_setup import build_model, open_action_head, print_manifest
    cfg = SmolVLAConfig(model_path=base_policy, num_steps=int(denoise_steps), noise_level=float(noise_level),
                        device=str(device), noise_method="flow_sde", add_value_head=True,
                        detach_critic_input=True)
    model = build_model(SmolVLAForRLActionPrediction, cfg, device, "full", 8, 16, enforce_surface=train)
    open_action_head(model.flow_model)
    for name, p in model.flow_model.named_parameters():
        if any(k in name for k in FROZEN_HEAD_KEYS):
            p.requires_grad = False
    print("  [rlinf] trainable: action expert, action_in_proj, action_out_proj, action_time_mlp, value head; "
          "frozen: vision, language backbone, state_proj", flush=True)
    print_manifest(model)
    if not train:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
    return model


def paired_eval(trained_model, base_policy: str, ve, env_pre, env_post, prompts, *, episode_ids: Sequence[int],
                chunk_h: int, horizon: int, seed: int, device, base_denoise_steps: int,
                init_states: Optional[Sequence[int]] = None, base_records: Optional[List[dict]] = None,
                perturbation=None, task_key: int = 0):
    """Run the fine-tuned arm (and the pretrained arm unless `base_records` is given). Returns (summary, base,
    trained). The workers must hold the full initial-state table; training callers re-set their states after.
    `perturbation` (an `eval_perturbation.EvalPerturbation`) applies the same per-episode draw to both arms."""
    common = dict(episode_ids=list(episode_ids), n_candidates=1, chunk_h=chunk_h, horizon=horizon,
                  policy_seed=seed, env_seed=seed, device=device, init_states=init_states,
                  perturbation=perturbation, task_key=task_key)
    was_training = trained_model.training
    trained_model.eval()
    try:
        trained = run_eval(trained_model, None, ve, env_pre, env_post, prompts, mode="base", **common)
    finally:
        trained_model.train(was_training)
    for r in trained:
        r["mode"] = "trained"
    if base_records is None:
        base_model = build_frozen_model(base_policy, device, base_denoise_steps)
        base_records = run_eval(base_model, None, ve, env_pre, env_post, prompts, mode="base", **common)
        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summ = summarize(base_records, trained)
    summ["trained"] = summ["steered"]
    return summ, base_records, trained


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paired evaluation of an RLinf-PPO checkpoint against the base policy")
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--base_policy", required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--checkpoint_dir", help="the run's ckpt directory written by train_rlinf_ppo (uses latest.txt)")
    which.add_argument("--checkpoint", help="one checkpoint file, e.g. <run>/ckpt_ep000800.pt or <run>/ckpt/step_N.pt")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--chunk_h", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--episode_length", type=int, default=520)
    ap.add_argument("--denoise_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_states", default=None,
                    help="initial states to cycle through (episode i uses states[i %% len]); default all 50")
    add_perturbation_args(ap)
    args = ap.parse_args(argv)
    condition = from_cli_args(args, ap.error)
    try:
        init_states = parse_states(args.init_states)
    except ValueError as exc:
        raise SystemExit("--init_states: %s" % exc)
    set_egl_device_from_cuda_visible()
    try:
        from .env_libero import build_env, get_task_prompts
        from .env_processors import make_processors
    except ImportError:
        from env_libero import build_env, get_task_prompts
        from env_processors import make_processors
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_policy(args.base_policy, device, denoise_steps=args.denoise_steps, noise_level=0.0, train=False)
    if args.checkpoint:
        ckpt_path, latest = args.checkpoint, os.path.basename(args.checkpoint)
    else:
        with open(os.path.join(args.checkpoint_dir, "latest.txt")) as fh:
            latest = fh.read().strip()
        ckpt_path = os.path.join(args.checkpoint_dir, latest)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    print("  [eval] loaded %s (update %d)" % (latest, int(payload["step"])), flush=True)
    tasks = [(args.suite, args.task_id)] * args.num_envs
    ve, _, _, _ = build_env(tasks, args.episode_length, args.seed)
    env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
    prompts = get_task_prompts(ve)
    t0 = time.time()
    summ, base, trained = paired_eval(model, args.base_policy, ve, env_pre, env_post, prompts,
                                      episode_ids=range(args.episodes), chunk_h=args.chunk_h,
                                      horizon=args.episode_length, seed=args.seed, device=device,
                                      base_denoise_steps=args.denoise_steps, init_states=init_states,
                                      perturbation=condition, task_key=task_key(args.suite, args.task_id))
    ve.close()
    summ.update({"seconds": time.time() - t0, "checkpoint": os.path.abspath(ckpt_path), "args": vars(args),
                 "perturbation": None if condition is None else condition.describe()})
    with open(os.path.join(args.output_dir, "eval_records.jsonl"), "w") as fh:
        for r in base + trained:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.output_dir, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    print("DONE", json.dumps({k: summ[k] for k in ("base", "trained", "flips", "sign_test_p")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
