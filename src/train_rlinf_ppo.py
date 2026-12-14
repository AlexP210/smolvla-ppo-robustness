# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""RLinf's LIBERO PPO and GRPO recipes, ported to SmolVLA, on one LIBERO task (the methods compared with QC).

`--recipe` picks RLinf's configuration: ppo (the quickstart, the default), ppo_standard, grpo_standard, or grpo
(grpo_standard shrunk as the quickstart shrinks PPO); see rlinf_ppo.RECIPES. Any flag overrides its recipe value.
GRPO samples groups of `--group_size` episodes from one initial state, scores each episode by its success, gives
every decision its group-relative advantage (rlinf_grpo), drops groups that all failed or all succeeded, and trains
the actor alone with the same clipped surrogate; the description below is the PPO recipe.

Each update collects complete episodes (`--episodes_per_update`, as `--num_envs` workers x rounds; RLinf's
quickstart uses 64 = 32 envs x 2 rollout epochs), computes GAE per decision with the chunk-level success reward,
normalises advantages over the batch, and runs `--update_epoch` passes of clipped PPO with a clipped Huber value
loss over shuffled global batches, accumulating micro batches (rlinf_ppo.run_update). The action expert and its
projections train with AdamW; the vision-language backbone is frozen. Sampling uses one random stochastic flow
step (`flow_sde`, `--noise_level`), the update recomputes that step's likelihood.

Matched to the QC best-of-N runs (docs/QC_BEST_OF_N.md): same checkpoint, one task, chunk h=10, 520-step episodes,
10 denoising steps, all 50 initial states, seed 0, an episode budget, and the same paired evaluation.

Importable without a GPU or the simulator; heavy imports happen inside main().
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from init_states import parse_states, restrict_train_states  # noqa: E402
from qc_wandb import WandbLogger, add_wandb_args  # noqa: E402
from rlinf_grpo import episode_scores, group_filter, group_state_ids, grpo_advantages  # noqa: E402
from rlinf_ppo import (RECIPES, RLINF_DEFAULTS, UpdateConfig, build_adamw, compute_advantages,  # noqa: E402
                       explained_variance, run_update)

# |mean ratio - 1| on the first micro batch, before any optimiser step. The rollout samples at batch num_envs and the
# update recomputes at the micro batch size, so bf16 kernels differ and each row's log ratio (a sum over chunk x dims)
# is noisy: the mean ratio was 1.009 on a 64-row micro batch and 0.956 on an 8-row one. A real surface mismatch
# (noise method, chunk crop, denoise index) moves the summed log prob by tens of nats, so 0.15 still catches it.
RATIO_TOLERANCE = 0.15


def parse_args(argv=None):
    d = RLINF_DEFAULTS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--num_envs", type=int, required=True, help="simulator processes; must divide the episode counts")
    p.add_argument("--base_policy", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    # matched to QC best-of-N
    p.add_argument("--chunk_h", type=int, default=10, help="env actions executed per decision")
    p.add_argument("--episode_length", type=int, default=520)
    p.add_argument("--denoise_steps", type=int, default=10, help="flow integration steps (RLinf's pi0 uses 4)")
    p.add_argument("--max_episodes", type=int, default=800, help="training episode budget")
    p.add_argument("--max_hours", type=float, default=0.0, help="0 means no limit")
    p.add_argument("--train_states", default=None, help="initial states to train on, e.g. '0-9,20-49'; default all")
    p.add_argument("--eval_states", default=None, help="initial states for evaluation; default all 50")
    p.add_argument("--eval_every_episodes", type=int, default=0, help="0 disables interim paired evaluation")
    p.add_argument("--eval_episodes", type=int, default=48, help="episodes per interim evaluation")
    p.add_argument("--final_eval_episodes", type=int, default=100,
                   help="episodes of the final and milestone evaluations; 0 skips them")
    p.add_argument("--milestones", default="",
                   help="episode counts, e.g. '800', at which an update ends exactly, a full paired evaluation runs "
                        "and the checkpoint is kept")
    p.add_argument("--eval_seed", type=int, default=0,
                   help="seed of the evaluation episodes (initial noise, reset seeds), fixed across training seeds "
                        "so every run and QC are scored on the same episodes")
    # RLinf. Flags defaulting to None take their recipe's value.
    p.add_argument("--recipe", choices=sorted(RECIPES), default="ppo")
    p.add_argument("--episodes_per_update", type=int, default=None)
    p.add_argument("--update_epoch", type=int, default=None)
    p.add_argument("--global_batch_size", type=int, default=None)
    p.add_argument("--micro_batch_size", type=int, default=None)
    p.add_argument("--group_size", type=int, default=None, help="GRPO: episodes per initial state")
    p.add_argument("--filter_rewards", type=int, choices=(0, 1), default=None,
                   help="GRPO: drop groups whose mean score lies outside the bounds")
    p.add_argument("--rewards_lower_bound", type=float, default=None)
    p.add_argument("--rewards_upper_bound", type=float, default=None)
    p.add_argument("--noise_level", type=float, default=d["noise_level"])
    p.add_argument("--gamma", type=float, default=d["gamma"], help="per decision (chunk), as RLinf's chunk_level")
    p.add_argument("--gae_lambda", type=float, default=d["gae_lambda"])
    p.add_argument("--clip_ratio", type=float, default=d["clip_ratio_low"])
    p.add_argument("--value_clip", type=float, default=d["value_clip"])
    p.add_argument("--huber_delta", type=float, default=d["huber_delta"])
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--value_lr", type=float, default=d["value_lr"])
    p.add_argument("--adam_beta1", type=float, default=d["adam_beta1"])
    p.add_argument("--adam_beta2", type=float, default=d["adam_beta2"])
    p.add_argument("--adam_eps", type=float, default=d["adam_eps"])
    p.add_argument("--weight_decay", type=float, default=d["weight_decay"])
    p.add_argument("--clip_grad", type=float, default=d["clip_grad"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--gpu_note", default="", help="free text recorded in the run log")
    add_wandb_args(p)
    p.set_defaults(wandb_project="smolvla-rlinf-ppo")
    args = p.parse_args(argv)
    recipe = RECIPES[args.recipe]
    for key, value in recipe.items():
        if key in ("adv_type", "loss_type"):
            setattr(args, key, value)
        elif getattr(args, key) is None:
            setattr(args, key, value)
    args.filter_rewards = bool(args.filter_rewards)
    for name in ("num_envs", "chunk_h", "episode_length", "denoise_steps", "max_episodes", "episodes_per_update",
                 "update_epoch", "global_batch_size", "micro_batch_size"):
        if getattr(args, name) < 1:
            raise SystemExit("--%s must be at least 1" % name)
    if args.episode_length % args.chunk_h:
        raise SystemExit("--episode_length %d must be a multiple of --chunk_h %d: every episode has "
                         "episode_length / chunk_h decision slots, as RLinf's rollout grid does"
                         % (args.episode_length, args.chunk_h))
    if args.episodes_per_update % args.num_envs or args.max_episodes % args.num_envs:
        raise SystemExit("--num_envs %d must divide --episodes_per_update %d and --max_episodes %d, so every update "
                         "is whole rounds of complete episodes"
                         % (args.num_envs, args.episodes_per_update, args.max_episodes))
    if args.micro_batch_size > args.global_batch_size:
        raise SystemExit("--micro_batch_size must not exceed --global_batch_size")
    if args.group_size < 1 or args.num_envs % args.group_size:
        raise SystemExit("--group_size %d must divide --num_envs %d, so every group is one round's consecutive "
                         "workers" % (args.group_size, args.num_envs))
    if args.adv_type == "gae" and args.group_size != 1:
        raise SystemExit("--group_size applies to the GRPO recipes only")
    if args.adv_type == "grpo" and args.group_size < 2:
        raise SystemExit("GRPO needs --group_size of at least 2")
    if args.group_size > 1 and args.train_states:
        raise SystemExit("--train_states is not supported with groups: the group walk covers all initial states")
    try:
        args.milestone_list = sorted({int(x) for x in str(args.milestones).split(",") if x.strip()})
    except ValueError:
        raise SystemExit("--milestones must be comma-separated episode counts")
    bad = [m for m in args.milestone_list if m <= 0 or m >= args.max_episodes or m % args.num_envs]
    if bad:
        raise SystemExit("--milestones %s must lie in (0, --max_episodes) and be multiples of --num_envs" % bad)
    try:
        args.train_states_list = parse_states(args.train_states)
        args.eval_states_list = parse_states(args.eval_states)
    except ValueError as exc:
        raise SystemExit("--train_states/--eval_states: %s" % exc)
    return args


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def main(argv=None) -> int:
    args = parse_args(argv)
    from qc_eval import set_egl_device_from_cuda_visible
    set_egl_device_from_cuda_visible()
    os.makedirs(args.output_dir, exist_ok=True)
    wb = WandbLogger(args, args.output_dir, mode=args.wandb_mode, project=args.wandb_project,
                     run_name=args.wandb_run_name)
    try:
        return _run(args, wb)
    except BaseException as exc:
        print("FAIL %s: %s" % (type(exc).__name__, exc), flush=True)
        raise
    finally:
        wb.finish(summary_path=os.path.join(args.output_dir, "summary.json"))


def _run(args, wb) -> int:
    from checkpoint import load_checkpoint, save_checkpoint
    from env_libero import build_env, get_task_prompts, set_initial_states
    from env_processors import make_processors
    from rlinf_eval import build_policy, paired_eval
    from rlinf_rollout import ObsStore, collect_round, flatten_episodes, make_recompute
    from seeding import train_reset_seeds

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  [run] device %s, gpu_note %r, EGL device %s" % (device, args.gpu_note,
          os.environ.get("MUJOCO_EGL_DEVICE_ID")), flush=True)

    model = build_policy(args.base_policy, device, denoise_steps=args.denoise_steps, noise_level=args.noise_level)
    if args.chunk_h > model.action_chunk:
        raise SystemExit("--chunk_h %d exceeds the policy chunk %d" % (args.chunk_h, model.action_chunk))
    with_critic = args.loss_type == "actor_critic"
    if not with_critic:  # RLinf's GRPO model has no value head; ours keeps the module, frozen and unused
        for p in model.value_head.parameters():
            p.requires_grad = False
    optimizer = build_adamw(model, lr=args.lr, value_lr=args.value_lr, betas=(args.adam_beta1, args.adam_beta2),
                            eps=args.adam_eps, weight_decay=args.weight_decay, with_critic=with_critic)
    params = [p for p in model.parameters() if p.requires_grad]
    print("  [optimizer] recipe %s: AdamW actor lr %.3g (%d tensors), %s, betas (%.3g, %.3g), weight decay %.3g"
          % (args.recipe, args.lr, len(optimizer.param_groups[0]["params"]),
             "critic lr %.3g (%d tensors)" % (args.value_lr, len(optimizer.param_groups[1]["params"]))
             if with_critic else "no critic", args.adam_beta1, args.adam_beta2, args.weight_decay), flush=True)
    print("  [recipe] %s" % {k: getattr(args, k) for k in sorted(RECIPES[args.recipe])}, flush=True)
    ucfg = UpdateConfig(update_epoch=args.update_epoch, global_batch_size=args.global_batch_size,
                        micro_batch_size=args.micro_batch_size, clip_ratio_low=args.clip_ratio,
                        clip_ratio_high=args.clip_ratio, value_clip=args.value_clip, huber_delta=args.huber_delta,
                        clip_grad=args.clip_grad, loss_type=args.loss_type)

    n_envs = args.num_envs
    tasks = [(args.suite, args.task_id)] * n_envs
    ve, _, _, _ = build_env(tasks, args.episode_length, args.seed)
    env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
    prompts = get_task_prompts(ve)
    full_tables = ve.get_attr("_init_states") if args.train_states_list else None

    def set_train_states():
        if args.train_states_list:
            restrict_train_states(ve, full_tables, args.train_states_list)
        set_initial_states(ve, "train", n_envs, per_task=1, eval_batch=0, n_init_states=n_envs)
        if args.group_size > 1:  # states are set per round (rlinf_grpo.group_state_ids)
            ve.set_attr("_reset_stride", [0] * n_envs)

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    ckpt_dir = os.path.join(args.output_dir, "ckpt")
    state_path = os.path.join(args.output_dir, "train_state.json")
    base_eval_path = os.path.join(args.output_dir, "base_eval.json")
    eval_dir = os.path.join(args.output_dir, "eval")

    def log(rec):
        rec["t"] = time.time()
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        wb.log_record(rec)

    counters = {"episodes": 0, "successes": 0, "env_steps": 0, "decisions": 0, "updates": 0, "rounds": 0,
                "optimizer_steps": 0, "elapsed": 0.0, "next_eval": 0, "milestones_done": [],
                "init_state_ids": None}
    base_cache = {}
    if args.resume and os.path.exists(state_path):
        with open(state_path) as fh:
            saved = json.load(fh)
        if saved.get("split") != {"train_states": args.train_states_list, "eval_states": args.eval_states_list}:
            raise SystemExit("--resume: the saved run used a different train/eval state split")
        if saved.get("recipe", "ppo") != args.recipe:
            raise SystemExit("--resume: the saved run used recipe %s, not %s" % (saved.get("recipe", "ppo"),
                                                                                 args.recipe))
        counters.update({k: v for k, v in saved.items() if k not in ("split", "recipe")})
        step = load_checkpoint(ckpt_dir, model, optimizer)
        if step != counters["updates"]:
            raise SystemExit("--resume: checkpoint is at update %d but train_state.json says %d"
                             % (step, counters["updates"]))
        if os.path.exists(base_eval_path):
            with open(base_eval_path) as fh:
                base_cache = json.load(fh)
        print("  [resume] %s" % counters, flush=True)
    if args.eval_every_episodes and not counters["next_eval"]:
        counters["next_eval"] = counters["episodes"] + args.eval_every_episodes
    set_train_states()
    if counters["init_state_ids"] is not None:  # continue each worker's walk through the initial states
        ve.set_attr("init_state_id", [int(i) for i in counters["init_state_ids"]])

    def save_all():
        counters["init_state_ids"] = [int(i) for i in ve.get_attr("init_state_id")]
        save_checkpoint(ckpt_dir, counters["updates"], model, optimizer, extra={"episodes": counters["episodes"]})
        keep = "step_%06d.pt" % counters["updates"]
        for old in glob.glob(os.path.join(ckpt_dir, "step_*.pt")):
            if os.path.basename(old) != keep:
                os.remove(old)
        split = {"train_states": args.train_states_list, "eval_states": args.eval_states_list}
        _atomic_json(state_path, {**counters, "recipe": args.recipe, "split": split})

    def evaluate(n_episodes, tag):
        key = str(n_episodes)
        summ, base, trained = paired_eval(
            model, args.base_policy, ve, env_pre, env_post, prompts, episode_ids=range(n_episodes),
            chunk_h=args.chunk_h, horizon=args.episode_length, seed=args.eval_seed, device=device,
            base_denoise_steps=args.denoise_steps, init_states=args.eval_states_list,
            base_records=base_cache.get(key))
        if key not in base_cache:
            base_cache[key] = base
            _atomic_json(base_eval_path, base_cache)
        summ.update({"type": "eval", "tag": tag, "episodes_trained": counters["episodes"],
                     "env_steps": counters["env_steps"], "updates": counters["updates"]})
        os.makedirs(eval_dir, exist_ok=True)
        _atomic_json(os.path.join(eval_dir, "%s_%06d.json" % (tag, counters["episodes"])),
                     {**summ, "records": base + trained})
        log({k: v for k, v in summ.items() if k != "per_init_state"})
        wb.log_eval(summ, counters["env_steps"], counters["episodes"])
        print("  [eval] %s ep %d base %d/%d trained %d/%d flips +%d/-%d p=%.3g"
              % (tag, counters["episodes"], summ["base"]["successes"], summ["n_episodes"],
                 summ["trained"]["successes"], summ["n_episodes"], summ["flips"]["fail_to_success"],
                 summ["flips"]["success_to_fail"], summ["sign_test_p"]), flush=True)
        if args.train_states_list:
            restrict_train_states(ve, full_tables, None)
        set_train_states()
        return summ

    gen = torch.Generator(device="cpu")
    t_start = time.time()
    elapsed0 = counters["elapsed"]
    stop_reason = "max_episodes"
    ratio_checked = counters["updates"] > 0

    def check_ratio(m):
        nonlocal ratio_checked
        ratio_checked = True
        r = m["actor/ratio"]
        print("  [invariant] first micro batch ratio %.6f, approx kl %.5f (tolerance %g)"
              % (r, m["actor/approx_kl"], RATIO_TOLERANCE), flush=True)
        if not abs(r - 1.0) <= RATIO_TOLERANCE:
            raise RuntimeError("the recomputed likelihood disagrees with the stored one before any update "
                               "(mean ratio %.6f); the rollout and the update are on different surfaces" % r)

    def due_evals():
        """Run any evaluation that is due. Called before each update, so one interrupted by a crash reruns."""
        ep = counters["episodes"]
        for ms in args.milestone_list:
            if ms <= ep and ms not in counters["milestones_done"]:
                if args.final_eval_episodes:
                    evaluate(args.final_eval_episodes, "milestone")
                src = os.path.join(ckpt_dir, "step_%06d.pt" % counters["updates"])
                dst = os.path.join(args.output_dir, "ckpt_ep%06d.pt" % ms)
                if os.path.exists(src) and not os.path.exists(dst):
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                counters["milestones_done"].append(ms)
                if args.eval_every_episodes and counters["next_eval"] <= ep:
                    counters["next_eval"] = ep + args.eval_every_episodes
                save_all()
        if args.eval_every_episodes and ep >= counters["next_eval"] and ep < args.max_episodes:
            counters["next_eval"] = ep + args.eval_every_episodes
            evaluate(args.eval_episodes, "interim")
            save_all()

    while True:
        due_evals()
        if counters["episodes"] >= args.max_episodes:
            break
        if args.max_hours and elapsed0 + time.time() - t_start > args.max_hours * 3600:
            stop_reason = "max_hours"
            break
        bound = min([args.max_episodes] + [m for m in args.milestone_list if m > counters["episodes"]])
        n_this = min(args.episodes_per_update, bound - counters["episodes"])
        model.train()
        store = ObsStore()
        episodes = []
        ep_logs = []
        t0 = time.time()
        for _ in range(n_this // n_envs):
            if args.group_size > 1:
                ve.set_attr("init_state_id", group_state_ids(n_envs, args.group_size, counters["rounds"]))
            eps = collect_round(model, ve, env_pre, env_post, prompts, chunk_h=args.chunk_h,
                                horizon=args.episode_length, store=store, device=device,
                                reset_seeds=train_reset_seeds(args.seed, counters["rounds"], n_envs))
            for g in range(0, n_envs, args.group_size):
                states = {e["init_state"] for e in eps[g:g + args.group_size]}
                if len(states) != 1:
                    raise RuntimeError("group of workers %d-%d started from states %s, not one"
                                       % (g, g + args.group_size - 1, sorted(states)))
            counters["rounds"] += 1
            for e in eps:
                counters["episodes"] += 1
                counters["successes"] += int(e["success"])
                counters["env_steps"] += e["env_steps"]
                counters["decisions"] += e["decisions"]
                ep_logs.append({"type": "episode", "episode": counters["episodes"], "success": e["success"],
                                "decisions": e["decisions"], "env_steps": counters["env_steps"], "steered": True,
                                "init_state": e["init_state"]})
            episodes.extend(eps)
        t_roll = time.time() - t0

        # RLinf trains on every decision slot of every episode, the masked ones after its end (and, for GRPO, those
        # of filtered groups) included.
        slots = len(episodes) * (args.episode_length // args.chunk_h)
        groups_kept = None
        if args.adv_type == "gae":
            train_eps = episodes
            adv, ret = compute_advantages(episodes, args.gamma, args.gae_lambda, normalize=True)
        else:
            scores = episode_scores(episodes)
            ep_adv = grpo_advantages(scores, args.group_size)
            keep = (group_filter(scores, args.group_size, args.rewards_lower_bound, args.rewards_upper_bound)
                    if args.filter_rewards else torch.ones(len(episodes) // args.group_size, dtype=torch.bool))
            groups_kept = (int(keep.sum()), int(keep.numel()))
            kept = [i for i in range(len(episodes)) if keep[i // args.group_size]]
            train_eps = [episodes[i] for i in kept]
            adv = torch.tensor([float(ep_adv[i]) for i in kept for _ in episodes[i]["rows"]], dtype=torch.float32)
            ret = None
        if train_eps:
            flat = flatten_episodes(train_eps, reference_length=args.episode_length)
            recompute = make_recompute(model, store, flat, chunk_h=args.chunk_h, noise_level=args.noise_level,
                                       device=device, compute_values=with_critic)
        else:  # every group filtered: RLinf still takes its optimiser steps on a zero gradient
            flat = {"old_logprobs": torch.zeros(0), "prev_values": torch.zeros(0), "loss_mask_ratio": torch.zeros(0)}
            recompute = None
        batch = {"old_logprobs": flat["old_logprobs"], "advantages": adv,
                 "loss_mask_ratio": flat["loss_mask_ratio"]}
        if with_critic:
            batch.update({"returns": ret, "prev_values": flat["prev_values"]})
        t1 = time.time()
        gen.manual_seed(int(args.seed) * 1_000_003 + counters["updates"])  # same stream whether or not resumed
        m = run_update(batch, ucfg, optimizer, params, recompute, gen,
                       on_first_micro_batch=None if ratio_checked else check_ratio, slots=slots)
        t_upd = time.time() - t1
        counters["updates"] += 1
        counters["optimizer_steps"] += int(m["optimizer_steps"])
        n_succ = sum(int(e["success"]) for e in episodes)
        rec = {"type": "train", "recipe": args.recipe, "updates": counters["updates"],
               "episodes": counters["episodes"], "env_steps": counters["env_steps"], "decisions": counters["decisions"],
               "batch_episodes": len(episodes), "batch_rows": int(adv.numel()), "batch_slots": slots,
               "batch_success": n_succ / max(1, len(episodes)),
               "batch_mean_decisions": float(np.mean([e["decisions"] for e in episodes])),
               "rollout_s": t_roll, "update_s": t_upd, "env_steps_per_s": sum(e["env_steps"] for e in episodes)
               / max(1e-9, t_roll), **{k.replace("/", "_"): v for k, v in m.items()}}
        if with_critic:
            rec.update({"returns_mean": float(ret.mean()), "prev_values_mean": float(flat["prev_values"].mean()),
                        "explained_variance": explained_variance(flat["prev_values"], ret)})
            extra = "vloss %.4g ev %s" % (m["critic/value_loss"], "nan" if rec["explained_variance"] is None
                                          else "%.3f" % rec["explained_variance"])
        else:
            rec.update({"groups_kept": groups_kept[0], "groups": groups_kept[1]})
            extra = "groups %d/%d" % groups_kept
        print("  [train] update %d ep %d succ %d/%d rows %d ratio %.3f clip %.3f kl %.4f %s grad %.3g steps %d "
              "roll %.0fs upd %.0fs"
              % (counters["updates"], counters["episodes"], n_succ, len(episodes), adv.numel(),
                 m.get("actor/ratio", float("nan")), m.get("actor/clip_fraction", float("nan")),
                 m.get("actor/approx_kl", float("nan")), extra, m["actor/grad_norm"], m["optimizer_steps"],
                 t_roll, t_upd), flush=True)
        del store, flat, batch, recompute
        counters["elapsed"] = elapsed0 + time.time() - t_start
        save_all()
        # Logged only once the update is saved, so a crash before the save leaves no records it will repeat.
        for r in ep_logs:
            log(r)
        log(rec)

    final = None
    if args.final_eval_episodes and stop_reason == "max_episodes":
        final = evaluate(args.final_eval_episodes, "final")
    counters["elapsed"] = elapsed0 + time.time() - t_start
    save_all()
    ve.close()
    _atomic_json(os.path.join(args.output_dir, "summary.json"),
                 {"stop_reason": stop_reason, **counters,
                  "final_eval": None if final is None else {k: final[k] for k in
                                                           ("n_episodes", "base", "trained", "flips", "sign_test_p")},
                  "args": {k: v for k, v in vars(args).items() if k not in ("output_dir", "base_policy")}})
    print("DONE reason=%s episodes=%d successes=%d env_steps=%d updates=%d optimizer_steps=%d hours=%.2f"
          % (stop_reason, counters["episodes"], counters["successes"], counters["env_steps"], counters["updates"],
             counters["optimizer_steps"], counters["elapsed"] / 3600), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
