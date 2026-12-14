# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""OGPO+CA fine-tuning of the SmolVLA action expert on one LIBERO task (VLM frozen, expert at full rank).

Online off-policy loop in the shape of `train_qc_bon.py`: each decision samples N=8 chunks per environment from the
EMA expert with the stochastic chain, executes the target critic's pick (min over two random ensemble members), and
stores the decision. After a start-up period of acting without the critic, every decision batch runs critic updates
(replay batch, then success-buffer batch) and an actor update (conservative-advantage PPO on the denoising chain plus
cloning of executed chunks from successful episodes). Method details and sources are in `ogpo_agent.py`.

Importable without a GPU or the simulator; heavy imports happen inside main().
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from init_states import parse_states, restrict_train_states  # noqa: E402
from ogpo_agent import (ExpertEMA, OgpoCritic, actor_update, cosine_restart_lr, enable_sdpa, expert_params,  # noqa: E402
                        sample_candidates_ogpo)
from ogpo_buffer import OgpoBuffer, flatten_raw  # noqa: E402
from ogpo_perturb import BANDS, EpisodePerturber, Schedule, perturb_raw, summary  # noqa: E402
from qc_buffer import fold_chunk  # noqa: E402
from qc_eval import build_frozen_model, set_egl_device_from_cuda_visible, step_chunk  # noqa: E402
from qc_wandb import WandbLogger, add_wandb_args  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--num_envs", type=int, required=True)
    p.add_argument("--chunk_h", type=int, default=10)
    p.add_argument("--n_candidates", type=int, default=8, help="best-of-N at acting time (OGPO default 8)")
    p.add_argument("--denoise_steps", type=int, default=10)
    p.add_argument("--episode_length", type=int, default=520)
    p.add_argument("--gamma", type=float, default=0.99, help="per environment step")
    p.add_argument("--base_policy", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_episodes", type=int, default=0)
    p.add_argument("--post_warm_episodes", type=int, default=0,
                   help="stop after this many episodes both started and ended with steering")
    p.add_argument("--abort_on_collapse", action="store_true",
                   help="stop if the last 30 fully steered episodes fall to 10%% success and half the warm-up rate")
    p.add_argument("--max_env_steps", type=int, default=0)
    p.add_argument("--max_hours", type=float, default=0.0)
    p.add_argument("--gpu_note", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--ckpt_every_min", type=float, default=20.0)
    # OGPO settings (public scripts: scripts/ogpo/*_image_paligemma.sh)
    p.add_argument("--sigma0", type=float, default=0.05, help="tapered noise scale; sigma(tau) = sigma0 sqrt(1 - tau)")
    p.add_argument("--clip_eps", type=float, default=0.01)
    p.add_argument("--ppo_lr", type=float, default=4.5e-5)
    p.add_argument("--actor_warmup", type=int, default=2000)
    p.add_argument("--actor_period", type=int, default=50000)
    p.add_argument("--actor_end_lr", type=float, default=2e-5)
    p.add_argument("--actor_tau", type=float, default=0.005)
    p.add_argument("--grad_clip", type=float, default=1000.0)
    p.add_argument("--bc_coeff", type=float, default=1.0, help="success-buffer cloning weight (OGPO+)")
    p.add_argument("--ensemble", type=int, default=10)
    p.add_argument("--critic_layers", type=int, default=5)
    p.add_argument("--critic_lr", type=float, default=4.5e-5,
                   help="OGPO resets the online critic schedule with base lr = ppo_lr (reset_optimizers_with_lr)")
    p.add_argument("--critic_warmup", type=int, default=500)
    p.add_argument("--critic_period", type=int, default=5000)
    p.add_argument("--critic_end_lr", type=float, default=1e-8)
    p.add_argument("--critic_wd", type=float, default=1e-5)
    p.add_argument("--critic_tau", type=float, default=0.05)
    p.add_argument("--critic_batch", type=int, default=256)
    p.add_argument("--start_training_steps", type=int, default=20000,
                   help="env steps acting without the critic before any update (OGPO start_training)")
    p.add_argument("--min_buffer", type=int, default=1000)
    p.add_argument("--buffer_capacity", type=int, default=45000)
    # compute scaling forced by the VLA (fixed on task 2, then shared by all runs)
    p.add_argument("--group", type=int, default=32, help="chains per state, G (OGPO 32)")
    p.add_argument("--batch_actor_timesteps", action="store_true", help="batch scoring of sampled chain transitions")
    p.add_argument("--actor_microbatch", type=int, default=0, help="maximum candidates per backward pass")
    p.add_argument("--actor_batch", type=int, default=8, help="states per actor update, B (OGPO 256)")
    p.add_argument("--bc_batch", type=int, default=0, help="success rows per actor update; 0 means actor_batch")
    p.add_argument("--critic_updates", type=int, default=4, help="critic updates per decision batch (QC UTD 4)")
    p.add_argument("--actor_every", type=int, default=1, help="decision batches between actor updates")
    p.add_argument("--actor_updates", type=int, default=1, help="actor updates per decision batch")
    p.add_argument("--train_states", default=None)
    p.add_argument("--perturb_prob", type=float, default=0.0,
                   help="probability that a training episode is perturbed (darker, color shift or joint damping)")
    p.add_argument("--perturb_band", choices=sorted(BANDS), default="seen1",
                   help="highest seen severity a perturbed episode can draw")
    add_wandb_args(p)
    args = p.parse_args(argv)
    if args.actor_every < 1:
        p.error("--actor_every must be positive")
    if args.actor_microbatch < 0:
        p.error("--actor_microbatch must be nonnegative")
    if not 0.0 <= args.perturb_prob <= 1.0:
        p.error("--perturb_prob must be in [0, 1]")
    args.train_states_list = parse_states(args.train_states)
    if args.bc_batch <= 0:
        args.bc_batch = args.actor_batch
    return args


def _atomic_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


STEERING_METRICS = ("q_spread", "ens_std", "q_best", "q_gain", "q_mean")
CRITIC_METRICS = ("td_loss", "q_mean", "ens_std_sa", "grad_norm", "critic_lr")


def finite_metrics(info):
    for name, value in info.items():
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite OGPO metric {name}: {value}")


def collapsed(recent, warm_successes, warm_episodes):
    return (len(recent) == 30 and warm_episodes >= 20
            and sum(recent) / len(recent) <= min(0.10, 0.5 * warm_successes / warm_episodes))


def save_checkpoint(directory, critic, buffer, ema, optimizer, counters, generator=None):
    """Publish a complete generation only after all of its files have been written."""
    root = Path(directory)
    current = root / "checkpoint"
    generations = root / "checkpoints"
    generation = generations / str(time.time_ns())
    generation.mkdir(parents=True)
    critic.save(str(generation / "critic.pt"))
    buffer.save(str(generation / "buffer.pt"))
    actor = {"expert": ema.state_dict(), "opt": optimizer.state_dict(), "actor_steps": counters["actor_steps"]}
    if generator is not None:
        actor["generator"] = generator.get_state()
        actor["torch_rng"] = torch.get_rng_state()
        if torch.cuda.is_available():
            actor["cuda_rng"] = torch.cuda.get_rng_state()
    torch.save(actor, generation / "actor.pt")
    _atomic_json(generation / "train_state.json", counters)
    previous = None
    for name in ("critic.pt", "buffer.pt", "actor.pt", "train_state.json"):
        link = root / name
        if link.exists() and not link.is_symlink():
            if previous is None:
                previous = generations / f"legacy_{time.time_ns()}"
                previous.mkdir()
            os.link(link, previous / name)
    pending = generation / ".checkpoint.link"
    pending.symlink_to(generation.relative_to(root), target_is_directory=True)
    pending.replace(current)
    for name in ("critic.pt", "buffer.pt", "actor.pt", "train_state.json"):
        link = root / name
        if link.is_symlink():
            continue
        tmp = generation / f".{name}.link"
        tmp.symlink_to(Path("checkpoint") / name)
        tmp.replace(link)
    # Each generation is about 2 GB, so keep only the one just published. Older ones, half-written ones left
    # by a crash, and legacy copies are removed only after the new one is complete and linked.
    for old in generations.iterdir():
        if old != generation and old.is_dir():
            shutil.rmtree(old)


def main(argv=None, *, env_factory=None) -> int:
    args = parse_args(argv)
    set_egl_device_from_cuda_visible()
    os.makedirs(args.output_dir, exist_ok=True)
    wb = WandbLogger(args, args.output_dir, mode=args.wandb_mode, project=args.wandb_project,
                     run_name=args.wandb_run_name)
    try:
        return _run(args, wb, env_factory=env_factory)
    except BaseException as exc:
        print("FAIL %s: %s" % (type(exc).__name__, exc), flush=True)
        raise
    finally:
        wb.finish(summary_path=os.path.join(args.output_dir, "summary.json"),
                  critic_path=os.path.join(args.output_dir, "critic.pt"))


def _run(args, wb, *, env_factory=None) -> int:
    from env_libero import adapt_observation, build_env, get_task_prompts, set_initial_states
    from env_processors import make_processors
    from seeding import train_reset_seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    memory_budget = os.environ.get("OGPO_CUDA_BUDGET_MIB")
    if memory_budget:
        if device.type != "cuda":
            raise RuntimeError("CUDA is unavailable for this scheduled run")
        total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1, int(memory_budget) / total_mib), 0)
    use_cuda = device.type == "cuda"
    print("  [run] device %s, gpu_note %r, EGL device %s" % (device, args.gpu_note,
          os.environ.get("MUJOCO_EGL_DEVICE_ID")), flush=True)

    model = build_frozen_model(args.base_policy, device, args.denoise_steps)
    if os.environ.get("OGPO_SDPA") == "1":
        enable_sdpa(model)
    params = expert_params(model)
    n_train = sum(p.numel() for p in params)
    print("  [model] trainable: action expert only, %d parameters (%.1f M); VLM, projections frozen"
          % (n_train, n_train / 1e6), flush=True)
    ema = ExpertEMA(params, args.actor_tau)
    actor_opt = torch.optim.AdamW(params, lr=args.ppo_lr, weight_decay=0.0)
    if args.chunk_h > model.action_chunk:
        raise SystemExit("--chunk_h %d exceeds the policy chunk %d" % (args.chunk_h, model.action_chunk))
    n_envs, h, n_cand = args.num_envs, args.chunk_h, args.n_candidates
    act_dim = int(model.action_env_dim)
    chunk, max_dim = int(model.lerobot_cfg.chunk_size), int(model.lerobot_cfg.max_action_dim)
    tasks = [(args.suite, args.task_id)] * n_envs
    ve, _, raw, _ = (env_factory or build_env)(tasks, args.episode_length, args.seed)
    env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
    prompts = get_task_prompts(ve)
    full_tables = ve.get_attr("_init_states") if args.train_states_list else None

    def set_train_states():
        if args.train_states_list:
            restrict_train_states(ve, full_tables, args.train_states_list)
        set_initial_states(ve, "train", n_envs, per_task=1, eval_batch=0, n_init_states=n_envs)

    set_train_states()

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    checkpoint = Path(args.output_dir) / "checkpoint"
    if not checkpoint.is_dir():
        checkpoint = Path(args.output_dir)
    critic_path, buffer_path, actor_path, state_path = (
        checkpoint / name for name in ("critic.pt", "buffer.pt", "actor.pt", "train_state.json")
    )

    def log(rec):
        rec["t"] = time.time()
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        wb.log_record(rec)

    critic = buf = None
    counters = {"episodes": 0, "successes": 0, "env_steps": 0, "decisions": 0, "elapsed": 0.0, "next_ep_id": 0,
                "actor_steps": 0, "warm_episodes": 0, "warm_successes": 0, "post_warm_episodes": 0,
                "recent_steered": []}
    resumed = bool(args.resume and os.path.exists(state_path))
    if resumed:
        counters.update(json.load(open(state_path)))
        counters.pop("split", None)
    schedule = None
    if args.perturb_prob > 0:
        # The episodes running now started before any perturbation was armed, so reset them under their draws.
        schedule = Schedule(EpisodePerturber(args.perturb_prob, args.perturb_band, args.seed,
                                             counters.get("perturb_state")), n_envs)
        counters.setdefault("perturbed_episodes", 0)
        ve.set_attr("reset_params", schedule.worker_params("current"))
    if resumed or schedule is not None:
        raw, _ = ve.reset(seed=train_reset_seeds(args.seed, counters["next_ep_id"] + 1, n_envs))
    if schedule is not None:
        schedule.arm_next()
        ve.set_attr("reset_params", schedule.worker_params("next"))
        print("  [perturb] p %.3g, up to %s, first episodes %s" % (
            args.perturb_prob, args.perturb_band, [summary(x)["perturbation"] for x in schedule.current]),
            flush=True)
    if resumed:
        print("  [resume] %s" % {k: v for k, v in counters.items() if k != "perturb_state"}, flush=True)

    def save_all():
        if schedule is not None:
            counters["perturb_state"] = schedule.perturber.state()
        if critic is not None:
            save_checkpoint(args.output_dir, critic, buf, ema, actor_opt, counters, gen)

    pend = None
    pend_valid = np.zeros(n_envs, dtype=bool)
    ep_id = np.arange(n_envs) + counters["next_ep_id"]
    counters["next_ep_id"] = int(ep_id.max()) + 1
    ep_rows = [[] for _ in range(n_envs)]
    episode_steered = [None] * n_envs
    win = {k: [] for k in (*CRITIC_METRICS, *STEERING_METRICS,
                           "pg_loss", "bc_loss", "ratio_mean", "clip_frac", "adv_abs", "adv_zero_frac",
                           "actor_grad_norm", "actor_lr", "q_group_std", "ens_std_group", "t_actor_s", "t_critic_s",
                           "t_sample_s", "gpu_peak_gb", "gpu_reserved_gb")}
    win_succ = []
    t_start = t_win = t_ckpt = time.time()
    steps_win = 0
    saturated_windows = 0
    elapsed0 = counters["elapsed"]
    prompt_list = list(prompts)

    def to_cpu(res):
        return {k: res[k].detach().to("cpu") for k in ("features", "state", "candidates")}

    def push(rows_mask, row, nxt, term, rew):
        sel = torch.as_tensor(np.flatnonzero(rows_mask))
        if len(sel) == 0:
            return
        s = sel.numpy()
        written = buf.add(row["features"][sel], row["state"][sel], row["candidates"][sel], row["idx"][sel],
                          rew[sel], term[sel], torch.as_tensor(ep_id[s]),
                          nxt["features"][sel], nxt["state"][sel], nxt["candidates"][sel],
                          {k: v[s] for k, v in row["raw"].items()}, row["full"][sel])
        for j, i in enumerate(s.tolist()):
            ep_rows[i].append(int(written[j]))

    def prefix_of(raw_batch, n):
        env_obs = adapt_observation(raw_batch, env_pre, [prompt_list[0]] * n)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            images, img_masks, lang_tokens, lang_masks, state, _ = model.prep_inputs(env_obs)
            pad, pkv, _ = model.build_prefix_cache(images, img_masks, lang_tokens, lang_masks, state)
        return {"pad": pad, "pkv": pkv}

    def do_actor_update():
        bsz = args.actor_batch
        ids = torch.randint(0, len(buf), (bsz,), generator=gen)
        rows = buf.rb.gather(ids.to(buf.rb.device))
        prefix = prefix_of(buf.raw_batch(ids), bsz)
        bc = None
        sids, _ = buf.sample_success(args.bc_batch, generator=gen)
        if sids is not None and args.bc_coeff > 0:
            sp = prefix_of(buf.raw_batch(sids), len(sids))
            bc = {"pad": sp["pad"], "pkv": sp["pkv"], "chunk": buf.full_chunks(sids).to(device)}
        lr = cosine_restart_lr(counters["actor_steps"], args.ppo_lr, args.actor_warmup, args.actor_period,
                               args.actor_end_lr)
        info = actor_update(model, ema, actor_opt, critic, {k: v.to(device) for k, v in rows.items()}, prefix,
                            steps=args.denoise_steps, sigma0=args.sigma0, h=h, act_dim=act_dim, group=args.group,
                            clip_eps=args.clip_eps, lr=lr, grad_clip=args.grad_clip, bc=bc, bc_coeff=args.bc_coeff,
                            generator=gen, use_cuda=use_cuda, microbatch=args.actor_microbatch,
                            batch_timesteps=args.batch_actor_timesteps)
        counters["actor_steps"] += 1
        return info

    stop_reason = "limit"
    while True:
        elapsed = elapsed0 + time.time() - t_start
        if args.max_hours and elapsed > args.max_hours * 3600:
            stop_reason = "max_hours"; break  # noqa: E702
        if args.max_env_steps and counters["env_steps"] >= args.max_env_steps:
            stop_reason = "max_env_steps"; break  # noqa: E702
        if args.max_episodes and counters["episodes"] >= args.max_episodes:
            stop_reason = "max_episodes"; break  # noqa: E702
        if args.post_warm_episodes and counters["post_warm_episodes"] >= args.post_warm_episodes:
            stop_reason = "post_warm_episodes"; break  # noqa: E702

        if schedule is not None:
            raw = perturb_raw(raw, schedule.current)
        raw_leaves = {k: np.array(v, copy=True) for k, v in flatten_raw(raw).items()}
        obs = adapt_observation(raw, env_pre, prompts)
        t_s0 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            res = sample_candidates_ogpo(model, ema, obs, n_cand, h, sigma0=args.sigma0, generator=gen)
        cur = to_cpu(res)
        win["t_sample_s"].append(time.time() - t_s0)

        if critic is None:
            critic = OgpoCritic(cur["features"].shape[1], cur["state"].shape[1], h, act_dim=act_dim,
                                k=args.ensemble, layers=args.critic_layers, lr=args.critic_lr, gamma=args.gamma,
                                tau=args.critic_tau, weight_decay=args.critic_wd, warmup=args.critic_warmup,
                                period=args.critic_period, end_lr=args.critic_end_lr, grad_clip=args.grad_clip,
                                device=device)
            buf = OgpoBuffer(args.output_dir, args.buffer_capacity, cur["features"].shape[1], cur["state"].shape[1],
                             n_cand, h, chunk, max_dim, raw, device=device, resume=resumed)
            if resumed:
                critic.load_state_dict(torch.load(critic_path, map_location="cpu", weights_only=False))
                buf.load(buffer_path)
                ck = torch.load(actor_path, map_location="cpu", weights_only=False)
                if ck["actor_steps"] != counters["actor_steps"]:
                    raise RuntimeError("actor checkpoint and training counters are out of sync")
                ema.load_state_dict(ck["expert"])
                actor_opt.load_state_dict(ck["opt"])
                if "generator" in ck:
                    gen.set_state(ck["generator"])
                    torch.set_rng_state(ck["torch_rng"])
                if use_cuda and "cuda_rng" in ck:
                    torch.cuda.set_rng_state(ck["cuda_rng"])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    res = sample_candidates_ogpo(model, ema, obs, n_cand, h, sigma0=args.sigma0, generator=gen)
                cur = to_cpu(res)
                print("  [resume] critic, actor and %d buffer rows restored" % len(buf), flush=True)

        if pend is not None and pend_valid.any():
            push(pend_valid, pend, cur, pend["term"], pend["rew"])
        pend_valid[:] = False

        steering = counters["env_steps"] >= args.start_training_steps and critic.steps > 0
        info = {}
        if steering:
            idx, info = critic.select_bon(res["features"], res["state"], res["candidates"], generator=gen)
            idx = idx.cpu()
        else:
            idx = torch.zeros(n_envs, dtype=torch.long)  # candidates are i.i.d., so index 0 is a single policy sample
        finite_metrics(info)
        for k, v in info.items():
            win[k].append(v)
        for i, started_steered in enumerate(episode_steered):
            if started_steered is None:
                episode_steered[i] = steering

        out = step_chunk(ve, model, res, idx.to(res["candidates"].device), env_post, h)
        rsum, terminal, ended, _end_step = fold_chunk(out["success"], out["term"], out["trunc"], args.gamma)
        counters["env_steps"] += n_envs * h
        counters["decisions"] += 1
        steps_win += n_envs * h

        sel_rows = torch.arange(n_envs, device=res["full_actions"].device)
        full_chosen = res["full_actions"][sel_rows, idx.to(res["full_actions"].device)].detach().to("cpu")
        row = {"features": cur["features"], "state": cur["state"], "candidates": cur["candidates"], "idx": idx,
               "rew": torch.as_tensor(rsum), "term": torch.as_tensor(terminal.astype(np.float32)),
               "raw": raw_leaves, "full": full_chosen}

        trunc_end = ended & ~terminal
        if trunc_end.any():
            next_raw = perturb_raw(out["next_raw"], schedule.current) if schedule is not None else out["next_raw"]
            nobs = adapt_observation(next_raw, env_pre, prompts)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                nres = sample_candidates_ogpo(model, ema, nobs, n_cand, h, sigma0=args.sigma0, generator=gen)
            nxt = to_cpu(nres)
            for key in nxt:
                nxt[key] = torch.where(torch.as_tensor(trunc_end).view(-1, *([1] * (nxt[key].dim() - 1))),
                                       nxt[key], cur[key])
        else:
            nxt = cur
        if ended.any():
            push(ended, row, nxt, row["term"], row["rew"])
        pend = row if (~ended).any() else None
        pend_valid[:] = ~ended

        for i in np.flatnonzero(ended):
            if args.max_episodes and counters["episodes"] >= args.max_episodes:
                break
            if args.post_warm_episodes and counters["post_warm_episodes"] >= args.post_warm_episodes:
                break
            counters["episodes"] += 1
            counters["successes"] += int(terminal[i])
            fully_steered = bool(episode_steered[i] and steering)
            if counters["env_steps"] <= args.start_training_steps:
                counters["warm_episodes"] += 1
                counters["warm_successes"] += int(terminal[i])
            if fully_steered:
                counters["post_warm_episodes"] += 1
                counters["recent_steered"] = (counters["recent_steered"] + [int(terminal[i])])[-30:]
            win_succ.append(int(terminal[i]))
            if terminal[i]:
                buf.mark_success(torch.as_tensor(ep_rows[i], dtype=torch.long), int(ep_id[i]))
            record = {"type": "episode", "episode": counters["episodes"], "success": bool(terminal[i]),
                      "decisions": len(ep_rows[i]), "env_steps": counters["env_steps"], "steered": bool(steering),
                      "fully_steered": fully_steered}
            if schedule is not None:
                record.update(summary(schedule.current[i]))
                counters["perturbed_episodes"] += int(schedule.current[i] is not None)
            log(record)
            ep_id[i] = counters["next_ep_id"]
            counters["next_ep_id"] += 1
            ep_rows[i] = []
            episode_steered[i] = None
        if schedule is not None and schedule.advance(np.flatnonzero(ended).tolist()):
            # The ended workers have already reset into the draws that were armed; arm the ones after those.
            ve.set_attr("reset_params", schedule.worker_params("next"))
        raw = out["raw"]
        if args.abort_on_collapse and collapsed(counters["recent_steered"], counters["warm_successes"],
                                                counters["warm_episodes"]):
            raise FloatingPointError("OGPO success collapsed in the last 30 fully steered episodes")

        # updates
        def _sync():
            if use_cuda:
                torch.cuda.synchronize()

        if counters["env_steps"] >= args.start_training_steps and len(buf) >= args.min_buffer:
            _sync(); t_c0 = time.time()
            for _ in range(args.critic_updates):
                m = critic.update(buf.sample(args.critic_batch, generator=gen))
                finite_metrics(m)
                for k in CRITIC_METRICS:
                    win[k].append(m[k])
                _, sb = buf.sample_success(args.critic_batch, generator=gen)
                if sb is not None:
                    finite_metrics(critic.update(sb))
            _sync(); t_a0 = time.time()
            win["t_critic_s"].append(t_a0 - t_c0)
            actor_updates = args.actor_updates if counters["decisions"] % args.actor_every == 0 else 0
            for _ in range(actor_updates):
                m = do_actor_update()
                finite_metrics(m)
                for k, v in m.items():
                    if k in win:
                        win[k].append(v)
            _sync()
            if actor_updates:
                win["t_actor_s"].append(time.time() - t_a0)
            if use_cuda:
                win["gpu_peak_gb"].append(torch.cuda.max_memory_allocated() / 2 ** 30)
                win["gpu_reserved_gb"].append(torch.cuda.max_memory_reserved() / 2 ** 30)

        if counters["decisions"] % args.log_every == 0:
            now = time.time()
            rec = {"type": "train", "decisions": counters["decisions"], "episodes": counters["episodes"],
                   "env_steps": counters["env_steps"], "buffer": len(buf), "steering": bool(steering),
                   "actor_steps": counters["actor_steps"], "critic_steps": critic.steps,
                   "success_rows": int(buf.succ[:len(buf)].sum()),
                   "env_steps_per_s": steps_win / max(1e-9, now - t_win),
                   "recent_success": float(np.mean(win_succ[-100:])) if win_succ else None}
            rec.update({k: float(np.mean(v)) for k, v in win.items() if v})
            log(rec)
            if args.abort_on_collapse and "ratio_mean" in rec and args.start_training_steps >= 20_000:
                unstable = not 0.5 <= rec["ratio_mean"] <= 2.0 or rec["clip_frac"] >= 0.99
                saturated_windows = saturated_windows + 1 if unstable else 0
                if saturated_windows >= 3:
                    raise FloatingPointError("OGPO PPO ratio or clipping saturated across three log windows")
            print("  [train] dec %d ep %d succ %s steps/s %.1f td %.4g pg %.4g bc %.4g adv0 %.2f"
                  % (counters["decisions"], counters["episodes"], rec["recent_success"], rec["env_steps_per_s"],
                     rec.get("td_loss", float("nan")), rec.get("pg_loss", float("nan")),
                     rec.get("bc_loss", float("nan")), rec.get("adv_zero_frac", float("nan"))), flush=True)
            for v in win.values():
                v.clear()
            t_win, steps_win = now, 0

        if time.time() - t_ckpt > args.ckpt_every_min * 60:
            counters["elapsed"] = elapsed0 + time.time() - t_start
            save_all()
            t_ckpt = time.time()

    counters["elapsed"] = elapsed0 + time.time() - t_start
    save_all()
    ve.close()
    _atomic_json(os.path.join(args.output_dir, "summary.json"),
                 {"stop_reason": stop_reason, **counters, "args": {k: v for k, v in vars(args).items()
                                                                  if k not in ("output_dir", "base_policy")}})
    print("DONE reason=%s episodes=%d successes=%d env_steps=%d decisions=%d"
          % (stop_reason, counters["episodes"], counters["successes"], counters["env_steps"],
             counters["decisions"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
