# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Off-policy best-of-N steering of a frozen SmolVLA on one LIBERO task (QC best-of-N, critic on frozen features).

Each decision samples N chunks per environment from the frozen policy, stores them with the pooled prefix features,
and executes one: a uniformly random candidate during warm-up (which is the base policy), then the critic's argmax
with epsilon-random exploration. The environment executes `chunk_h` actions per decision and the per-step success
is folded into one discounted h-step reward. A chunk critic is trained by TD learning on one replay buffer that
keeps the data of both phases. The policy weights never change, so the result is a steered policy, not a new set
of weights.

Importable without a GPU or the simulator; heavy imports happen inside main().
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qc_buffer import ReplayBuffer, fold_chunk, mc_returns  # noqa: E402
from qc_critic import QCritic  # noqa: E402
from qc_eval import (build_frozen_model, run_eval, set_egl_device_from_cuda_visible,  # noqa: E402
                     step_chunk, summarize)
from init_states import parse_states, restrict_train_states  # noqa: E402
from qc_sampler import chosen_chunk, sample_candidates  # noqa: E402
from qc_wandb import WandbLogger, add_wandb_args  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--num_envs", type=int, required=True, help="simulator processes on this GPU")
    p.add_argument("--chunk_h", type=int, default=10, help="env actions executed per decision")
    p.add_argument("--n_candidates", type=int, default=16)
    p.add_argument("--utd", type=float, default=1.0, help="critic gradient steps per decision batch (fractions ok)")
    p.add_argument("--warmup_episodes", type=int, default=100, help="episodes of base-policy acting first")
    p.add_argument("--epsilon", type=float, default=0.1, help="probability of a random candidate when steering")
    p.add_argument("--gamma", type=float, default=0.99, help="per environment step")
    p.add_argument("--episode_length", type=int, default=520)
    p.add_argument("--base_policy", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_env_steps", type=int, default=0, help="0 means no limit")
    p.add_argument("--max_hours", type=float, default=0.0, help="0 means no limit")
    p.add_argument("--max_episodes", type=int, default=0, help="0 means no limit")
    p.add_argument("--eval_every_episodes", type=int, default=0, help="0 disables interim paired evaluation")
    p.add_argument("--eval_episodes", type=int, default=100)
    p.add_argument("--gpu_note", default="", help="free text recorded in the run log, e.g. which card")
    p.add_argument("--denoise_steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--ensemble", type=int, default=5)
    p.add_argument("--mc_floor", action="store_true", help="lift TD targets to the observed discounted return")
    p.add_argument("--lcb_beta", type=float, default=0.0, help="ensemble-std penalty when ranking candidates")
    p.add_argument("--buffer_capacity", type=int, default=200000)
    p.add_argument("--min_buffer", type=int, default=1000, help="rows needed before critic updates start")
    p.add_argument("--candidate_chunk", type=int, default=0, help="integrate this many candidates at once, 0 all")
    p.add_argument("--log_every", type=int, default=20, help="decisions between training log lines")
    p.add_argument("--ckpt_every_min", type=float, default=20.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train_states", default=None,
                   help="initial states to train on, e.g. '0-9,20-49'; default all 50")
    p.add_argument("--eval_states", default=None,
                   help="initial states for the periodic eval (episode i uses states[i %% len]); default all 50")
    add_wandb_args(p)
    args = p.parse_args(argv)
    if args.chunk_h < 1 or args.n_candidates < 1 or args.num_envs < 1:
        raise SystemExit("--chunk_h, --n_candidates and --num_envs must be at least 1")
    if not 0.0 <= args.epsilon <= 1.0:
        raise SystemExit("--epsilon must lie in [0, 1]")
    if args.utd < 0:
        raise SystemExit("--utd must be non-negative")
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
    set_egl_device_from_cuda_visible()
    os.makedirs(args.output_dir, exist_ok=True)
    wb = WandbLogger(args, args.output_dir, mode=args.wandb_mode, project=args.wandb_project,
                     run_name=args.wandb_run_name)
    try:
        return _run(args, wb)
    except BaseException as exc:  # make failures visible to a log monitor
        print("FAIL %s: %s" % (type(exc).__name__, exc), flush=True)
        raise
    finally:
        wb.finish(summary_path=os.path.join(args.output_dir, "summary.json"),
                  critic_path=os.path.join(args.output_dir, "critic.pt"))


def _run(args, wb) -> int:
    from env_libero import adapt_observation, build_env, get_task_prompts, set_initial_states
    from env_processors import make_processors
    from seeding import train_reset_seeds

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print("  [run] device %s, gpu_note %r, EGL device %s" % (device, args.gpu_note,
          os.environ.get("MUJOCO_EGL_DEVICE_ID")), flush=True)

    model = build_frozen_model(args.base_policy, device, args.denoise_steps)
    if args.chunk_h > model.action_chunk:
        raise SystemExit("--chunk_h %d exceeds the policy chunk %d" % (args.chunk_h, model.action_chunk))
    n_envs, h, n_cand = args.num_envs, args.chunk_h, args.n_candidates
    tasks = [(args.suite, args.task_id)] * n_envs
    ve, _, raw, _ = build_env(tasks, args.episode_length, args.seed)
    env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
    prompts = get_task_prompts(ve)
    full_tables = ve.get_attr("_init_states") if args.train_states_list else None

    def set_train_states():
        if args.train_states_list:
            restrict_train_states(ve, full_tables, args.train_states_list)
        set_initial_states(ve, "train", n_envs, per_task=1, eval_batch=0, n_init_states=n_envs)

    set_train_states()

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    critic_path = os.path.join(args.output_dir, "critic.pt")
    buffer_path = os.path.join(args.output_dir, "buffer.pt")
    state_path = os.path.join(args.output_dir, "train_state.json")
    base_eval_path = os.path.join(args.output_dir, "base_eval.json")

    def log(rec):
        rec["t"] = time.time()
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        wb.log_record(rec)

    critic = buf = None
    counters = {"episodes": 0, "successes": 0, "env_steps": 0, "decisions": 0, "elapsed": 0.0, "next_eval": 0,
                "next_ep_id": 0}
    base_records = None
    if args.resume and os.path.exists(state_path):
        counters.update(json.load(open(state_path)))
        if os.path.exists(base_eval_path):
            base_records = json.load(open(base_eval_path))
        saved = counters.pop("split", None)
        if saved is not None:
            for key in ("train_states", "eval_states"):
                if getattr(args, key + "_list") is None:
                    setattr(args, key + "_list", saved[key])
                elif getattr(args, key + "_list") != saved[key]:
                    raise SystemExit("--%s differs from the run being resumed (%s)" % (key, saved[key]))
            if args.train_states_list:
                full_tables = ve.get_attr("_init_states")
                set_train_states()
        elif args.train_states_list or args.eval_states_list:
            raise SystemExit("--resume: the saved run has no recorded split; refusing to change it")
        print("  [resume] %s" % counters, flush=True)
        exp = [(args.eval_states_list[i % len(args.eval_states_list)] if args.eval_states_list else i % 50)
               for i in range(args.eval_episodes)]
        if base_records is not None and [r.get("init_state", r["episode_id"] % 50)
                                         for r in base_records[:len(exp)]] != exp[:len(base_records)]:
            print("  [resume] cached base eval used other states, recomputing", flush=True)
            base_records = None
    if args.eval_every_episodes and not counters["next_eval"]:
        counters["next_eval"] = counters["episodes"] + args.eval_every_episodes

    def save_all():
        if critic is None:
            return
        critic.save(critic_path)
        buf.save(buffer_path)
        _atomic_json(state_path, {**counters, "split": {"train_states": args.train_states_list,
                                                        "eval_states": args.eval_states_list}})

    # per environment bookkeeping
    pend = None                                   # dict of tensors for the previous decision, or None
    pend_valid = np.zeros(n_envs, dtype=bool)     # row still waiting for its next state
    ep_id = np.arange(n_envs) + counters["next_ep_id"]
    counters["next_ep_id"] = int(ep_id.max()) + 1
    ep_rows = [[] for _ in range(n_envs)]
    ep_rews = [[] for _ in range(n_envs)]
    ep_steps = np.zeros(n_envs, dtype=np.int64)
    gamma_h = args.gamma ** h
    utd_credit = 0.0
    win = {"td_loss": [], "q_mean": [], "ens_std_sa": [], "q_spread": [], "ens_std": [], "q_best": [], "q_gain": [], "grad_norm": []}
    win_succ = []
    t_start = time.time()
    t_win = time.time()
    steps_win = 0
    t_ckpt = time.time()
    elapsed0 = counters["elapsed"]

    def to_cpu(res):
        return {k: res[k].detach().to("cpu") for k in ("features", "state", "candidates")}

    def push(rows_mask, row, nxt, term, rew):
        """Write the selected environments' rows and remember them for the Monte Carlo bookkeeping."""
        sel = torch.as_tensor(np.flatnonzero(rows_mask))
        if len(sel) == 0:
            return
        written = buf.add(row["features"][sel], row["state"][sel], row["candidates"][sel], row["idx"][sel],
                          rew[sel], term[sel], torch.as_tensor(ep_id[sel.numpy()]),
                          nxt["features"][sel], nxt["state"][sel], nxt["candidates"][sel])
        for j, i in enumerate(sel.tolist()):
            ep_rows[i].append(int(written[j]))
            ep_rews[i].append(float(rew[i]))

    def reset_envs():
        nonlocal raw, pend, pend_valid
        set_train_states()
        raw, _ = ve.reset(seed=train_reset_seeds(args.seed, counters["episodes"] + 1, n_envs))
        pend, pend_valid[:] = None, False
        for i in range(n_envs):
            ep_rows[i], ep_rews[i] = [], []
        ep_steps[:] = 0

    stop_reason = "limit"
    while True:
        elapsed = elapsed0 + time.time() - t_start
        if args.max_hours and elapsed > args.max_hours * 3600:
            stop_reason = "max_hours"; break  # noqa: E702
        if args.max_env_steps and counters["env_steps"] >= args.max_env_steps:
            stop_reason = "max_env_steps"; break  # noqa: E702
        if args.max_episodes and counters["episodes"] >= args.max_episodes:
            stop_reason = "max_episodes"; break  # noqa: E702

        steering = counters["episodes"] >= args.warmup_episodes
        obs = adapt_observation(raw, env_pre, prompts)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            res = sample_candidates(model, obs, n_cand, h, generator=gen,
                                    candidate_chunk=args.candidate_chunk or None)
        cur = to_cpu(res)

        if critic is None:
            critic = QCritic(cur["features"].shape[1], cur["state"].shape[1], h, k=args.ensemble, lr=args.lr,
                             gamma=args.gamma, tau=args.tau, mc_floor=args.mc_floor, lcb_beta=args.lcb_beta,
                             device=device)
            buf = ReplayBuffer(args.buffer_capacity, cur["features"].shape[1], cur["state"].shape[1], n_cand, h,
                               device=device)
            if args.resume and os.path.exists(critic_path) and os.path.exists(buffer_path):
                critic.load_state_dict(torch.load(critic_path, map_location="cpu", weights_only=False))
                buf.load(buffer_path)
                print("  [resume] critic and %d buffer rows restored" % len(buf), flush=True)

        # the previous decision's rows now have their next state
        if pend is not None and pend_valid.any():
            push(pend_valid, pend, cur, pend["term"], pend["rew"])
        pend_valid[:] = False

        # choose
        info = {}
        if steering:
            idx, info = critic.select(res["features"], res["state"], res["candidates"])
            idx = idx.cpu()
            explore = torch.as_tensor(rng.random(n_envs) < args.epsilon)
            idx = torch.where(explore, torch.as_tensor(rng.integers(0, n_cand, n_envs)), idx)
        else:
            idx = torch.as_tensor(rng.integers(0, n_cand, n_envs))
            if len(buf) >= args.min_buffer:  # still report spreads during warm-up
                _, info = critic.select(res["features"], res["state"], res["candidates"])
        for k, v in info.items():
            win[k].append(v)

        out = step_chunk(ve, model, res, idx.to(res["candidates"].device), env_post, h)
        rsum, terminal, ended, _end_step = fold_chunk(out["success"], out["term"], out["trunc"], args.gamma)
        counters["env_steps"] += n_envs * h
        counters["decisions"] += 1
        steps_win += n_envs * h

        row = {"features": cur["features"], "state": cur["state"], "candidates": cur["candidates"], "idx": idx,
               "rew": torch.as_tensor(rsum), "term": torch.as_tensor(terminal.astype(np.float32))}
        ep_steps += h

        # episodes that ended inside this chunk are written now; success needs no next state, a time limit does
        trunc_end = ended & ~terminal
        if trunc_end.any():
            nobs = adapt_observation(out["next_raw"], env_pre, prompts)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                nres = sample_candidates(model, nobs, n_cand, h, generator=gen,
                                         candidate_chunk=args.candidate_chunk or None)
            nxt = to_cpu(nres)
            for key in nxt:  # successful rows keep their own state as an unused, finite next state
                nxt[key] = torch.where(torch.as_tensor(trunc_end).view(-1, *([1] * (nxt[key].dim() - 1))),
                                       nxt[key], cur[key])
        else:
            nxt = cur
        if ended.any():
            push(ended, row, nxt, row["term"], row["rew"])
        pend = row if (~ended).any() else None
        pend_valid[:] = ~ended

        for i in np.flatnonzero(ended):
            mc = mc_returns(np.asarray(ep_rews[i]), gamma_h)
            buf.set_mc(torch.as_tensor(ep_rows[i], dtype=torch.long), int(ep_id[i]), mc)
            counters["episodes"] += 1
            counters["successes"] += int(terminal[i])
            win_succ.append(int(terminal[i]))
            log({"type": "episode", "episode": counters["episodes"], "success": bool(terminal[i]),
                 "decisions": len(ep_rows[i]), "env_steps": counters["env_steps"], "steered": bool(steering)})
            ep_id[i] = counters["next_ep_id"]
            counters["next_ep_id"] += 1
            ep_rows[i], ep_rews[i] = [], []
            ep_steps[i] = int(out["idle_steps"][i])
        raw = out["raw"]

        # critic updates
        if len(buf) >= args.min_buffer:
            utd_credit += args.utd
            n_up = int(utd_credit)
            utd_credit -= n_up
            for _ in range(n_up):
                m = critic.update(buf.sample(args.batch_size, generator=gen))
                for k in ("td_loss", "q_mean", "ens_std_sa", "grad_norm"):
                    win[k].append(m[k])

        if counters["decisions"] % args.log_every == 0:
            now = time.time()
            rec = {"type": "train", "decisions": counters["decisions"], "episodes": counters["episodes"],
                   "env_steps": counters["env_steps"], "buffer": len(buf), "steering": bool(steering),
                   "utd": args.utd,
                   "env_steps_per_s": steps_win / max(1e-9, now - t_win),
                   "recent_success": float(np.mean(win_succ[-100:])) if win_succ else None}
            rec.update({k: float(np.mean(v)) for k, v in win.items() if v})
            log(rec)
            print("  [train] dec %d ep %d succ %s steps/s %.1f td %.4g spread %.4g"
                  % (counters["decisions"], counters["episodes"], rec["recent_success"],
                     rec["env_steps_per_s"], rec.get("td_loss", float("nan")), rec.get("q_spread", float("nan"))),
                  flush=True)
            for v in win.values():
                v.clear()
            t_win, steps_win = now, 0

        # interim paired evaluation on fixed initial states
        if args.eval_every_episodes and counters["episodes"] >= counters["next_eval"]:
            counters["next_eval"] = counters["episodes"] + args.eval_every_episodes
            ids = list(range(args.eval_episodes))
            common = dict(episode_ids=ids, n_candidates=n_cand, chunk_h=h, horizon=args.episode_length,
                          policy_seed=args.seed, env_seed=args.seed, device=device,
                          candidate_chunk=args.candidate_chunk or None, init_states=args.eval_states_list)
            if args.train_states_list:  # evaluation needs the full table; reset_envs() restores the restriction
                restrict_train_states(ve, full_tables, None)
            if base_records is None:
                base_records = run_eval(model, None, ve, env_pre, env_post, prompts, mode="base", **common)
                _atomic_json(base_eval_path, base_records)
            steered = run_eval(model, critic, ve, env_pre, env_post, prompts, mode="steered", **common)
            summ = summarize(base_records, steered)
            summ.update({"type": "eval", "episodes_trained": counters["episodes"],
                         "env_steps": counters["env_steps"]})
            log({k: v for k, v in summ.items() if k != "per_init_state"})
            wb.log_eval(summ, counters["env_steps"], counters["episodes"])
            os.makedirs(os.path.join(args.output_dir, "eval"), exist_ok=True)
            _atomic_json(os.path.join(args.output_dir, "eval", "eval_%06d.json" % counters["episodes"]), summ)
            print("  [eval] ep %d base %.3f steered %.3f flips +%d/-%d"
                  % (counters["episodes"], summ["base"]["rate"], summ["steered"]["rate"],
                     summ["flips"]["fail_to_success"], summ["flips"]["success_to_fail"]), flush=True)
            reset_envs()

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
