# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Paired evaluation of a steered frozen policy against its own base draw.

Every episode id fixes an initial state (id % 50, or states[id % len(states)] with --init_states), a simulator
reset seed and, at each decision, the noise of candidate 0. The base arm executes candidate 0 only. The steered arm draws N candidates (candidate 0 identical to
the base noise) and executes the critic's argmax. Both arms therefore see the same starting configurations and the
same base noise per (episode, decision), so a difference between them is the critic's doing.

Statistics helpers are plain Python and importable without the simulator. The simulator and LeRobot are imported
inside the functions that need them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from .eval_noise import env_reset_seed, initial_flow_noise
    from .eval_perturbation import apply as apply_perturbation, arm, disarm, draws_for, record_fields
    from .eval_perturbation import add_cli_args as add_perturbation_args, from_cli_args, task_key as make_task_key
    from .init_states import parse_states
    from .qc_sampler import chosen_chunk, env_actions, sample_candidates
except ImportError:
    from eval_noise import env_reset_seed, initial_flow_noise
    from eval_perturbation import apply as apply_perturbation, arm, disarm, draws_for, record_fields
    from eval_perturbation import add_cli_args as add_perturbation_args, from_cli_args, task_key as make_task_key
    from init_states import parse_states
    from qc_sampler import chosen_chunk, env_actions, sample_candidates

N_INIT_STATES = 50


def state_for_episode(episode_id: int, init_states: Optional[Sequence[int]] = None) -> int:
    """Initial state id of an episode: states[id % len(states)], or id % 50 when no list is given."""
    if init_states:
        return int(init_states[int(episode_id) % len(init_states)])
    return int(episode_id) % N_INIT_STATES


# statistics --------------------------------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion. Returns (rate, low, high)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def paired_flips(base: Sequence[bool], steered: Sequence[bool]) -> Dict[str, int]:
    """Counts of paired outcomes over the same episodes."""
    if len(base) != len(steered):
        raise ValueError("paired arms must have the same number of episodes")
    out = {"both_success": 0, "both_fail": 0, "fail_to_success": 0, "success_to_fail": 0}
    for b, s in zip(base, steered):
        key = ("both_success" if s else "success_to_fail") if b else ("fail_to_success" if s else "both_fail")
        out[key] += 1
    return out


def sign_test_p(wins: int, losses: int) -> float:
    """Two sided exact sign test p-value on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def summarize(base: List[dict], steered: List[dict]) -> dict:
    """Paired summary of two lists of per-episode records keyed by `episode_id`."""
    ids = sorted(r["episode_id"] for r in base)
    bm = {r["episode_id"]: bool(r["success"]) for r in base}
    sm = {r["episode_id"]: bool(r["success"]) for r in steered}
    ids = [i for i in ids if i in sm]
    b = [bm[i] for i in ids]
    s = [sm[i] for i in ids]
    flips = paired_flips(b, s)
    out = {"n_episodes": len(ids), "flips": flips,
           "sign_test_p": sign_test_p(flips["fail_to_success"], flips["success_to_fail"])}
    for name, arm in (("base", b), ("steered", s)):
        rate, lo, hi = wilson_interval(sum(arm), len(arm))
        out[name] = {"successes": int(sum(arm)), "rate": rate, "wilson95": [lo, hi]}
    # per initial state table, keyed by the actual state id recorded with each episode
    state_of = {r["episode_id"]: int(r["init_state"]) for r in base if "init_state" in r}
    table: Dict[int, Dict[str, int]] = {}
    for i, bi, si in zip(ids, b, s):
        row = table.setdefault(state_of.get(i, i % N_INIT_STATES), {"n": 0, "base": 0, "steered": 0})
        row["n"] += 1
        row["base"] += int(bi)
        row["steered"] += int(si)
    out["per_init_state"] = {str(k): v for k, v in sorted(table.items())}
    return out


# environment stepping ----------------------------------------------------------------------------------------

def merge_final_obs(raw, finals: list):
    """Replace rows of a batched raw observation by the final observations of episodes that just ended.

    With same-step autoreset the vector environment returns the NEW episode's first observation on the step an
    episode ends, and hands the true last observation back in `info["final_obs"]`. `finals[i]` is that
    observation for environment i, or None.
    """
    if isinstance(raw, dict):
        return {k: merge_final_obs(v, [None if f is None else f[k] for f in finals]) for k, v in raw.items()}
    arr = np.array(raw, copy=True)
    for i, f in enumerate(finals):
        if f is not None:
            arr[i] = np.asarray(f)
    return arr


def _success_flags(term_a: np.ndarray, info) -> np.ndarray:
    try:
        from .env_libero import terminal_success
    except ImportError:
        from env_libero import terminal_success
    succ = terminal_success(term_a, info).astype(bool)
    fi = info.get("final_info") if isinstance(info, dict) else None
    if isinstance(fi, dict) and "is_success" in fi:
        arr = np.asarray(fi["is_success"])
        if arr.dtype == bool and arr.shape == succ.shape:
            succ = term_a & arr
    return succ


def step_chunk(ve, model, result: dict, idx: torch.Tensor, env_post, chunk_h: int,
               frozen: Optional[np.ndarray] = None) -> dict:
    """Execute the chosen chunk for every environment, one simulator step at a time.

    Once an environment's episode ends inside the chunk (success or time limit) it is fed zero actions for the
    rest of the chunk, because the simulator has already reset it and the old plan no longer applies. `frozen`
    marks environments that should receive zero actions throughout (finished evaluation episodes).

    Returns arrays [h, B] `success`, `term`, `trunc`; `raw` (observation after the chunk, which for an ended
    environment is the start of its next episode); `next_raw` (the same, but with the true final observation
    substituted for environments whose episode ended); and `idle_steps` [B], how many steps of a new episode were
    spent idle after the end.
    """
    actions = env_actions(model, result, idx, env_post, chunk_h)
    n = ve.num_envs
    succ = np.zeros((chunk_h, n), dtype=bool)
    term = np.zeros((chunk_h, n), dtype=bool)
    trunc = np.zeros((chunk_h, n), dtype=bool)
    ended = np.zeros(n, dtype=bool) if frozen is None else np.asarray(frozen, dtype=bool).copy()
    ended_here = np.zeros(n, dtype=bool)
    idle = np.zeros(n, dtype=np.int64)
    finals: list = [None] * n
    raw = None
    for k in range(chunk_h):
        a = np.array(actions[k], dtype=np.float32, copy=True)
        a[ended] = 0.0
        raw, _r, term_a, trunc_a, info = ve.step(a)
        term_a = np.asarray(term_a).reshape(-1).astype(bool)
        trunc_a = np.asarray(trunc_a).reshape(-1).astype(bool)
        s_a = _success_flags(term_a, info)
        succ[k], term[k], trunc[k] = s_a & ~ended, term_a & ~ended, trunc_a & ~ended
        fo = info.get("final_obs") if isinstance(info, dict) else None
        newly = (term_a | trunc_a) & ~ended
        if fo is not None:
            for i in np.flatnonzero(newly):
                finals[i] = fo[i]
        idle[ended & ended_here] += 1
        ended_here |= newly
        ended |= newly
    return {"success": succ, "term": term, "trunc": trunc, "raw": raw,
            "next_raw": merge_final_obs(raw, finals), "ended": ended_here, "idle_steps": idle}


# model / env construction (shared with train_qc_bon) ----------------------------------------------------------

def build_frozen_model(base_policy: str, device, denoise_steps: int = 10):
    """The pretrained policy with no value head and no adapters, frozen, in eval mode."""
    try:
        from .action_model import SmolVLAConfig, SmolVLAForRLActionPrediction
    except ImportError:
        from action_model import SmolVLAConfig, SmolVLAForRLActionPrediction
    cfg = SmolVLAConfig(model_path=base_policy, num_steps=denoise_steps, noise_level=0.0,
                        device=str(device), noise_method="flow_ode", add_value_head=False)
    model = SmolVLAForRLActionPrediction(cfg).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def set_egl_device_from_cuda_visible() -> None:
    """Point the EGL renderer at the card named by CUDA_VISIBLE_DEVICES, unless the caller already chose one."""
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") is None:
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if first.isdigit():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = first


# evaluation loop ----------------------------------------------------------------------------------------------

@torch.no_grad()
def run_eval(model, critic, ve, env_pre, env_post, prompts, *, mode: str, episode_ids: Sequence[int],
             n_candidates: int, chunk_h: int, horizon: int, policy_seed: int, env_seed: int, device,
             candidate_chunk: Optional[int] = None, init_states: Optional[Sequence[int]] = None,
             sample_fn=None, select_fn=None, perturbation=None, task_key: int = 0) -> List[dict]:
    """Run the given episode ids, `ve.num_envs` at a time. mode is 'base' (candidate 0) or 'steered' (argmax).

    Episode i starts from `init_states[i % len(init_states)]` (default `i % 50`). The workers must hold the full
    initial state table.

    `perturbation` is an `eval_perturbation.EvalPerturbation` or None. When set, episode i runs under the draw keyed
    on (perturbation seed, `task_key`, i), the same draw every arm and every checkpoint gets for that episode."""
    try:
        from .env_libero import adapt_observation
    except ImportError:
        from env_libero import adapt_observation
    if mode not in ("base", "steered"):
        raise ValueError("mode must be 'base' or 'steered'")
    if mode == "steered" and critic is None and select_fn is None:
        raise ValueError("steered evaluation needs a critic")
    n_envs = ve.num_envs
    use_cuda = torch.device(device).type == "cuda"
    n_cand = 1 if mode == "base" else int(n_candidates)
    chunk, dim = int(model.lerobot_cfg.chunk_size), int(model.lerobot_cfg.max_action_dim)
    n_dec = -(-int(horizon) // int(chunk_h))
    records: List[dict] = []
    all_ids = list(episode_ids)
    for rnd, start in enumerate(range(0, len(all_ids), n_envs)):
        real = all_ids[start:start + n_envs]
        ids = real + [real[-1]] * (n_envs - len(real))
        ve.set_attr("init_state_id", [state_for_episode(i, init_states) for i in ids])
        ve.set_attr("_reset_stride", [0] * n_envs)
        draws = draws_for(perturbation, [task_key] * n_envs, ids)
        if perturbation is not None:
            arm(ve, draws)
        raw, _ = ve.reset(seed=[env_reset_seed(env_seed, i) for i in ids])
        solved = np.zeros(n_envs, dtype=bool)
        finished = np.zeros(n_envs, dtype=bool)
        succ_step = np.full(n_envs, -1, dtype=np.int64)
        finished[len(real):] = True
        for t in range(n_dec):
            obs = adapt_observation(apply_perturbation(raw, draws), env_pre, prompts)
            base_noise = initial_flow_noise(policy_seed, ids, t, chunk, dim, device=device)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(policy_seed) * 1000003 + rnd * 10007 + t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                if sample_fn is not None:
                    res = sample_fn(obs, n_cand, chunk_h, base_noise, gen)
                else:
                    res = sample_candidates(model, obs, n_cand, chunk_h, base_noise=base_noise, generator=gen,
                                            candidate_chunk=candidate_chunk)
            if mode == "base":
                idx = torch.zeros(n_envs, dtype=torch.long, device=res["candidates"].device)
            elif select_fn is not None:
                idx = select_fn(res, gen)
            else:
                idx, _ = critic.select(res["features"], res["state"], res["candidates"])
            out = step_chunk(ve, model, res, idx, env_post, chunk_h, frozen=finished)
            for k in range(chunk_h):
                hit = out["success"][k] & ~finished
                succ_step[hit & (succ_step < 0)] = t * chunk_h + k + 1
                solved |= hit
                finished |= out["term"][k] | out["trunc"][k] | out["success"][k]
            raw = out["raw"]
            if finished.all():
                break
        for i, eid in enumerate(real):
            records.append({"episode_id": int(eid), "success": bool(solved[i]), "succ_step": int(succ_step[i]),
                            "mode": mode,
                            "init_state": state_for_episode(eid, init_states),
                            **({} if perturbation is None else record_fields(perturbation, draws[i]))})
    if perturbation is not None:
        disarm(ve)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paired base vs steered evaluation of a frozen SmolVLA with a QC critic")
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--base_policy", required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--critic", help="critic checkpoint written by train_qc_bon")
    which.add_argument("--base_only", action="store_true",
                       help="evaluate only the pretrained policy (the base arm every paired evaluation shares)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--chunk_h", type=int, default=10)
    ap.add_argument("--n_candidates", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--episode_length", type=int, default=520)
    ap.add_argument("--denoise_steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_states", default=None,
                    help="initial states to cycle through, e.g. '0-4,7' (episode i uses states[i %% len]); default all 50")
    ap.add_argument("--skip_base", action="store_true", help="evaluate only the steered arm")
    try:
        from .qc_wandb import WandbLogger, add_wandb_args
    except ImportError:
        from qc_wandb import WandbLogger, add_wandb_args
    add_wandb_args(ap)
    add_perturbation_args(ap)
    args = ap.parse_args(argv)
    condition = from_cli_args(args, ap.error)
    if args.base_only and args.skip_base:
        ap.error("--base_only with --skip_base would evaluate nothing")
    try:
        args.init_states_list = parse_states(args.init_states)
    except ValueError as exc:
        raise SystemExit("--init_states: %s" % exc)
    wb = WandbLogger(args, args.output_dir, mode=args.wandb_mode, project=args.wandb_project,
                     run_name=args.wandb_run_name)
    args.perturbation_condition = condition  # attached after the logger copies args
    try:
        return _main(args, wb)
    finally:
        wb.finish(summary_path=os.path.join(args.output_dir, "summary.json"), critic_path=args.critic)


def _main(args, wb) -> int:
    set_egl_device_from_cuda_visible()
    try:
        from .env_libero import build_env, get_task_prompts
        from .env_processors import make_processors
        from .qc_critic import QCritic
    except ImportError:
        from env_libero import build_env, get_task_prompts
        from env_processors import make_processors
        from qc_critic import QCritic

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_frozen_model(args.base_policy, device, args.denoise_steps)
    critic = None if args.base_only else QCritic.load(args.critic, device=device)
    tasks = [(args.suite, args.task_id)] * args.num_envs
    ve, _, _, _ = build_env(tasks, args.episode_length, args.seed)
    env_pre, env_post = make_processors(args.suite, model.lerobot_cfg)
    prompts = get_task_prompts(ve)
    ids = list(range(args.episodes))
    common = dict(episode_ids=ids, n_candidates=args.n_candidates, chunk_h=args.chunk_h,
                  horizon=args.episode_length, policy_seed=args.seed, env_seed=args.seed, device=device,
                  init_states=args.init_states_list, perturbation=args.perturbation_condition,
                  task_key=make_task_key(args.suite, args.task_id))
    t0 = time.time()
    steered = [] if args.base_only else run_eval(model, critic, ve, env_pre, env_post, prompts, mode="steered",
                                                 **common)
    base = [] if args.skip_base else run_eval(model, None, ve, env_pre, env_post, prompts, mode="base", **common)
    ve.close()
    if base and steered:
        summary = summarize(base, steered)
    else:
        arm_name, recs = ("base", base) if base else ("steered", steered)
        k = sum(r["success"] for r in recs)
        rate, lo, hi = wilson_interval(k, len(recs))
        summary = {arm_name: {"successes": int(k), "rate": rate, "wilson95": [lo, hi]}}
    cond = args.perturbation_condition
    summary.update({"seconds": time.time() - t0, "perturbation": None if cond is None else cond.describe(),
                    "args": {k: v for k, v in vars(args).items() if k != "perturbation_condition"}})
    with open(os.path.join(args.output_dir, "eval_records.jsonl"), "w") as fh:
        for r in base + steered:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(args.output_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    if "base" in summary and "steered" in summary:
        wb.log_eval(summary, 0, 0)
    print("DONE", json.dumps({k: summary[k] for k in ("base", "steered") if k in summary}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
