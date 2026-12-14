#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the RLinf PPO port: parity with RLinf's own loss and GAE functions, batching, the update loop,
observation storage and argument validation.

The parity tests read the function definitions out of an RLinf checkout (RLINF_PATH, default ../RLinf beside this
repository) with `ast`, because importing RLinf needs Ray. They are skipped, and say so, when no checkout is found.
"""

import ast
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rlinf_ppo import (UpdateConfig, actor_critic_loss, build_adamw, chunk_logprob, compute_advantages,  # noqa: E402
                       gae_episode, global_batch_plan, huber_loss, ppo_actor_loss, ppo_critic_loss, run_update,
                       safe_normalize)
from rlinf_rollout import ObsStore, flatten_episodes  # noqa: E402

RLINF_PATH = os.environ.get("RLINF_PATH", os.path.join(os.path.dirname(ROOT), "RLinf"))


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


def _close(a, b, tol=1e-6):
    return torch.allclose(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=tol, rtol=tol)


def _rlinf_functions():
    """RLinf's functions by name, executed from source with their decorators removed, or None."""
    files = {
        "rlinf/utils/utils.py": ("_reduce_mean", "_reduce_sum", "masked_mean", "masked_mean_ratio"),
        "rlinf/algorithms/utils.py": ("resolve_clip_ratio_c", "huber_loss", "safe_normalize"),
        "rlinf/algorithms/losses.py": ("_aggregate_loss", "compute_ppo_actor_loss", "compute_ppo_critic_loss"),
        "rlinf/algorithms/advantages.py": ("compute_gae_advantages_and_returns",),
    }
    if not os.path.isdir(os.path.join(RLINF_PATH, "rlinf")):
        return None
    ns = {"torch": torch, "math": math, "Optional": __import__("typing").Optional,
          "Callable": __import__("typing").Callable, "Any": __import__("typing").Any,
          "TYPE_CHECKING": False,
          "compute_critic_explained_variance_stats": lambda **kw: {},
          "masked_reduce": None, "apply_importance_sampling_correction": None,
          "kl_penalty": None}
    for rel, names in files.items():
        tree = ast.parse(open(os.path.join(RLINF_PATH, rel)).read())
        found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
        missing = set(names) - set(found)
        if missing and rel != "rlinf/utils/utils.py":
            raise SystemExit("RLinf moved %s out of %s" % (sorted(missing), rel))
        for name in names:
            if name not in found:
                continue
            node = found[name]
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), rel, "exec"), ns)
    ns.setdefault("_reduce_mean", lambda v, axis=None: v.mean() if axis is None else v.mean(axis))
    ns.setdefault("_reduce_sum", lambda v, axis=None: v.sum() if axis is None else v.sum(axis))
    return ns


def test_parity_with_rlinf_losses():
    rl = _rlinf_functions()
    if rl is None:
        print("skip test_parity_with_rlinf_losses: no RLinf checkout at %s" % RLINF_PATH)
        return
    g = torch.Generator().manual_seed(0)
    n = 37
    logp = torch.randn(n, generator=g) * 3
    old = logp + torch.randn(n, generator=g) * 0.4
    adv = torch.randn(n, generator=g)
    values = torch.randn(n, generator=g)
    prev = values + torch.randn(n, generator=g) * 0.5
    ret = torch.randn(n, generator=g) * 4
    mask = torch.ones(n, dtype=torch.bool)
    a_ref, a_m = rl["compute_ppo_actor_loss"](logprobs=logp, old_logprobs=old, clip_ratio_low=0.2,
                                               clip_ratio_high=0.2, advantages=adv, loss_mask=mask,
                                               loss_agg_func=rl["masked_mean"])
    a, m = ppo_actor_loss(logp, old, adv, 0.2, 0.2)
    _check(_close(a, a_ref), "actor loss %s vs RLinf %s" % (a, a_ref))
    for k in ("actor/clip_fraction", "actor/approx_kl", "actor/ratio"):
        _check(abs(m[k] - float(a_m[k])) < 1e-6, "%s %s vs RLinf %s" % (k, m[k], float(a_m[k])))
    c_ref, _ = rl["compute_ppo_critic_loss"](values=values, returns=ret, prev_values=prev, value_clip=0.2,
                                             huber_delta=10.0, loss_mask=mask, loss_agg_func=rl["masked_mean"])
    c, _ = ppo_critic_loss(values, ret, prev, 0.2, 10.0)
    _check(_close(c, c_ref), "critic loss %s vs RLinf %s" % (c, c_ref))
    c_ref2, _ = rl["compute_ppo_critic_loss"](values=values, returns=ret, prev_values=prev, value_clip=0.2,
                                              huber_delta=0.5, loss_mask=mask, loss_agg_func=rl["masked_mean"])
    c2, _ = ppo_critic_loss(values, ret, prev, 0.2, 0.5)
    _check(_close(c2, c_ref2), "critic loss in the linear Huber regime")
    _check(_close(huber_loss(ret, 1.0), rl["huber_loss"](ret, 1.0)), "huber")
    _check(_close(safe_normalize(ret), rl["safe_normalize"](ret, mask)), "safe_normalize")


def test_parity_with_rlinf_trajectory_weighting():
    """RLinf's loss over a padded slot grid (masked slots after each trajectory's end, `loss_mask_ratio` = trajectory
    length / reference length) equals the port's loss over the valid rows, rescaled from rows to slots as
    run_update does."""
    rl = _rlinf_functions()
    if rl is None:
        print("skip test_parity_with_rlinf_trajectory_weighting: no RLinf checkout at %s" % RLINF_PATH)
        return
    g = torch.Generator().manual_seed(2)
    horizon, chunk = 6, 10
    env_steps = [60, 23, 41, 60, 7]  # failures run the full 60 steps; successes end inside a chunk
    n_slots = horizon * len(env_steps)
    mask = torch.zeros(horizon, len(env_steps), dtype=torch.bool)
    lmr = torch.zeros(horizon, len(env_steps))
    for b, L in enumerate(env_steps):
        mask[:math.ceil(L / chunk), b] = True
        lmr[:, b] = L / float(horizon * chunk)
    logp = torch.randn(horizon, len(env_steps), generator=g) * 3
    old = logp + torch.randn(horizon, len(env_steps), generator=g) * 0.3
    adv = torch.randn(horizon, len(env_steps), generator=g)
    values = torch.randn(horizon, len(env_steps), generator=g)
    prev = values + torch.randn(horizon, len(env_steps), generator=g) * 0.5
    ret = torch.randn(horizon, len(env_steps), generator=g) * 4
    flat = lambda t: t.reshape(-1)  # noqa: E731
    a_ref, _ = rl["compute_ppo_actor_loss"](logprobs=flat(logp), old_logprobs=flat(old), clip_ratio_low=0.2,
                                            clip_ratio_high=0.2, advantages=flat(adv), loss_mask=flat(mask),
                                            loss_agg_func=rl["masked_mean"], loss_mask_ratio=flat(lmr))
    c_ref, _ = rl["compute_ppo_critic_loss"](values=flat(values), returns=flat(ret), prev_values=flat(prev),
                                             value_clip=0.2, huber_delta=10.0, loss_mask=flat(mask),
                                             loss_agg_func=rl["masked_mean"], loss_mask_ratio=flat(lmr))
    v = flat(mask)
    share = int(v.sum()) / n_slots
    a, _ = ppo_actor_loss(flat(logp)[v], flat(old)[v], flat(adv)[v], 0.2, 0.2, flat(lmr)[v])
    c, _ = ppo_critic_loss(flat(values)[v], flat(ret)[v], flat(prev)[v], 0.2, 10.0, flat(lmr)[v])
    _check(_close(a * share, a_ref, 1e-5), "weighted actor loss %s vs RLinf %s" % (a * share, a_ref))
    _check(_close(c * share, c_ref, 1e-5), "weighted critic loss %s vs RLinf %s" % (c * share, c_ref))
    # Every trajectory counts the same: the weighted sum over one trajectory's rows is its mean times its slots.
    x = torch.arange(1.0, 4.0)
    _check(_close((x / (3 / 6.0)).sum() / 6, x.mean()), "per-trajectory mean")


def test_parity_with_rlinf_gae():
    """Per-episode GAE equals RLinf's grid GAE over several complete episodes laid out as RLinf lays them out."""
    rl = _rlinf_functions()
    if rl is None:
        print("skip test_parity_with_rlinf_gae: no RLinf checkout at %s" % RLINF_PATH)
        return
    g = torch.Generator().manual_seed(1)
    lengths = [7, 3, 12, 1]
    T = max(lengths)
    eps = []
    rewards = torch.zeros(T, len(lengths))
    values = torch.zeros(T + 1, len(lengths))
    dones = torch.zeros(T + 1, len(lengths), dtype=torch.bool)
    for b, L in enumerate(lengths):
        r = [0.0] * L
        if b % 2 == 0:
            r[-1] = 1.0  # success on the last decision
        v = torch.rand(L, generator=g).tolist()
        eps.append({"rewards": r, "values": v})
        rewards[:L, b] = torch.tensor(r)
        values[:L, b] = torch.tensor(v)
        dones[L:, b] = True  # done from the step after the episode's last decision, as RLinf's dones[t+1]
    adv_ref, ret_ref = rl["compute_gae_advantages_and_returns"](
        rewards=rewards, gamma=0.99, gae_lambda=0.95, values=values, normalize_advantages=False, dones=dones)
    adv, ret = compute_advantages(eps, 0.99, 0.95, normalize=False)
    ref_a = torch.cat([adv_ref[:L, b] for b, L in enumerate(lengths)])
    ref_r = torch.cat([ret_ref[:L, b] for b, L in enumerate(lengths)])
    _check(_close(adv, ref_a, 1e-5), "GAE advantages differ from RLinf:\n%s\n%s" % (adv, ref_a))
    _check(_close(ret, ref_r, 1e-5), "GAE returns differ from RLinf")


def test_gae_by_hand():
    a, r = gae_episode([0.0, 1.0], [0.5, 0.2], gamma=0.9, gae_lambda=0.5)
    d1 = 1.0 - 0.2
    d0 = 0.0 + 0.9 * 0.2 - 0.5
    _check(abs(a[1] - d1) < 1e-9 and abs(a[0] - (d0 + 0.9 * 0.5 * d1)) < 1e-9, "hand GAE %s" % a)
    _check(abs(r[0] - (a[0] + 0.5)) < 1e-9, "returns are advantage plus value")
    adv, _ = compute_advantages([{"rewards": [0, 1], "values": [0.1, 0.3]}, {"rewards": [0], "values": [0.2]}],
                                0.99, 0.95)
    _check(abs(float(adv.mean())) < 1e-6 and abs(float(adv.std()) - 1) < 1e-3, "advantages normalised")


def test_chunk_logprob_crops_executed_actions():
    lp = torch.zeros(2, 50, 32)
    lp[:, :10, :7] = 1.0
    lp[:, 10:, :] = 100.0
    lp[:, :, 7:] = 100.0
    _check(torch.equal(chunk_logprob(lp, 10, 7), torch.full((2,), 70.0)), "chunk crop")


def test_global_batch_plan():
    g = torch.Generator().manual_seed(0)
    for rows, slots, gbs, mbs in ((3000, None, 256, 64), (100, None, 256, 64), (513, None, 256, 100),
                                  (7, None, 2, 3), (2370, 3328, 256, 64), (5, 3328, 256, 64), (0, 512, 256, 64)):
        plan = global_batch_plan(rows, gbs, mbs, g, slots)
        n_slots = rows if slots is None else slots
        _check(len(plan) == max(1, n_slots // gbs), "number of global batches for %d slots" % n_slots)
        seen = [int(i) for micro, _ in plan for m in micro for i in m]
        _check(sorted(seen) == list(range(rows)), "every row exactly once")
        _check(all(m.numel() <= mbs for micro, _ in plan for m in micro), "micro batch bound")
        _check(all(m.numel() > 0 for micro, _ in plan for m in micro), "no empty micro batch")
        sizes = [s for _, s in plan]
        _check(sum(sizes) == n_slots and max(sizes) - min(sizes) <= 1, "global batches balanced: %s" % sizes)
    _check(len(global_batch_plan(2370, 256, 64, g, 3328)) == 13, "64 episodes x 52 slots = 13 global batches")
    try:
        global_batch_plan(10, 4, 2, g, 5)
    except ValueError:
        pass
    else:
        raise SystemExit("global_batch_plan accepted fewer slots than rows")


class _Toy(torch.nn.Module):
    """A Gaussian policy over a scalar with a value head, to exercise run_update end to end."""

    def __init__(self):
        super().__init__()
        self.mu = torch.nn.Linear(3, 1)
        self.value_head = torch.nn.Linear(3, 1)


def test_run_update_moves_toward_advantage_and_checks_ratio():
    torch.manual_seed(0)
    model = _Toy()
    opt = build_adamw(model, lr=1e-2, value_lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    _check([g["lr"] for g in opt.param_groups] == [1e-2, 1e-2] and opt.param_groups[0]["betas"] == (0.9, 0.95),
           "AdamW groups")
    n = 64
    x = torch.randn(n, 3)
    with torch.no_grad():
        mu0 = model.mu(x)[:, 0]
    a = mu0 + torch.randn(n) * 0.5
    adv = torch.where(a > mu0, 1.0, -1.0)

    def logp(rows):
        mu = model.mu(x[rows])[:, 0]
        return -0.5 * ((a[rows] - mu) / 0.5) ** 2

    with torch.no_grad():
        old = logp(torch.arange(n))
    batch = {"old_logprobs": old, "advantages": adv, "returns": torch.ones(n), "prev_values": torch.zeros(n)}
    seen = {}

    def recompute(rows):
        return logp(rows), model.value_head(x[rows])[:, 0]

    cfg = UpdateConfig(update_epoch=2, global_batch_size=16, micro_batch_size=8, clip_ratio_low=0.2,
                       clip_ratio_high=0.2, value_clip=0.2, huber_delta=10.0, clip_grad=2.0)
    m = run_update(batch, cfg, opt, [p for p in model.parameters()], recompute, torch.Generator().manual_seed(0),
                   on_first_micro_batch=lambda mm: seen.update(mm))
    _check(abs(seen["actor/ratio"] - 1.0) < 1e-6, "first micro batch ratio %s" % seen["actor/ratio"])
    _check(m["optimizer_steps"] == 2 * (n // 16), "one step per global batch per epoch: %s" % m["optimizer_steps"])
    with torch.no_grad():
        new = logp(torch.arange(n))
    _check(float(((new - old) * adv).mean()) > 0, "the update raised the likelihood of positive-advantage actions")

    # With masked slots the step count follows the slots, and a global batch with no real row still steps.
    m2 = run_update({**batch, "old_logprobs": new, "loss_mask_ratio": torch.full((n,), 0.5)}, cfg, opt,
                    [p for p in model.parameters()], recompute, torch.Generator().manual_seed(1), slots=16 * 40)
    _check(m2["optimizer_steps"] == 2 * 40, "steps follow the slots: %s" % m2["optimizer_steps"])
    before = [p.detach().clone() for p in model.parameters()]
    m3 = run_update({k: v[:0] for k, v in batch.items()}, cfg, opt, [p for p in model.parameters()], recompute,
                    torch.Generator().manual_seed(2), slots=16)
    _check(m3["optimizer_steps"] == 2, "an all-masked batch still steps: %s" % m3["optimizer_steps"])
    _check(any(not torch.equal(b, p) for b, p in zip(before, model.parameters())),
           "the zero-gradient step still moves the weights (AdamW momentum and weight decay), as in RLinf")


def test_actor_critic_loss_is_the_sum():
    t = [torch.randn(5) for _ in range(6)]
    loss, m = actor_critic_loss(*t, clip_ratio_low=0.2, clip_ratio_high=0.2, value_clip=0.2, huber_delta=10.0)
    _check(abs(float(loss) - m["actor/policy_loss"] - m["critic/value_loss"]) < 1e-5, "loss = actor + critic")


def test_obs_store_roundtrip_and_flatten():
    store = ObsStore()
    imgs = torch.randint(0, 256, (3, 3, 8, 8)).float() / 255.0
    obs = {"main_images": imgs, "wrist_images": imgs.flip(0), "states": torch.randn(3, 8),
           "task_descriptions": ["a", "b", "c"]}
    rows = store.add_rows(obs, [0, 2])
    _check(store.quantised["main_images"] is True, "8-bit images stored as uint8")
    out = store.batch(rows, "cpu")
    _check(torch.equal(out["main_images"], imgs[[0, 2]]) and torch.equal(out["wrist_images"], imgs.flip(0)[[0, 2]]),
           "images round-trip exactly")
    _check(out["task_descriptions"] == ["a", "c"] and torch.equal(out["states"], obs["states"][[0, 2]]), "rows")
    store2 = ObsStore()
    store2.add_rows({**obs, "main_images": imgs + 1e-4}, [0])
    _check(store2.quantised["main_images"] is False, "non-8-bit images kept as float")
    ep = {"rows": [5, 6], "chains": [torch.zeros(2, 2), torch.ones(2, 2)],
          "denoise_inds": [torch.tensor([1, 1]), torch.tensor([3, 3])], "logprobs": [-1.0, -2.0],
          "values": [0.1, 0.2]}
    f = flatten_episodes([ep, {**ep, "rows": [7, 8]}])
    _check(f["rows"].tolist() == [5, 6, 7, 8] and f["chains"].shape == (4, 2, 2)
           and f["old_logprobs"].tolist() == [-1.0, -2.0, -1.0, -2.0], "flatten")
    f = flatten_episodes([{**ep, "env_steps": 13}, {**ep, "rows": [7, 8], "env_steps": 52}], reference_length=52)
    _check(f["loss_mask_ratio"].tolist() == [0.25, 0.25, 1.0, 1.0], "trajectory weights per row")


def test_parse_args():
    from train_rlinf_ppo import parse_args
    base = ["--task_id", "2", "--base_policy", "x", "--output_dir", "y"]
    a = parse_args(base + ["--num_envs", "16"])
    _check(a.max_episodes == 800 and a.episodes_per_update == 64 and a.lr == 1e-6 and a.global_batch_size == 256
           and a.micro_batch_size == 64 and a.noise_level == 0.5 and a.chunk_h == 10 and a.denoise_steps == 10,
           "defaults")
    _check(a.eval_seed == 0 and a.milestone_list == [], "eval seed and milestones default")
    b = parse_args(base + ["--num_envs", "16", "--max_episodes", "3200", "--milestones", "800,1600", "--seed", "2"])
    _check(b.milestone_list == [800, 1600] and b.eval_seed == 0, "milestones parsed; eval seed independent of seed")
    for bad in (["--num_envs", "12"], ["--num_envs", "16", "--micro_batch_size", "512"],
                ["--num_envs", "16", "--milestones", "808"], ["--num_envs", "16", "--milestones", "800"],
                ["--num_envs", "16", "--episode_length", "515"]):
        try:
            parse_args(base + bad)
        except SystemExit:
            continue
        raise SystemExit("parse_args accepted %s" % bad)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
