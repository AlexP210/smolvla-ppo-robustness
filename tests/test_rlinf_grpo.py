#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the GRPO recipe: parity with RLinf's own score and advantage functions, the group filter, the
group layout, the recipes against RLinf's YAML files, the actor-only update and argument validation.

Like tests/test_rlinf_ppo.py, the parity checks read RLinf's sources from RLINF_PATH (default ../RLinf) and are
skipped, and say so, when no checkout is found.
"""

import ast
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from rlinf_grpo import episode_scores, group_filter, group_state_ids, grpo_advantages  # noqa: E402
from rlinf_ppo import RECIPES, UpdateConfig, build_adamw, run_update  # noqa: E402
from test_rlinf_ppo import RLINF_PATH, _check, _close  # noqa: E402

CONFIGS = os.path.join(RLINF_PATH, "examples", "embodiment", "config")


def _rlinf_grpo_functions():
    files = {"rlinf/algorithms/advantages.py": ("compute_grpo_advantages",),
             "rlinf/algorithms/utils.py": ("calculate_scores",)}
    if not os.path.isdir(os.path.join(RLINF_PATH, "rlinf")):
        return None
    ns = {"torch": torch}
    for rel, names in files.items():
        tree = ast.parse(open(os.path.join(RLINF_PATH, rel)).read())
        found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
        if set(names) - set(found):
            raise SystemExit("RLinf moved %s out of %s" % (sorted(set(names) - set(found)), rel))
        for node in found.values():
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), rel, "exec"), ns)
    return ns


def test_parity_with_rlinf_scores_and_advantages():
    """Scores from complete episodes and group advantages equal RLinf's on the same episodes laid out on its grid."""
    rl = _rlinf_grpo_functions()
    if rl is None:
        print("skip test_parity_with_rlinf_scores_and_advantages: no RLinf checkout at %s" % RLINF_PATH)
        return
    g = torch.Generator().manual_seed(3)
    group, n_groups, T = 4, 3, 9
    lengths = torch.randint(1, T + 1, (group * n_groups,), generator=g).tolist()
    success = torch.rand(group * n_groups, generator=g) < 0.5
    success[:group] = True  # one group all solved, so its std is zero
    episodes, rewards = [], torch.zeros(T, group * n_groups)
    dones = torch.zeros(T + 1, group * n_groups, dtype=torch.bool)
    for b, L in enumerate(lengths):
        r = [0.0] * L
        if success[b]:
            r[-1] = 1.0
        episodes.append({"rewards": r})
        rewards[:L, b] = torch.tensor(r)
        dones[L:, b] = True
    kw = rl["calculate_scores"](rewards=rewards, dones=dones, batch_size=group * n_groups, n_steps=T,
                                group_size=group)
    scores = episode_scores(episodes)
    _check(_close(scores, kw["rewards"].reshape(-1)), "scores %s vs RLinf %s" % (scores, kw["rewards"]))
    loss_mask = torch.ones(T, group * n_groups)
    adv_ref, _ = rl["compute_grpo_advantages"](rewards=kw["rewards"], loss_mask=loss_mask, group_size=group)
    adv = grpo_advantages(scores, group)
    _check(_close(adv, adv_ref[0], 1e-5), "advantages %s vs RLinf %s" % (adv, adv_ref[0]))
    _check(torch.equal(adv[:group], torch.zeros(group)), "an all-solved group has zero advantage")


def test_group_filter():
    s = torch.tensor([0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float32)
    _check(group_filter(s, 4, 0.1, 0.9).tolist() == [False, True, False, True], "drop all-fail and all-solved")
    s8 = torch.tensor([1] + [0] * 7 + [1] * 7 + [0], dtype=torch.float32)
    _check(group_filter(s8, 8, 0.1, 0.9).tolist() == [True, True], "1/8 and 7/8 pass RLinf's 0.1/0.9 bounds")


def test_group_state_ids():
    _check(group_state_ids(16, 8, 0) == [0] * 8 + [1] * 8, "two groups of eight")
    _check(group_state_ids(16, 8, 3) == [6] * 8 + [7] * 8, "round 3 continues the walk")
    _check(group_state_ids(4, 1, 1) == [4, 5, 6, 7], "group size one")
    try:
        group_state_ids(12, 8, 0)
    except ValueError:
        pass
    else:
        raise SystemExit("group_state_ids accepted 12 workers in groups of 8")


def _scalar(text):
    text = text.split(" #")[0].strip().strip("'\"")
    if text in ("True", "False", "true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _flat_yaml(path):
    """The scalar `key: value` lines of a block-style YAML file, keyed by dotted path. PyYAML is not a declared
    dependency, and RLinf's configuration files only need this much: nested mappings of scalars (list items and
    interpolations are kept as text or skipped)."""
    out, stack = {}, []
    with open(path) as fh:
        for line in fh:
            body = line.split("#")[0].rstrip() if line.lstrip().startswith("#") else line.rstrip()
            if not body.strip() or body.lstrip().startswith("-") or ":" not in body:
                continue
            indent = len(body) - len(body.lstrip())
            key, _, value = body.strip().partition(":")
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if value.strip():
                out[".".join([k for _, k in stack] + [key])] = _scalar(value)
            else:
                stack.append((indent, key))
    return out


def test_recipes_match_rlinf_configs():
    if not os.path.isdir(CONFIGS):
        print("skip test_recipes_match_rlinf_configs: no RLinf checkout at %s" % RLINF_PATH)
        return

    def load(name):
        return _flat_yaml(os.path.join(CONFIGS, name + ".yaml"))

    def view(cfg):
        need = ["env.train.total_num_envs", "env.train.rollout_epoch", "actor.global_batch_size",
                "actor.micro_batch_size", "actor.optim.lr"]
        missing = [k for k in need if k not in cfg]
        _check(not missing, "RLinf configuration lacks %s" % missing)
        out = {"episodes_per_update": cfg["env.train.total_num_envs"] * cfg["env.train.rollout_epoch"],
               "global_batch_size": cfg["actor.global_batch_size"], "micro_batch_size": cfg["actor.micro_batch_size"],
               "lr": cfg["actor.optim.lr"]}
        for k in ("adv_type", "loss_type", "group_size", "update_epoch", "filter_rewards", "rewards_lower_bound",
                  "rewards_upper_bound"):
            if "algorithm." + k in cfg:
                out[k] = cfg["algorithm." + k]
        return out

    for recipe, name in (("ppo_standard", "libero_10_ppo_openpi"), ("grpo_standard", "libero_10_grpo_openpi")):
        ref = view(load(name))
        _check(set(ref) == set(RECIPES[recipe]), "%s keys %s" % (name, sorted(set(ref) ^ set(RECIPES[recipe]))))
        diff = {k: (RECIPES[recipe][k], ref[k]) for k in ref if RECIPES[recipe][k] != ref[k]}
        _check(not diff, "recipe %s differs from %s: %s" % (recipe, name, diff))
    quick = view(load("libero_spatial_ppo_openpi_quickstart"))  # sets only what it changes over algorithm/ppo
    diff = {k: (RECIPES["ppo"][k], quick[k]) for k in quick if RECIPES["ppo"][k] != quick[k]}
    _check(not diff, "recipe ppo differs from the quickstart: %s" % diff)
    small, std = RECIPES["grpo"], RECIPES["grpo_standard"]
    for k in small:
        expected = RECIPES["ppo"][k] if k in ("episodes_per_update", "global_batch_size", "micro_batch_size",
                                             "lr") else std[k]
        _check(small[k] == expected, "grpo %s is %s, expected %s" % (k, small[k], expected))


def test_actor_only_update():
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.mu = torch.nn.Linear(3, 1)
    model.value_head = torch.nn.Linear(3, 1)
    try:
        build_adamw(model, lr=1e-2, value_lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, with_critic=False)
    except RuntimeError:
        pass
    else:
        raise SystemExit("build_adamw accepted a trainable value head without a critic")
    for p in model.value_head.parameters():
        p.requires_grad = False
    opt = build_adamw(model, lr=1e-2, value_lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                      with_critic=False)
    _check(len(opt.param_groups) == 1, "one parameter group without a critic")
    n = 32
    x = torch.randn(n, 3)
    with torch.no_grad():
        mu0 = model.mu(x)[:, 0]
    a = mu0 + torch.randn(n) * 0.5
    adv = torch.where(a > mu0, 1.0, -1.0)

    def logp(rows):
        return -0.5 * ((a[rows] - model.mu(x[rows])[:, 0]) / 0.5) ** 2

    with torch.no_grad():
        old = logp(torch.arange(n))
    vh = [p.detach().clone() for p in model.value_head.parameters()]
    cfg = UpdateConfig(update_epoch=2, global_batch_size=8, micro_batch_size=4, clip_ratio_low=0.2,
                       clip_ratio_high=0.2, value_clip=0.2, huber_delta=10.0, clip_grad=2.0, loss_type="actor")
    m = run_update({"old_logprobs": old, "advantages": adv, "loss_mask_ratio": torch.ones(n)}, cfg, opt,
                   [p for p in model.parameters() if p.requires_grad], lambda rows: (logp(rows), None),
                   torch.Generator().manual_seed(0), slots=n * 2)
    _check(m["optimizer_steps"] == 2 * (2 * n // 8) and "critic/value_loss" not in m, "actor-only steps and metrics")
    with torch.no_grad():
        new = logp(torch.arange(n))
    _check(float(((new - old) * adv).mean()) > 0, "the update raised the likelihood of positive-advantage actions")
    _check(all(torch.equal(b, p) for b, p in zip(vh, model.value_head.parameters())), "value head untouched")


def test_parse_args_recipes():
    from train_rlinf_ppo import parse_args
    base = ["--task_id", "2", "--base_policy", "x", "--output_dir", "y", "--num_envs", "16"]
    a = parse_args(base)
    _check(a.recipe == "ppo" and a.adv_type == "gae" and a.group_size == 1 and a.lr == 1e-6, "ppo by default")
    g = parse_args(base + ["--recipe", "grpo"])
    _check(g.adv_type == "grpo" and g.loss_type == "actor" and g.group_size == 8 and g.update_epoch == 2
           and g.filter_rewards and g.episodes_per_update == 64 and g.global_batch_size == 256 and g.lr == 1e-6,
           "grpo recipe")
    s = parse_args(base + ["--recipe", "grpo_standard", "--max_episodes", "3200", "--milestones", "800"])
    _check(s.episodes_per_update == 512 and s.global_batch_size == 2048 and s.micro_batch_size == 128
           and s.lr == 5e-6, "grpo_standard recipe")
    o = parse_args(base + ["--recipe", "grpo", "--lr", "2e-6", "--filter_rewards", "0"])
    _check(o.lr == 2e-6 and o.filter_rewards is False and o.update_epoch == 2, "flags override the recipe")
    for bad in (["--recipe", "grpo", "--group_size", "3"], ["--group_size", "8"],
                ["--recipe", "grpo", "--group_size", "1"], ["--recipe", "grpo", "--train_states", "0-9"]):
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
