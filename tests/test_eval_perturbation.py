#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for perturbed, matched evaluation.

The evaluation loops of `evaluate.evaluate` (run_evaluation.sh / eval_cli.py) and `qc_eval.run_eval`
(ogpo_eval.py) are run against a fake vector environment and a fake policy that record what they are given:
the initial state and reset parameters of every reset, the initial flow noise of every decision, and the
frames the policy sees. No simulator, checkpoint or GPU is needed. Checked:

  * 50 episodes visit all 50 initial states, once each, for every task
  * the initial flow noise of an episode depends on the seed, task, episode and decision only: not on the
    checkpoint, and (with --noise_key task) not on the task's slot or the other tasks in the run
  * the perturbation of an episode is the same across checkpoints and task layouts
  * "upto L" draws severities 1..L, "at L" uses L for every episode, and magnitudes lie in the registry band
  * joint damping reaches the workers before their reset; image perturbations reach the policy's frames
  * without a perturbation nothing is armed and the frames are untouched
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import env_libero  # noqa: E402
import evaluate as evaluate_module  # noqa: E402
import perturbation_spec as ps  # noqa: E402
import qc_eval  # noqa: E402
from eval_perturbation import EvalPerturbation, task_key  # noqa: E402

N_STATES = 50
GREY = 128


def _check(condition, message):
    if not condition:
        raise SystemExit(message)


class FakeVectorEnv:
    """Records every set_attr and every reset; returns constant grey frames."""

    def __init__(self, n_envs):
        self.num_envs = n_envs
        self.attrs = {"reset_params": [None] * n_envs, "init_state_id": [0] * n_envs}
        self.resets = []  # one entry per reset: init states, reset params, seeds
        self.reset_params_writes = 0

    def set_attr(self, name, values):
        values = list(values)
        if name == "reset_params":
            self.reset_params_writes += 1
        self.attrs[name] = values

    def get_attr(self, name):
        return self.attrs.get(name)

    def _raw(self):
        frames = np.full((self.num_envs, 8, 8, 3), GREY, dtype=np.uint8)
        return {"pixels": {"image": frames.copy(), "image2": frames.copy()}}

    def reset(self, seed=None):
        self.resets.append({"init_state_id": list(self.attrs["init_state_id"]),
                            "reset_params": list(self.attrs["reset_params"]), "seed": list(seed)})
        return self._raw(), {}

    def step(self, action):
        n = self.num_envs
        return self._raw(), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool), {}


class FakeModel:
    """Stands in for a checkpoint: records the noise and the frames of every decision."""

    def __init__(self):
        self.training = False
        self.config = SimpleNamespace(noise_method="flow_sde")
        self.lerobot_cfg = SimpleNamespace(num_steps=10, chunk_size=4, max_action_dim=3)
        self.decisions = []  # (noise [B, chunk, dim], per-slot mean of the main camera)

    def eval(self):
        pass

    def train(self):
        pass

    def sample_actions(self, obs, mode, noise):
        self.decisions.append((None if noise is None else noise.clone(),
                               obs["pixels"]["image"].reshape(len(noise), -1).mean(axis=1)))
        return {}


def run_cli_evaluator(tasks, perturbation=None, noise_key="task", episodes=50, decisions=2):
    """One evaluate() call as eval_cli.py makes it. Returns per (task, batch): state, params, noise, frame mean."""
    evaluate_module.adapt_observation = lambda raw, pre, prompts: raw
    evaluate_module.exec_action = lambda model, sampled, post, step=0: np.zeros(7)
    ve, model = FakeVectorEnv(len(tasks)), FakeModel()
    ids = [task_key(s, t) for s, t in tasks] if noise_key == "task" else None
    evaluate_module.evaluate(model, ve, None, None, ["p"] * len(tasks), tasks, episodes_per_task=episodes, seed=0,
                             horizon=decisions, device="cpu", policy_seed=0, episode_ids=ids,
                             perturbation=perturbation)
    out = {}
    for batch, reset in enumerate(ve.resets):
        for slot, (_suite, tid) in enumerate(tasks):
            noise = [model.decisions[batch * decisions + d][0][slot] for d in range(decisions)]
            pixel = model.decisions[batch * decisions][1][slot]
            out[(tid, batch)] = {"state": reset["init_state_id"][slot], "params": reset["reset_params"][slot],
                                 "seed": reset["seed"][slot], "noise": noise, "pixel": float(pixel)}
    return out, ve


def run_ogpo_evaluator(task_id, perturbation=None, episodes=50, n_envs=10, decisions=2):
    """One qc_eval.run_eval call as ogpo_eval.py makes it (base arm). Returns per episode id."""
    env_libero.adapt_observation = lambda raw, pre, prompts: raw
    ve, model = FakeVectorEnv(n_envs), FakeModel()
    seen = []

    def sample_fn(obs, n, h, base_noise, gen):
        seen.append((base_noise.clone(), obs["pixels"]["image"].reshape(n_envs, -1).mean(axis=1)))
        return {"candidates": torch.zeros(n_envs, 1, h, 7)}

    def step_chunk(ve_, model_, res, idx, env_post, chunk_h, frozen=None):
        raw = ve_.step(None)[0]
        z = np.zeros((chunk_h, n_envs), bool)
        return {"success": z, "term": z, "trunc": z, "raw": raw}

    qc_eval.step_chunk = step_chunk
    ids = list(range(episodes))
    recs = qc_eval.run_eval(model, None, ve, None, None, ["p"] * n_envs, mode="base", episode_ids=ids,
                            n_candidates=1, chunk_h=10, horizon=10 * decisions, policy_seed=0, env_seed=0,
                            device="cpu", sample_fn=sample_fn, perturbation=perturbation,
                            task_key=task_key("libero_10", task_id))
    out = {}
    for rnd, reset in enumerate(ve.resets):
        for slot in range(n_envs):
            eid = rnd * n_envs + slot
            if eid >= episodes:
                continue
            out[eid] = {"state": reset["init_state_id"][slot], "params": reset["reset_params"][slot],
                        "noise": [seen[rnd * decisions + d][0][slot] for d in range(decisions)],
                        "pixel": float(seen[rnd * decisions][1][slot])}
    return out, ve, recs


def test_fifty_episodes_visit_all_fifty_states():
    out, _ = run_cli_evaluator([("libero_10", 0), ("libero_10", 2), ("libero_10", 5)])
    for tid in (0, 2, 5):
        states = sorted(out[(tid, b)]["state"] for b in range(50))
        _check(states == list(range(N_STATES)), "eval_cli: task %d did not visit each of the 50 states once" % tid)
    out, _, recs = run_ogpo_evaluator(2)
    _check(sorted(v["state"] for v in out.values()) == list(range(N_STATES)),
           "ogpo_eval: 50 episodes did not visit each of the 50 states once")
    _check(sorted(r["init_state"] for r in recs) == list(range(N_STATES)), "ogpo_eval records disagree on states")
    print("ok test_fifty_episodes_visit_all_fifty_states")


def test_noise_and_resets_match_across_checkpoints_and_layouts():
    # Two "checkpoints" are two runs with different models; the layouts differ in the other tasks and the slot.
    a, _ = run_cli_evaluator([("libero_10", 2), ("libero_10", 5)], episodes=12)
    b, _ = run_cli_evaluator([("libero_10", 5), ("libero_10", 0), ("libero_10", 2)], episodes=12)
    for batch in range(12):
        x, y = a[(2, batch)], b[(2, batch)]
        _check(x["state"] == y["state"] and x["seed"] == y["seed"],
               "task 2 batch %d: initial state or reset seed changed with the layout" % batch)
        _check(all(torch.equal(n, m) for n, m in zip(x["noise"], y["noise"])),
               "task 2 batch %d: initial flow noise changed with the layout under --noise_key task" % batch)
    # With the historical slot key the same task in another slot gets other noise: why task is the default.
    c, _ = run_cli_evaluator([("libero_10", 5), ("libero_10", 0), ("libero_10", 2)], noise_key="slot", episodes=2)
    d, _ = run_cli_evaluator([("libero_10", 2)], noise_key="slot", episodes=2)
    _check(not torch.equal(c[(2, 0)]["noise"][0], d[(2, 0)]["noise"][0]),
           "slot keying was expected to differ between slots")
    # ogpo_eval: same episode, different number of workers
    e, _, _ = run_ogpo_evaluator(2, episodes=20, n_envs=10)
    f, _, _ = run_ogpo_evaluator(2, episodes=20, n_envs=4)
    for eid in range(20):
        _check(e[eid]["state"] == f[eid]["state"] and
               all(torch.equal(n, m) for n, m in zip(e[eid]["noise"], f[eid]["noise"])),
               "ogpo_eval episode %d: state or noise changed with the number of workers" % eid)
    print("ok test_noise_and_resets_match_across_checkpoints_and_layouts")


def test_perturbation_matches_across_layouts_and_evaluators():
    pert = EvalPerturbation("joint_damping", 3, "upto")
    a, _ = run_cli_evaluator([("libero_10", 2), ("libero_10", 5)], perturbation=pert, episodes=20)
    b, _ = run_cli_evaluator([("libero_10", 0), ("libero_10", 2)], perturbation=pert, episodes=20)
    c, _, _ = run_ogpo_evaluator(2, perturbation=pert, episodes=20, n_envs=7)
    for ep in range(20):
        x, y, z = a[(2, ep)]["params"], b[(2, ep)]["params"], c[ep]["params"]
        _check(x is not None and x == y == z,
               "episode %d of task 2: the joint damping draw differs between layouts or evaluators" % ep)
    _check(a[(2, 0)]["params"] != a[(5, 0)]["params"], "two tasks should not share one draw")
    print("ok test_perturbation_matches_across_layouts_and_evaluators")


def test_upto_and_at_severities_and_bands():
    for name in ("brightness", "color_shift", "joint_damping"):
        main = ps.main_param(name)
        for split in ("seen", "unseen"):
            for level in (1, 2, 3):
                for mode in ("upto", "at"):
                    pert = EvalPerturbation(name, level, mode, split)
                    draws = [pert.draw(task_key("libero_10", t), e) for t in (0, 2, 5) for e in range(50)]
                    sev = {d["severity"] for d in draws}
                    if mode == "at":
                        _check(sev == {level}, "%s: at level %d drew %s" % (pert.label, level, sev))
                    else:
                        _check(sev == set(range(1, level + 1)), "%s: upto drew %s" % (pert.label, sev))
                    for d in draws:
                        low, high = ps.band(name, main, split, d["severity"])
                        value = d["params"][main]
                        if name == "brightness":
                            _check(value < 0, "%s: brightness must be darker" % pert.label)
                            value = abs(value)
                        _check(low <= value <= high, "%s: %s=%r outside %r" % (pert.label, main, value, (low, high)))
    # an episode that draws severity s under upto gets the magnitude of that episode at s
    up, tk = EvalPerturbation("color_shift", 3, "upto"), task_key("libero_10", 2)
    for e in range(30):
        d = up.draw(tk, e)
        at = EvalPerturbation("color_shift", d["severity"], "at").draw(tk, e)
        _check(d["params"] == at["params"], "episode %d: upto and at disagree at the same severity" % e)
    print("ok test_upto_and_at_severities_and_bands")


def test_application_and_nominal_path():
    dark = EvalPerturbation("brightness", 3, "at")
    out, ve = run_cli_evaluator([("libero_10", 2)], perturbation=dark, episodes=5)
    _check(all(v["pixel"] < GREY for v in out.values()), "brightness did not reach the policy's frames")
    _check(all(v["params"] is None for v in out.values()), "an image perturbation must not set reset params")
    damp = EvalPerturbation("joint_damping", 2, "at")
    out, ve = run_cli_evaluator([("libero_10", 2)], perturbation=damp, episodes=5)
    _check(all(v["params"]["name"] == "joint_damping" and v["params"]["active"] for v in out.values()),
           "joint damping must be handed to the worker before its reset")
    _check(all(v["pixel"] == GREY for v in out.values()), "joint damping must not touch the frames")
    _check(ve.attrs["reset_params"] == [None], "workers must be returned to nominal resets afterwards")
    out, ve = run_cli_evaluator([("libero_10", 2)], perturbation=None, episodes=5)
    _check(ve.reset_params_writes == 0, "the nominal path must not arm any reset parameters")
    _check(all(v["pixel"] == GREY and v["params"] is None for v in out.values()), "nominal frames were changed")
    out, ve, recs = run_ogpo_evaluator(2, perturbation=None, episodes=10)
    _check(ve.reset_params_writes == 0 and all("perturbation" not in r for r in recs),
           "ogpo_eval nominal path must be unchanged")
    print("ok test_application_and_nominal_path")


def test_suites_cover_the_harness():
    from eval_perturbation import SUITES
    missing = sorted(set(env_libero.TASK_SUITE_MAX_STEPS) - set(SUITES))
    _check(not missing, "eval_perturbation.SUITES lacks %s" % missing)
    print("ok test_suites_cover_the_harness")


def main():
    test_fifty_episodes_visit_all_fifty_states()
    test_noise_and_resets_match_across_checkpoints_and_layouts()
    test_perturbation_matches_across_layouts_and_evaluators()
    test_upto_and_at_severities_and_bands()
    test_application_and_nominal_path()
    test_suites_cover_the_harness()
    print("EVAL_PERTURBATION_PASS")


if __name__ == "__main__":
    main()
