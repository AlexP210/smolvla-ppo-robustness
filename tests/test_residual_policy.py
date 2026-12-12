#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the residual policy (src/residual_policy.py) and its path through the shared PPO update.

None of these load the pretrained policy. The pretrained chunk is replaced by fixed tensors, which is enough to
check what the residual adds: that a zero-initialised residual leaves the base chunk bit identical in evaluation,
that the stored and recomputed densities agree (so the first update's ratio is one), that the density is the
Gaussian one, and that the shared update moves the residual and the critic and nothing else.
"""

import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ppo_step import ppo_step_stored  # noqa: E402
from residual_policy import ResidualHead, SmolVLAResidualPolicy  # noqa: E402
from value_head import ValueHead  # noqa: E402

STEPS, ACT, STATE, FEAT, CHUNK, PAD = 5, 7, 8, 16, 50, 32
IN_DIM = STEPS * ACT + STATE + FEAT


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


class _Fake(SmolVLAResidualPolicy):
    """The residual policy with the pretrained chunk replaced by fixed tensors; no checkpoint is loaded."""

    def __init__(self, scale=0.2, init_std=0.1, min_std=0.02):
        nn.Module.__init__(self)
        self.residual_steps, self.action_env_dim, self.feature_dim = STEPS, ACT, FEAT
        self.residual_input_dim = IN_DIM
        self.residual_head = ResidualHead(IN_DIM, STEPS, ACT, scale=scale, init_std=init_std, min_std=min_std,
                                          hidden=32)
        self.value_head = ValueHead(input_dim=IN_DIM)
        self.lerobot_cfg = type("cfg", (), {"num_steps": 10})()
        g = torch.Generator().manual_seed(0)
        self._base = (torch.randn(4, CHUNK, PAD, generator=g), torch.randn(4, FEAT, generator=g),
                      torch.randn(4, PAD, generator=g))

    def base_chunk(self, env_obs, noise=None):
        return tuple(t.clone() for t in self._base)


def test_zero_init_is_the_base_policy() -> None:
    model = _Fake()
    base_actions = model._base[0]
    out = model.sample_actions({}, mode="eval")
    _check(torch.equal(out["actions"], base_actions),
           "a zero-initialised residual must leave the base chunk bit identical in evaluation")
    train = model.sample_actions({}, mode="train")
    moved = (train["actions"] - base_actions)[:, :STEPS, :ACT]
    _check(moved.abs().max() > 0, "training mode must explore")
    _check(torch.equal(train["actions"][:, STEPS:], base_actions[:, STEPS:])
           and torch.equal(train["actions"][:, :, ACT:], base_actions[:, :, ACT:]),
           "only the executed steps and the real action dimensions may be corrected")


def test_stored_and_recomputed_density_agree() -> None:
    torch.manual_seed(1)
    model = _Fake()
    # A non-zero readout, so the check is not of a mean that is zero by construction.
    nn.init.normal_(model.residual_head.net[-1].weight, std=0.1)
    out = model.sample_actions({}, mode="train")
    new_logp, values = model.recompute_logprob_value({}, out["chains"], out["denoise_inds"])
    _check(new_logp.shape == (4, 1, STEPS, ACT), "recomputed log probabilities must have the flow surface's shape")
    _check(values.shape == (4, 1), "values must be (batch, 1)")
    _check(torch.allclose(new_logp[:, 0], out["prev_logprobs"], atol=0, rtol=0),
           "the recomputed density of the stored delta must equal the stored one exactly")
    _check(torch.allclose(values[:, 0], out["prev_values"][:, 0]), "the critic must read the same input twice")


def test_density_is_gaussian() -> None:
    mu, std = torch.randn(3, STEPS, ACT), torch.rand(3, STEPS, ACT) + 0.05
    delta = mu + std * torch.randn_like(mu)
    ours = ResidualHead.log_prob(delta, mu, std)
    ref = torch.distributions.Normal(mu, std).log_prob(delta)
    _check(torch.allclose(ours, ref, atol=1e-5), "the residual density must be the Gaussian log density")


def test_bound_and_floor() -> None:
    head = ResidualHead(IN_DIM, STEPS, ACT, scale=0.2, init_std=0.1, min_std=0.05, hidden=32)
    nn.init.normal_(head.net[-1].weight, std=100.0)
    with torch.no_grad():
        head.log_std.fill_(math.log(1e-4))
    mu, std = head.dist(torch.randn(8, IN_DIM) * 10)
    _check(mu.abs().max() <= 0.2 + 1e-6, "the mean correction must stay inside the bound")
    _check(torch.allclose(std, torch.full_like(std, 0.05)), "the std must not fall below its floor")
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        mu_ac, _ = head.dist(torch.randn(2, IN_DIM))
    _check(mu_ac.dtype == torch.float32, "the residual must compute in float32 under autocast")


def test_shared_update_moves_only_the_residual_and_critic() -> None:
    torch.manual_seed(2)
    model = _Fake()
    out = model.sample_actions({}, mode="train")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    actor = [p for n, p in model.named_parameters() if "value_head" not in n]
    critic = [p for n, p in model.named_parameters() if "value_head" in n]
    optimizer = torch.optim.Adam([{"params": actor, "lr": 1e-2}, {"params": critic, "lr": 1e-2}])
    stats = ppo_step_stored(
        model, {}, chains=out["chains"], denoise_inds=out["denoise_inds"], prev_logp=out["prev_logprobs"],
        noise_level=0.1, optimizer=optimizer, advantages=torch.tensor([1.0, -1.0, 0.5, -0.5]),
        returns=torch.tensor([1.0, 0.0, 0.5, 0.0]), n_action_steps=STEPS)
    _check(abs(stats["ratio_mean"] - 1.0) < 1e-6, "the first update's ratio must be one, got %r" % stats["ratio_mean"])
    _check(not stats["step_skipped"] and stats["loss_finite"], "the update must apply")
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    _check("residual_head.net.5.weight" in moved, "the residual readout must move on the first update")
    _check("residual_head.log_std" in moved, "the exploration std must be trainable")
    _check(any(n.startswith("value_head") for n in moved), "the critic must move")
    _check(all(n.startswith(("residual_head", "value_head")) for n in moved), "nothing else may move")


def main() -> None:
    test_zero_init_is_the_base_policy()
    test_stored_and_recomputed_density_agree()
    test_density_is_gaussian()
    test_bound_and_floor()
    test_shared_update_moves_only_the_residual_and_critic()
    print("RESIDUAL_POLICY_PASS")


if __name__ == "__main__":
    main()
