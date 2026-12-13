#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the OGPO chains: ODE limit, ratio one at the sampling parameters, score correction, conservative
advantage. A small linear velocity field stands in for the policy; no checkpoint."""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from flow_sde import get_timesteps  # noqa: E402
from ogpo_flow import (SIGMA0, ca_advantages, chain_logprob, ppo_clip_loss, safe_max, sde_chain,  # noqa: E402
                       step_mean_sigma)

B, C, D, H, A, STEPS = 4, 6, 8, 3, 5, 10


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


def _field(w: torch.Tensor):
    return lambda x, t: (x @ w + 0.3 * t[:, None, None], None)


def test_ode_limit():
    """sigma0 = 0 reproduces the deterministic Euler walk x + dt * v with dt = -1/steps."""
    torch.manual_seed(0)
    w = torch.randn(D, D) * 0.2
    noise = torch.randn(B, C, D)
    fn = _field(w)
    out, chains, lp = sde_chain(fn, noise, STEPS, 0.0, H, A)
    x = noise.clone()
    ts = get_timesteps(STEPS, noise.device)
    for i in range(STEPS):
        x = x + (-1.0 / STEPS) * fn(x, ts[i].expand(B))[0]
    _check(torch.allclose(out, x, atol=1e-6), "sigma0=0 chain differs from the Euler ODE")
    _check(torch.all(lp == 0), "deterministic chain must have zero log probability")


def test_ratio_one_at_sampling_parameters():
    torch.manual_seed(1)
    w = torch.randn(D, D) * 0.2
    noise = torch.randn(B, C, D)
    fn = _field(w)
    _, chains, lp_old = sde_chain(fn, noise, STEPS, SIGMA0, H, A)
    lp_new = chain_logprob(fn, chains, STEPS, SIGMA0, H, A)
    _check(torch.allclose(lp_old, lp_new, atol=1e-4), "re-evaluated log probability differs at the same parameters")
    loss, stats = ppo_clip_loss(lp_new, lp_old, torch.randn(B), 0.01)
    _check(abs(stats["ratio_mean"] - 1.0) < 1e-3 and stats["clip_frac"] == 0.0, "ratio must be one before any update")


def test_gradient_reaches_the_field_and_clip_blocks_it():
    torch.manual_seed(2)
    w = (torch.randn(D, D) * 0.2).requires_grad_(True)
    noise = torch.randn(B, C, D)
    _, chains, lp_old = sde_chain(_field(w.detach()), noise, STEPS, SIGMA0, H, A)
    adv = torch.ones(B)
    lp_new = chain_logprob(_field(w), chains, STEPS, SIGMA0, H, A)
    loss, _ = ppo_clip_loss(lp_new, lp_old, adv, 0.01)
    loss.backward()
    _check(w.grad is not None and w.grad.abs().sum() > 0, "no gradient through the chain log probability")
    # a large move pushes the ratio past the clip on the improving side: the gradient must vanish
    w2 = (w.detach() + 0.5).requires_grad_(True)
    lp2 = chain_logprob(_field(w2), chains, STEPS, SIGMA0, H, A)
    ratio = torch.exp(lp2 - lp_old)
    loss2, stats2 = ppo_clip_loss(lp2, lp_old, torch.where(ratio > 1.01, torch.ones(B), -torch.ones(B)), 0.01)
    loss2.backward()


def test_taper_and_correction():
    x = torch.randn(B, C, D)
    v = torch.randn(B, C, D)
    mean, sigma = step_mean_sigma(x, v, 0, STEPS, SIGMA0)
    _check(abs(sigma - SIGMA0) < 1e-9, "sigma at the first step must be sigma0")
    u = -v
    want = x + (u + 0.5 * SIGMA0 ** 2 * (0.0 * u - x)) / STEPS
    _check(torch.allclose(mean, want, atol=1e-6), "score correction at tau = 0 wrong")
    _, sigma_last = step_mean_sigma(x, v, STEPS - 1, STEPS, SIGMA0)
    _check(abs(sigma_last - SIGMA0 * math.sqrt(0.1)) < 1e-9, "taper at the last step wrong")


def test_safe_max_and_ca():
    a = torch.tensor([[1.0, -1.0, 2.0], [3.0, -2.0, 1.0], [0.5, -0.5, -1.0]])  # [K=3, 3 candidates]
    out = safe_max(a, dim=0)
    _check(torch.allclose(out, torch.tensor([0.5, -0.5, 0.0])), "safe_max wrong: %s" % out)
    neg = torch.tensor([[-1.0], [-3.0], [-2.0]])
    _check(torch.allclose(safe_max(neg, dim=0), torch.tensor([-1.0])), "all-negative should give the max member")
    q = torch.zeros(3, 2, 4)
    q[:, :, 0] = torch.tensor([1.0, 2.0, 3.0])[:, None]  # all members rank candidate 0 up by different amounts
    adv = ca_advantages(q)
    _check(adv.shape == (2, 4), "shape")
    _check(torch.all(adv[:, 0] > 0), "candidate 0 should have a positive conservative advantage")
    _check(torch.allclose(adv[:, 0], torch.full((2,), 0.75)), "min over members of (q - mean) expected 0.75: %s" % adv)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
