# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Stochastic denoising chains for OGPO, in SmolVLA's time convention.

OGPO (Simchowitz lab, arXiv 2605.03065, `ogpo/agents/modules/pg_helper.py`) writes the flow as x_0 = noise at tau = 0
down to data at tau = 1, with velocity u = data - noise. SmolVLA runs t = 1 (noise) down to t = 0 (data) with velocity
v = noise - data. The map used here is tau = 1 - t and u = -v. Every OGPO step is then

    mean_next = x + (u + (sigma0^2 / 2) * (tau * u - x)) / steps         tapered noise: sigma(tau) = sigma0 * sqrt(1 - tau)
    x_next    ~ Normal(mean_next, sigma(tau)),  clipped to mean +- 3 sigma

The second term in the drift is the score correction that keeps the marginals of the deterministic ODE (their
Theorem 17; for the conditional optimal transport path the score is (tau * u - x) / (1 - tau), and the (1 - tau) cancels
against sigma^2 under the taper). With sigma0 = 0 the step is x - v / steps, the deterministic Euler step SmolVLA itself
takes, which is checked in tests/test_ogpo_flow.py.

Two deliberate departures from the OGPO code, both forced by SmolVLA's action space: the intermediate means are not
clipped to [-1, 1] (SmolVLA's actions are mean-std normalised and unbounded), and the likelihood is taken over the
executed slice [h, act_dim] of the padded chunk only, normalised by (steps * h * act_dim) as OGPO normalises by steps
and action dimension.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch

try:
    from .flow_sde import get_timesteps
except ImportError:
    from flow_sde import get_timesteps

SIGMA0 = 0.05
NOISE_CLIP = 3.0


def step_mean_sigma(x: torch.Tensor, v: torch.Tensor, i: int, steps: int, sigma0: float):
    """Mean and scale of the next state at step i (0-based) for velocity v in SmolVLA's convention."""
    tau = i / steps
    u = -v
    drift = u + 0.5 * sigma0 * sigma0 * (tau * u - x)
    sigma = sigma0 * math.sqrt(max(1.0 - tau, 0.0))
    return x + drift / steps, sigma


def _logpdf(x, mu, sigma: float, h: int, act_dim: int) -> torch.Tensor:
    """Summed Gaussian log density over the executed slice, [B]."""
    sl = (slice(None), slice(0, h), slice(0, act_dim))
    z = (x[sl] - mu[sl]) / sigma
    return (-0.5 * z * z - math.log(sigma) - 0.5 * math.log(2 * math.pi)).sum(dim=(1, 2))


def _velocity(velocity_fn: Callable, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = velocity_fn(x, t)
    v = out[0] if isinstance(out, (tuple, list)) else out
    return v.to(x.dtype)


@torch.no_grad()
def sde_chain(velocity_fn: Callable, noise: torch.Tensor, steps: int, sigma0: float, h: int, act_dim: int,
              generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample chains from the policy defined by `velocity_fn`.

    Returns (actions [B, C, D], chains [B, steps + 1, C, D], logprob [B]) where logprob is normalised by
    steps * h * act_dim. With sigma0 = 0 the chain is the deterministic ODE and logprob is zero.
    """
    ts = get_timesteps(steps, noise.device)
    bsz = noise.shape[0]
    x = noise.to(torch.float32)
    chain = [x]
    lp = torch.zeros(bsz, device=x.device)
    for i in range(steps):
        v = _velocity(velocity_fn, x, ts[i].expand(bsz))
        mean, sigma = step_mean_sigma(x, v, i, steps, sigma0)
        if sigma0 > 0.0 and sigma > 0.0:
            if generator is not None:
                eps = torch.randn(x.shape, generator=generator, device="cpu").to(x.device)
            else:
                eps = torch.randn_like(x)
            eps = eps.clamp(-NOISE_CLIP, NOISE_CLIP)
            x_next = mean + sigma * eps
            lp = lp + _logpdf(x_next, mean, sigma, h, act_dim)
        else:
            x_next = mean
        x = x_next
        chain.append(x)
    return x, torch.stack(chain, dim=1), lp / (steps * h * act_dim)


def chain_logprob(velocity_fn: Callable, chains: torch.Tensor, steps: int, sigma0: float, h: int,
                  act_dim: int) -> torch.Tensor:
    """Re-evaluate stored chains [B, steps + 1, C, D] under the current parameters (with gradients), [B]."""
    ts = get_timesteps(steps, chains.device)
    bsz = chains.shape[0]
    lp = torch.zeros(bsz, device=chains.device)
    for i in range(steps):
        x = chains[:, i]
        v = _velocity(velocity_fn, x, ts[i].expand(bsz))
        mean, sigma = step_mean_sigma(x, v, i, steps, sigma0)
        lp = lp + _logpdf(chains[:, i + 1], mean, sigma, h, act_dim)
    return lp / (steps * h * act_dim)


def batched_chain_logprob(velocity_fn: Callable, chains: torch.Tensor, steps: int, sigma0: float,
                          h: int, act_dim: int) -> torch.Tensor:
    """Score already sampled transitions in one forward pass with time as a batch dimension."""
    batch, _, chunk, dim = chains.shape
    ts = get_timesteps(steps, chains.device)[:steps].repeat_interleave(batch)
    states = chains[:, :-1].transpose(0, 1).reshape(steps * batch, chunk, dim)
    velocity = _velocity(velocity_fn, states, ts).reshape(steps, batch, chunk, dim)
    states = states.reshape(steps, batch, chunk, dim)
    tau = (torch.arange(steps, device=chains.device, dtype=chains.dtype) / steps)[:, None, None, None]
    mean = states + (-velocity + 0.5 * sigma0 * sigma0 * (-tau * velocity - states)) / steps
    sigma = sigma0 * (1 - tau).sqrt()
    residual = (chains[:, 1:, :h, :act_dim].transpose(0, 1) - mean[:, :, :h, :act_dim]) / sigma
    logp = -0.5 * residual.square() - sigma.log() - 0.5 * math.log(2 * math.pi)
    return logp.mean(dim=(0, 2, 3))


def safe_max(adv_km: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Conservative aggregation across the critic ensemble (OGPO+CA, `_safe_max`).

    min over members if all are positive, max over members if all are negative, else 0.
    """
    lo = adv_km.min(dim=dim).values
    hi = adv_km.max(dim=dim).values
    return lo * (lo > 0) + hi * (hi < 0)


def ca_advantages(q_kbg: torch.Tensor) -> torch.Tensor:
    """Conservative group advantages from member values [K, B, G] -> [B, G].

    Per member the baseline is the group mean over the G candidates of the same state; no variance normalisation
    (OGPO reports that it hurts).
    """
    adv = q_kbg - q_kbg.mean(dim=2, keepdim=True)
    return safe_max(adv, dim=0)


def ppo_clip_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, eps: float):
    """Clipped PPO surrogate on the normalised chain log-ratio, and its diagnostics."""
    ratio = torch.exp(logp_new - logp_old)
    clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
    loss = -torch.minimum(ratio * adv, clipped * adv).mean()
    r = ratio.detach()
    stats = {"ratio_mean": float(r.mean()), "ratio_std": float(r.std()),
             "clip_frac": float(((r < 1 - eps) | (r > 1 + eps)).float().mean())}
    return loss, stats
