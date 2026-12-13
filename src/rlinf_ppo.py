# Copyright 2026 the course project authors.
# Portions Copyright 2025 The RLinf Authors.
#
# Ported from RLinf (https://github.com/RLinf/RLinf) at commit 5f0fa979a9da2e75e73cc0f50c112f6ab8528954, licensed
# under the Apache License, Version 2.0:
#   rlinf/algorithms/losses.py       compute_ppo_actor_loss, compute_ppo_critic_loss, compute_ppo_actor_critic_loss
#   rlinf/algorithms/advantages.py   compute_gae_advantages_and_returns
#   rlinf/algorithms/utils.py        huber_loss, safe_normalize, preprocess_loss_inputs (chunk_level branch)
#   rlinf/workers/actor/embodied_fsdp_actor_worker.py   run_training, train_micro_batch, the global batch plan
#   rlinf/hybrid_engines/fsdp/fsdp_model_manager.py     the AdamW parameter groups and gradient clipping
# NOTICE OF MODIFICATION (Apache License 2.0, Section 4(b)): this file has been modified. Only the branches the
# LIBERO PPO recipe uses are kept (chunk_level reward and log probability, actor_critic loss, gae advantages, no
# dual clip, no importance sampling fix, no entropy bonus). GAE runs per episode on complete episodes instead of on
# a [T+1, B] grid with done flags; with RLinf's settings (auto_reset off, termination and truncation both done) the
# two give the same numbers. Distributed reduction and FSDP are removed, since this runs in one process.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""The PPO math of RLinf's LIBERO recipe, for a single process. Importable and testable without a GPU.

This is a second PPO implementation beside `ppo_step.py`, kept separate on purpose: it is the method being
compared, ported as RLinf runs it, so it must not share code paths that would make the two methods drift together.
See docs/RLINF_PPO.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch

# The defaults of RLinf's examples/embodiment/config/libero_spatial_ppo_openpi_quickstart.yaml, the published RLinf
# LIBERO PPO configuration with 64 episodes per update (32 envs x 2 rollout epochs). The algorithm block is the same
# in libero_10_ppo_openpi.yaml; the quickstart differs from it only in batch sizes and actor learning rate.
RLINF_DEFAULTS = {
    "update_epoch": 4,
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.2,
    "value_clip": 0.2,
    "huber_delta": 10.0,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "reward_coef": 1.0,
    "lr": 1.0e-6,
    "value_lr": 1.0e-4,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_eps": 1.0e-8,
    "weight_decay": 0.01,
    "clip_grad": 2.0,
    "global_batch_size": 256,
    "micro_batch_size": 64,
    "noise_level": 0.5,
    "episodes_per_update": 64,
}

# What each recipe sets, over RLINF_DEFAULTS. "ppo" is the quickstart above; "ppo_standard" is
# libero_10_ppo_openpi.yaml (512 episodes = 64 envs x 8 rollout epochs per update). "grpo_standard" is
# libero_10_grpo_openpi.yaml, which differs from the standard PPO file only in the GRPO keys (adv_type grpo, loss_type
# actor, no value head, group_size 8, update_epoch 2, filter_rewards with bounds 0.1 and 0.9). RLinf publishes no
# small GRPO configuration: "grpo" shrinks grpo_standard to 64 episodes per update the way RLinf's quickstart
# shrinks the PPO one (global batch 2048 -> 256, micro batch 128 -> 64, actor lr 5e-6 -> 1e-6).
_SMALL = {"episodes_per_update": 64, "global_batch_size": 256, "micro_batch_size": 64, "lr": 1.0e-6}
_STANDARD = {"episodes_per_update": 512, "global_batch_size": 2048, "micro_batch_size": 128, "lr": 5.0e-6}
_PPO = {"adv_type": "gae", "loss_type": "actor_critic", "group_size": 1, "update_epoch": 4, "filter_rewards": False,
        "rewards_lower_bound": 0.1, "rewards_upper_bound": 0.9}
_GRPO = {"adv_type": "grpo", "loss_type": "actor", "group_size": 8, "update_epoch": 2, "filter_rewards": True,
         "rewards_lower_bound": 0.1, "rewards_upper_bound": 0.9}
RECIPES = {
    "ppo": {**_PPO, **_SMALL},
    "ppo_standard": {**_PPO, **_STANDARD},
    "grpo": {**_GRPO, **_SMALL},
    "grpo_standard": {**_GRPO, **_STANDARD},
}


# losses ----------------------------------------------------------------------------------------------------------

def huber_loss(error: torch.Tensor, delta: float) -> torch.Tensor:
    """RLinf `huber_loss`, elementwise."""
    return torch.where(error.abs() < delta, 0.5 * error ** 2, delta * (error.abs() - 0.5 * delta))


def safe_normalize(array: torch.Tensor) -> torch.Tensor:
    """RLinf `safe_normalize` with every entry valid: (x - mean) / (sample std + 1e-5)."""
    if array.numel() == 0:
        return array
    mean = array.mean()
    std = array.std() if array.numel() > 1 else torch.zeros((), device=array.device, dtype=array.dtype)
    return (array - mean) / (std + 1e-5)


def aggregate_loss(values: torch.Tensor, loss_mask_ratio: Optional[torch.Tensor] = None) -> torch.Tensor:
    """RLinf `_aggregate_loss` over rows that are all valid: `masked_mean`, or with `loss_mask_ratio` (each row's
    trajectory length over the reference length) `masked_mean_ratio`, which weights every row by its reciprocal so
    each trajectory counts the same whatever its length.

    RLinf's mean runs over every slot of the micro batch, the masked ones included; these rows are only the valid
    ones, so `run_update` rescales the mean from rows to slots.
    """
    if loss_mask_ratio is None:
        return values.mean()
    return (values / loss_mask_ratio).mean()


def ppo_actor_loss(logprobs: torch.Tensor, old_logprobs: torch.Tensor, advantages: torch.Tensor,
                   clip_ratio_low: float, clip_ratio_high: float,
                   loss_mask_ratio: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """RLinf `compute_ppo_actor_loss` for chunk_level log probabilities ([B] each), aggregated by `aggregate_loss`.
    The diagnostics are plain means over the rows."""
    for name, t in (("logprobs", logprobs), ("old_logprobs", old_logprobs), ("advantages", advantages)):
        if t.dtype != torch.float32:
            raise TypeError("%s must be float32, got %s" % (name, t.dtype))
    log_ratio = logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    policy_loss1 = -advantages * ratio
    policy_loss2 = -advantages * clipped_ratio
    clip_mask = policy_loss1.detach() < policy_loss2.detach()
    policy_loss = aggregate_loss(torch.max(policy_loss1, policy_loss2), loss_mask_ratio)
    metrics = {
        "actor/policy_loss": float(policy_loss.detach()),
        "actor/ratio": float(ratio.detach().mean()),
        "actor/ratio_abs": float((ratio - 1).abs().detach().mean()),
        "actor/approx_kl": float(-log_ratio.detach().mean()),
        "actor/clip_fraction": float(clip_mask.float().mean()),
    }
    return policy_loss, metrics


def ppo_critic_loss(values: torch.Tensor, returns: torch.Tensor, prev_values: torch.Tensor, value_clip: float,
                    huber_delta: float,
                    loss_mask_ratio: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """RLinf `compute_ppo_critic_loss`: clipped value prediction, Huber, elementwise max, `aggregate_loss`."""
    value_pred_clipped = prev_values + (values - prev_values).clamp(-value_clip, value_clip)
    loss_original = huber_loss(returns - values, huber_delta)
    loss_clipped = huber_loss(returns - value_pred_clipped, huber_delta)
    value_loss = aggregate_loss(torch.max(loss_original, loss_clipped), loss_mask_ratio)
    metrics = {
        "critic/value_loss": float(value_loss.detach()),
        "critic/value_clip_ratio": float(((values - prev_values).detach().abs() > value_clip).float().mean()),
    }
    return value_loss, metrics


def actor_critic_loss(logprobs, old_logprobs, advantages, values, returns, prev_values, *,
                      clip_ratio_low: float, clip_ratio_high: float, value_clip: float,
                      huber_delta: float,
                      loss_mask_ratio: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """RLinf `compute_ppo_actor_critic_loss`: actor loss plus critic loss, unweighted."""
    a_loss, a_m = ppo_actor_loss(logprobs, old_logprobs, advantages, clip_ratio_low, clip_ratio_high,
                                 loss_mask_ratio)
    c_loss, c_m = ppo_critic_loss(values, returns, prev_values, value_clip, huber_delta, loss_mask_ratio)
    return a_loss + c_loss, {**a_m, **c_m}


def chunk_logprob(logprobs: torch.Tensor, chunk_h: int, env_dim: int) -> torch.Tensor:
    """chunk_level log probability: the stochastic step's per-element log density summed over the executed actions.

    `logprobs` is [B, C, D] with C the policy's chunk and D its padded action width; only the first `chunk_h`
    actions (the ones the environment executed) and the first `env_dim` dimensions (the real ones) count, which is
    what RLinf's `action_chunk` / `action_env_dim` crop does before `preprocess_loss_inputs` sums.
    """
    return logprobs[:, :chunk_h, :env_dim].float().flatten(start_dim=1).sum(dim=-1)


# advantages ------------------------------------------------------------------------------------------------------

def gae_episode(rewards: Sequence[float], values: Sequence[float], gamma: float,
                gae_lambda: float) -> Tuple[List[float], List[float]]:
    """GAE over one complete episode, one entry per decision, with no bootstrap after its last decision.

    RLinf marks both termination and truncation as done and runs with auto_reset off, so the value after an
    episode's last decision never enters a target; this is its recursion restricted to one episode.
    """
    n = len(rewards)
    if len(values) != n:
        raise ValueError("rewards and values differ in length: %d and %d" % (n, len(values)))
    adv = [0.0] * n
    gae = 0.0
    for t in reversed(range(n)):
        next_v = float(values[t + 1]) if t + 1 < n else 0.0
        delta = float(rewards[t]) + gamma * next_v - float(values[t])
        gae = delta + gamma * gae_lambda * gae
        adv[t] = gae
    returns = [a + float(v) for a, v in zip(adv, values)]
    return adv, returns


def compute_advantages(episodes: Sequence[dict], gamma: float, gae_lambda: float,
                       normalize: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advantages and returns for every decision of every episode, flattened in episode order.

    Each episode is a dict with `rewards` and `values` lists. Advantages are normalised over the whole batch, as
    RLinf's `normalize_advantages: True` does.
    """
    adv_all: List[float] = []
    ret_all: List[float] = []
    for ep in episodes:
        a, r = gae_episode(ep["rewards"], ep["values"], gamma, gae_lambda)
        adv_all.extend(a)
        ret_all.extend(r)
    adv = torch.tensor(adv_all, dtype=torch.float32)
    ret = torch.tensor(ret_all, dtype=torch.float32)
    if normalize:
        adv = safe_normalize(adv)
    return adv, ret


# batching --------------------------------------------------------------------------------------------------------

def global_batch_plan(rows: int, global_batch_size: int, micro_batch_size: int, generator: torch.Generator,
                      slots: Optional[int] = None) -> List[Tuple[List[torch.Tensor], int]]:
    """RLinf's `_order_training_batch` for one pool, over trajectory slots.

    RLinf trains on every chunk slot of every trajectory: the slots after a trajectory has ended (and, for GRPO,
    those of filtered groups) stay in the batch with a zero loss mask. All slots are shuffled together and split
    into `slots // global_batch_size` global batches (at least one, the remainder spread over them); a masked slot
    adds nothing to the loss but counts in its mean.

    Here the `rows` real rows are slots 0..rows-1 and the other `slots - rows` (default none) are masked. Each
    global batch is returned as the real rows it drew, split into micro batches of at most `micro_batch_size`, with
    the number of slots it drew, which is the loss denominator. A global batch may draw no real rows; RLinf still
    steps the optimiser on its zero gradient.
    """
    slots = int(rows if slots is None else slots)
    if slots < rows:
        raise ValueError("%d slots cannot hold %d rows" % (slots, rows))
    if slots <= 0:
        return []
    n_global = max(1, slots // int(global_batch_size))
    order = torch.randperm(slots, generator=generator)
    plan = []
    for part in torch.tensor_split(order, n_global):
        real = part[part < rows]
        n_micro = math.ceil(real.numel() / int(micro_batch_size))
        plan.append((list(torch.tensor_split(real, n_micro)) if n_micro else [], int(part.numel())))
    return plan


# optimiser -------------------------------------------------------------------------------------------------------

def build_adamw(model: torch.nn.Module, *, lr: float, value_lr: float, betas: Tuple[float, float], eps: float,
                weight_decay: float, with_critic: bool = True) -> torch.optim.Optimizer:
    """RLinf's two AdamW groups: every trainable parameter outside the value head at `lr`, the value head at
    `value_lr`, both with the same betas and weight decay. Without a critic (GRPO) there is one group, and a
    trainable value head is an error."""
    actor, critic = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (critic if "value_head" in name else actor).append(p)
    if not actor or bool(critic) != with_critic:
        raise RuntimeError("expected trainable actor parameters and %s, got %d and %d tensors"
                           % ("critic parameters" if with_critic else "no critic parameters", len(actor), len(critic)))
    groups = [{"params": actor, "lr": lr, "betas": betas, "role": "actor"}]
    if with_critic:
        groups.append({"params": critic, "lr": value_lr, "betas": betas, "role": "critic"})
    return torch.optim.AdamW(groups, eps=eps, weight_decay=weight_decay)


@dataclass
class UpdateConfig:
    update_epoch: int
    global_batch_size: int
    micro_batch_size: int
    clip_ratio_low: float
    clip_ratio_high: float
    value_clip: float
    huber_delta: float
    clip_grad: float
    loss_type: str = "actor_critic"  # RLinf's loss_type: "actor_critic" (PPO) or "actor" (GRPO, no critic)


def run_update(batch: dict, cfg: UpdateConfig, optimizer: torch.optim.Optimizer, params: Sequence[torch.Tensor],
               recompute, generator: torch.Generator,
               on_first_micro_batch=None, slots: Optional[int] = None) -> Dict[str, float]:
    """RLinf's `run_training` over one rollout batch.

    `batch` holds row-aligned CPU tensors `old_logprobs`, `advantages`, and for `loss_type` "actor_critic"
    `returns`, `prev_values` ([N] each), and
    optionally `loss_mask_ratio` ([N], RLinf's per-row trajectory weight, see `aggregate_loss`). `slots` is the
    number of trajectory slots the rows sit in (default N), see `global_batch_plan`.
    `recompute(rows)` returns the current `(logprobs [n], values [n] or None)` for those row indices, with
    gradients.
    Each micro batch's loss is its own mean scaled by its rows' share of the global batch's slots, so the
    accumulated gradient is RLinf's mean over all the global batch's slots; the gradient is clipped to `clip_grad`
    and the optimiser steps once per global batch, or skips the step when the gradient norm is not finite.
    `on_first_micro_batch(metrics)` sees the first micro batch's metrics (used to check the ratio is 1 before
    any step).
    """
    if cfg.loss_type not in ("actor_critic", "actor"):
        raise ValueError("loss_type must be actor_critic or actor, got %r" % cfg.loss_type)
    n_rows = int(batch["old_logprobs"].shape[0])
    weights = batch.get("loss_mask_ratio")
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    grad_norms: List[float] = []
    skipped = 0
    first = True

    def add(m):
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + float(v)
            counts[k] = counts.get(k, 0) + 1

    for _epoch in range(int(cfg.update_epoch)):
        for micro_batches, global_slots in global_batch_plan(n_rows, cfg.global_batch_size, cfg.micro_batch_size,
                                                             generator, slots):
            optimizer.zero_grad(set_to_none=True)
            if not micro_batches:  # RLinf backpropagates a zero loss here and still steps (momentum, weight decay)
                for p in params:
                    p.grad = torch.zeros_like(p)
            for rows in micro_batches:
                logprobs, values = recompute(rows)
                dev = logprobs.device
                lmr = None if weights is None else weights[rows].to(dev).float()
                if cfg.loss_type == "actor":
                    loss, m = ppo_actor_loss(logprobs.float(), batch["old_logprobs"][rows].to(dev).float(),
                                             batch["advantages"][rows].to(dev).float(), cfg.clip_ratio_low,
                                             cfg.clip_ratio_high, lmr)
                else:
                    loss, m = actor_critic_loss(
                        logprobs.float(), batch["old_logprobs"][rows].to(dev).float(),
                        batch["advantages"][rows].to(dev).float(), values.float(),
                        batch["returns"][rows].to(dev).float(), batch["prev_values"][rows].to(dev).float(),
                        clip_ratio_low=cfg.clip_ratio_low, clip_ratio_high=cfg.clip_ratio_high,
                        value_clip=cfg.value_clip, huber_delta=cfg.huber_delta, loss_mask_ratio=lmr)
                if first:
                    first = False
                    if on_first_micro_batch is not None:
                        on_first_micro_batch(m)
                (loss * (int(rows.numel()) / global_slots)).backward()
                m["actor/total_loss"] = float(loss.detach())
                add(m)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(list(params), cfg.clip_grad))
            if math.isfinite(grad_norm):  # RLinf skips the step on a non-finite gradient norm
                grad_norms.append(grad_norm)
                optimizer.step()
            else:
                skipped += 1
    optimizer.zero_grad(set_to_none=True)
    out = {k: sums[k] / counts[k] for k in sums}
    out["actor/grad_norm"] = sum(grad_norms) / len(grad_norms) if grad_norms else float("nan")
    out["optimizer_steps"] = len(grad_norms)
    out["optimizer_steps_skipped"] = skipped
    return out


def iterate_rows(n: int, size: int) -> Iterator[torch.Tensor]:
    """Contiguous row index blocks of at most `size`, for no-grad passes over a batch."""
    for s in range(0, n, size):
        yield torch.arange(s, min(n, s + size))


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> Optional[float]:
    """1 - Var(returns - values) / Var(returns), or None when returns are constant."""
    var = float(returns.float().var()) if returns.numel() > 1 else 0.0
    if var <= 0:
        return None
    return 1.0 - float((returns.float() - values.float()).var()) / var
