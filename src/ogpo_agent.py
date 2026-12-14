# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""OGPO+CA pieces for SmolVLA: the expert EMA, the critic, candidate sampling and the actor update.

Method: Simchowitz lab, "OGPO: Sample Efficient Full-Finetuning of Generative Control Policies" (arXiv 2605.03065),
public code simchowitzlabpublic/OGPO_public (`ogpo/agents/ogpo.py`). Only the parts the SmolVLA runs need are here.

* Acting: N candidate chunks per state from the EMA expert with the SDE chain; the target critic picks the argmax of
  the minimum over two randomly drawn ensemble members (`sample_actions_BON` with `subsample_bon`).
* Critic: ensemble of MLPs on [pooled frozen-VLM prefix features, state, executed chunk]; h-step TD whose bootstrap is
  the mean, over the ensemble and over the N candidates stored with the next state, of the target critic
  (`q_variance_reduction` with mean reduction); the optimiser steps on a replay batch and then on a success-buffer
  batch; learning rate is a repeating warmup-cosine schedule (`create_lr_schedule`).
* Actor: per update B buffer states, G chains each from the EMA expert, per-member group advantages from the target
  critic aggregated by the conservative rule (OGPO+CA), clipped PPO on the chain likelihood against the EMA expert,
  plus flow-matching behaviour cloning on executed chunks of successful episodes (the success buffer, OGPO+).
* Only the action expert (`lm_expert`) is trained, at full rank. The VLM, the action projections and the state
  projection are frozen, so the prefix cache a state needs never depends on the weights being trained.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

try:
    from .ogpo_flow import batched_chain_logprob, ca_advantages, chain_logprob, ppo_clip_loss, sde_chain
    from .qc_critic import QCritic
    from .qc_sampler import make_noise, pool_prefix_features, repeat_batch, repeat_kv_cache
except ImportError:
    from ogpo_flow import batched_chain_logprob, ca_advantages, chain_logprob, ppo_clip_loss, sde_chain
    from qc_critic import QCritic
    from qc_sampler import make_noise, pool_prefix_features, repeat_batch, repeat_kv_cache


# ---------------------------------------------------------------------------------------------------------------
# the trained surface and its EMA

def sdpa_attention(attention_mask, batch_size, head_dim, query, key, value):
    """Match SmolVLA's attention mask and output layout with PyTorch SDPA."""
    groups = query.shape[2] // key.shape[2]
    q = query.transpose(1, 2)
    k = key.transpose(1, 2).repeat_interleave(groups, dim=1).to(q.dtype)
    v = value.transpose(1, 2).repeat_interleave(groups, dim=1).to(q.dtype)
    mask = attention_mask[:, None, :, :]
    if q.is_cuda and mask.stride(-2) % 8:
        # Keep row alignment for the memory-efficient CUDA kernel.
        aligned = nn.functional.pad(mask, (0, (-mask.shape[-1]) % 8))
        mask = aligned[..., :mask.shape[-1]]
    result = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    # Eager attention assigns uniform weight to a fully masked query.
    result = torch.where(mask.any(dim=-1, keepdim=True), result, v.mean(dim=-2, keepdim=True))
    return result.transpose(1, 2).reshape(batch_size, -1, query.shape[2] * head_dim).to(value.dtype)


def enable_sdpa(model):
    """Use fused attention for this policy instance."""
    model.flow_model.vlm_with_expert.get_attention_interface = lambda: sdpa_attention


def expert_params(model) -> List[torch.nn.Parameter]:
    """The action expert's parameters, made trainable. Everything else in the policy stays frozen."""
    params = [p for n, p in model.named_parameters() if "lm_expert" in n]
    if not params:
        raise RuntimeError("no parameter name contains 'lm_expert': the action expert was not found")
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        # The pretrained expert is stored in bfloat16. Adam steps of about 4.5e-5 are below its resolution for weights of
        # order 0.05, so training them in place would round most updates to zero: keep float32 master weights (the
        # values start identical, and autocast still runs the matmuls in bfloat16 as before).
        p.data = p.data.to(torch.float32)
        p.requires_grad_(True)
    return params


class ExpertEMA:
    """EMA copy of the expert, swappable into the live model (OGPO's `target_actor`)."""

    def __init__(self, params: Sequence[torch.nn.Parameter], tau: float):
        self.params = list(params)
        self.tau = float(tau)
        self.ema = [p.detach().clone() for p in self.params]
        self._tmp = [torch.empty_like(p) for p in self.params]

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_mul_(self.ema, 1.0 - self.tau)
        torch._foreach_add_(self.ema, [p.detach() for p in self.params], alpha=self.tau)

    @contextlib.contextmanager
    def swapped(self):
        """Run the block with the EMA weights in the live model; the live weights come back afterwards."""
        with torch.no_grad():
            torch._foreach_copy_(self._tmp, [p.detach() for p in self.params])
            torch._foreach_copy_([p.data for p in self.params], self.ema)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_([p.data for p in self.params], self._tmp)

    @torch.no_grad()
    def load_into_live(self) -> None:
        """Permanently put the EMA weights into the live model (evaluation)."""
        torch._foreach_copy_([p.data for p in self.params], self.ema)

    def state_dict(self) -> dict:
        return {"live": [p.detach().cpu() for p in self.params], "ema": [e.cpu() for e in self.ema]}

    def load_state_dict(self, sd: dict) -> None:
        with torch.no_grad():
            for p, v in zip(self.params, sd["live"]):
                p.data.copy_(v.to(p.device, p.dtype))
            for e, v in zip(self.ema, sd["ema"]):
                e.copy_(v.to(e.device, e.dtype))


def cosine_restart_lr(step: int, base: float, warmup: int, period: int, end: float) -> float:
    """OGPO's `create_lr_schedule('cosine')`: optax warmup_cosine_decay_schedule(init=end, peak=base, warmup,
    decay_steps=period, end), repeated with period `period`."""
    c = step % period
    if c < warmup:
        return end + (base - end) * c / max(1, warmup)
    frac = (c - warmup) / max(1, period - warmup)
    return end + (base - end) * 0.5 * (1.0 + math.cos(math.pi * frac))


# ---------------------------------------------------------------------------------------------------------------
# critic

class OgpoCritic(QCritic):
    def __init__(self, feature_dim: int, state_dim: int, chunk_h: int, act_dim: int = 7, k: int = 10,
                 hidden: int = 512, layers: int = 5, lr: float = 4.5e-5, gamma: float = 0.99, tau: float = 0.05,
                 weight_decay: float = 1e-5, warmup: int = 500, period: int = 5000, end_lr: float = 1e-8,
                 grad_clip: float = 1000.0, device="cpu", **_ignored):
        super().__init__(feature_dim, state_dim, chunk_h, act_dim=act_dim, k=k, hidden=hidden, layers=layers, lr=lr,
                         gamma=gamma, tau=tau, grad_clip=grad_clip, device=device)
        self.opt = torch.optim.AdamW(self.online.parameters(), lr=lr, weight_decay=weight_decay)
        self.base_lr, self.warmup, self.period, self.end_lr = float(lr), int(warmup), int(period), float(end_lr)
        self.steps = 0

    @torch.no_grad()
    def td_target(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        nf, ns, nc = batch["next_feat"], batch["next_state"], batch["next_cands"]
        q_next = self.q_cands(nf, ns, nc, target=True).mean(dim=(0, 2))      # mean over members and candidates
        rew, term = batch["rew"].to(self.device), batch["term"].to(self.device)
        return rew + (self.gamma ** self.chunk_h) * (1.0 - term) * q_next

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        lr = cosine_restart_lr(self.steps, self.base_lr, self.warmup, self.period, self.end_lr)
        for g in self.opt.param_groups:
            g["lr"] = lr
        out = super().update(batch)
        self.steps += 1
        out["critic_lr"] = lr
        return out

    @torch.no_grad()
    def select_bon(self, feat, state, cands, generator: Optional[torch.Generator] = None):
        """argmax over candidates of the min of two randomly drawn members of the target critic."""
        q = self.q_cands(feat, state, cands, target=True)                       # [K, B, N]
        k, b, n = q.shape
        idx = torch.randint(0, k, (2, b, n), generator=generator, device="cpu").to(q.device)
        score = torch.take_along_dim(q, idx, dim=0).min(dim=0).values             # [B, N]
        pick = score.argmax(dim=1)
        info = {"q_spread": float(score.std(dim=1).mean()), "ens_std": float(q.std(0).mean()),
                "q_best": float(score.max(dim=1).values.mean()),
                "q_gain": float((score.max(dim=1).values - score[:, 0]).mean()), "q_mean": float(score.mean())}
        return pick, info

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["steps"] = self.steps
        sd["sched"] = dict(base_lr=self.base_lr, warmup=self.warmup, period=self.period, end_lr=self.end_lr)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        super().load_state_dict(sd)
        self.steps = int(sd.get("steps", 0))


# ---------------------------------------------------------------------------------------------------------------
# sampling

def slice_kv_cache(cache, b):
    """Slice the batch dimension of every tensor in a prefix cache."""
    if torch.is_tensor(cache):
        return cache[b] if isinstance(b, slice) else cache[b:b + 1]
    if isinstance(cache, dict):
        return {k: slice_kv_cache(v, b) for k, v in cache.items()}
    if isinstance(cache, (list, tuple)):
        out = [slice_kv_cache(v, b) for v in cache]
        return out if isinstance(cache, list) else tuple(out)
    return cache


@torch.no_grad()
def sample_candidates_ogpo(model, ema: Optional[ExpertEMA], env_obs: dict, n_candidates: int, chunk_h: int, *,
                           sigma0: float, base_noise: Optional[torch.Tensor] = None,
                           generator: Optional[torch.Generator] = None, state_dim: int = 8) -> dict:
    """N chains per environment from the EMA expert (live weights when `ema` is None). Same keys as
    `qc_sampler.sample_candidates`, so `step_chunk` and the buffers take it unchanged."""
    images, img_masks, lang_tokens, lang_masks, state, _ = model.prep_inputs(env_obs)
    bsz = state.shape[0]
    pad, pkv, prefix_out = model.build_prefix_cache(images, img_masks, lang_tokens, lang_masks, state)
    features = pool_prefix_features(prefix_out, pad)
    chunk, dim = int(model.lerobot_cfg.chunk_size), int(model.lerobot_cfg.max_action_dim)
    n = int(n_candidates)
    noise = make_noise(bsz, n, chunk, dim, state.device, base_noise=base_noise, generator=generator)
    vfn = model.make_velocity_fn(repeat_batch(pad, n), repeat_kv_cache(pkv, n))
    ctx = ema.swapped() if ema is not None else contextlib.nullcontext()
    with ctx:
        actions, _, _ = sde_chain(vfn, noise.reshape(bsz * n, chunk, dim), int(model.lerobot_cfg.num_steps), sigma0,
                                  chunk_h, int(model.action_env_dim), generator=generator)
    full = actions.reshape(bsz, n, chunk, dim)
    candidates = full[:, :, :int(chunk_h), :int(model.action_env_dim)].to(torch.float32)
    return {"candidates": candidates, "full_actions": full, "features": features,
            "state": state[:, :state_dim].to(torch.float32)}


# ---------------------------------------------------------------------------------------------------------------
# actor update

def bc_flow_loss(model, pad, pkv, full_chunk: torch.Tensor, h: int, act_dim: int) -> torch.Tensor:
    """Flow-matching loss on executed chunks: x_t = t * noise + (1 - t) * a, target noise - a, SmolVLA's own time
    distribution; graded on the executed slice [h, act_dim] only."""
    m = model.flow_model
    dev = full_chunk.device
    t = m.sample_time(full_chunk.shape[0], dev)
    noise = m.sample_noise(tuple(full_chunk.shape), dev)
    tt = t[:, None, None]
    x_t = tt * noise + (1.0 - tt) * full_chunk
    v = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x_t, timestep=t).to(torch.float32)
    err = (noise - full_chunk - v)[:, :h, :act_dim]
    return (err * err).mean()


def actor_update(model, ema: ExpertEMA, opt: torch.optim.Optimizer, critic: OgpoCritic, rows: Dict[str, torch.Tensor],
                 prefix: Dict[str, object], *, steps: int, sigma0: float, h: int, act_dim: int, group: int,
                 clip_eps: float, lr: float, grad_clip: float, bc: Optional[dict] = None, bc_coeff: float = 1.0,
                 generator: Optional[torch.Generator] = None, use_cuda: bool = True, microbatch: int = 0, batch_timesteps: bool = False) -> Dict[str, float]:
    """One OGPO+CA actor step on B states.

    `rows` holds the critic-side fields of the sampled buffer rows (feat, state); `prefix` the frozen-VLM prefix of
    the same B states: {"pad": [B, L], "pkv": cache}. `bc` optionally holds the same for a batch of successful rows
    plus their executed chunks: {"pad", "pkv", "chunk"}.
    """
    pad, pkv = prefix["pad"], prefix["pkv"]
    bsz = pad.shape[0]
    chunk, dim = int(model.lerobot_cfg.chunk_size), int(model.lerobot_cfg.max_action_dim)
    dev = pad.device
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda)

    actions, chains, lp_old = [], [], []
    with torch.no_grad(), ema.swapped():
        for b in range(bsz):
            vfn = model.make_velocity_fn(repeat_batch(pad[b:b + 1], group),
                                         repeat_kv_cache(slice_kv_cache(pkv, b), group))
            noise = make_noise(1, group, chunk, dim, dev, generator=generator).reshape(group, chunk, dim)
            with torch.autocast(**amp):
                a, c, lp = sde_chain(vfn, noise, steps, sigma0, h, act_dim, generator=generator)
            actions.append(a); chains.append(c); lp_old.append(lp)  # noqa: E702
    actions = torch.stack(actions)                    # [B, G, C, D]
    chains = torch.stack(chains)                      # [B, G, steps+1, C, D]
    lp_old = torch.stack(lp_old)                      # [B, G]

    with torch.no_grad():
        cand = actions[:, :, :h, :act_dim].to(torch.float32)
        q = critic.q_cands(rows["feat"], rows["state"], cand, target=True)   # [K, B, G]
        adv = ca_advantages(q)                                               # [B, G]

    opt.zero_grad(set_to_none=True)
    stats = {"ratio_mean": 0.0, "clip_frac": 0.0}
    pg_total = 0.0
    width = microbatch or group
    for b in range(bsz):
        for start in range(0, group, width):
            stop = min(start + width, group)
            size = stop - start
            copies = size * steps if batch_timesteps else size
            mask = repeat_batch(pad[b:b + 1], copies)
            cache = repeat_kv_cache(slice_kv_cache(pkv, b), copies)
            vfn = model.make_velocity_fn(mask, cache)
            sl = slice(start, stop)
            with torch.autocast(**amp):
                score_chain = batched_chain_logprob if batch_timesteps else chain_logprob
                lp_new = score_chain(vfn, chains[b, sl], steps, sigma0, h, act_dim)
            loss, st = ppo_clip_loss(lp_new, lp_old[b, sl], adv[b, sl], clip_eps)
            weight = size / (bsz * group)
            (loss * weight).backward()
            pg_total += float(loss.detach()) * weight
            for key in stats:
                stats[key] += st[key] * weight

    bc_val = 0.0
    if bc is not None and bc_coeff > 0:
        count = len(bc["chunk"])
        width = microbatch or count
        for start in range(0, count, width):
            end = min(start + width, count)
            sl = slice(start, end)
            with torch.autocast(**amp):
                bl = bc_flow_loss(model, bc["pad"][sl], slice_kv_cache(bc["pkv"], sl),
                                  bc["chunk"][sl], h, act_dim)
            weight = (end - start) / count
            (bc_coeff * weight * bl).backward()
            bc_val += float(bl.detach()) * weight

    gnorm = float(nn.utils.clip_grad_norm_(ema.params, grad_clip))
    for g in opt.param_groups:
        g["lr"] = lr
    opt.step()
    ema.update()
    return {"pg_loss": pg_total, "bc_loss": bc_val, "actor_lr": lr, "actor_grad_norm": gnorm,
            "adv_abs": float(adv.abs().mean()), "adv_zero_frac": float((adv == 0).float().mean()),
            "q_group_std": float(q.mean(0).std(dim=1).mean()), "ens_std_group": float(q.std(0).mean()), **stats}
