# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Best-of-N chunk sampling from a frozen flow matching policy.

One observation batch of B environments is run through the backbone once. The resulting key/value cache is then
repeated N times along the batch dimension, N noises are integrated with the deterministic Euler path, and the
N chunks per environment come back for a critic to rank. Nothing here touches the policy's weights.

Layout of `past_key_values` in the installed LeRobot 0.4.x (`smolvlm_with_expert.py`): a plain dict
`{layer_idx: {"key_states": Tensor[B, L, heads, head_dim], "value_states": Tensor[B, L, heads, head_dim]}}`,
filled once by the prefix pass and only read by the denoising steps. The batch is dimension 0 of every tensor.
`prefix_pad_masks` is `[B, L]`. `prefix_out` from `build_prefix_cache` is the list `[prefix_hidden, None]`
returned by the backbone, with `prefix_hidden` of shape `[B, L, D]`.

Repetition is batch-major: row `b * N + n` is environment `b`, candidate `n`, so the result reshapes to `[B, N]`.
Candidate 0 is the "base draw": its noise can be pinned by the caller, which gives a paired baseline that does
not depend on how many other candidates were drawn.

Importable without a GPU and without LeRobot: the policy is only reached through the object passed in.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    from .flow_sde import sde_sample
except ImportError:
    from flow_sde import sde_sample


def repeat_batch(x: torch.Tensor, n: int) -> torch.Tensor:
    """Repeat each row n times in place: [B, ...] -> [B*n, ...], row b*n+j is a copy of row b."""
    return x.repeat_interleave(n, dim=0)


def repeat_kv_cache(past_key_values, n: int):
    """Repeat every tensor in a cache structure n times along the batch dimension (dimension 0).

    Handles the layout documented above (dict of dicts of tensors) and, to stay robust to a library change, any
    nesting of dicts, lists and tuples of tensors. Non-tensor leaves are passed through unchanged.
    """
    if torch.is_tensor(past_key_values):
        return repeat_batch(past_key_values, n)
    if isinstance(past_key_values, dict):
        return {k: repeat_kv_cache(v, n) for k, v in past_key_values.items()}
    if isinstance(past_key_values, (list, tuple)):
        out = [repeat_kv_cache(v, n) for v in past_key_values]
        return type(past_key_values)(out) if isinstance(past_key_values, list) else tuple(out)
    return past_key_values


def pool_prefix_features(prefix_out, prefix_pad_masks: torch.Tensor) -> torch.Tensor:
    """Mean of the prefix hidden states over valid tokens, in float32. [B, L, D] and [B, L] -> [B, D]."""
    hidden = prefix_out[0] if isinstance(prefix_out, (list, tuple)) else prefix_out
    mask = prefix_pad_masks.to(device=hidden.device, dtype=torch.float32)
    h = hidden.to(torch.float32)
    total = (h * mask[:, :, None]).sum(dim=1)
    count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return total / count


def make_noise(batch: int, n: int, chunk: int, dim: int, device, *,
               base_noise: Optional[torch.Tensor] = None, base_seed: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Initial noise [B, N, chunk, dim]. Candidate 0 is pinned by `base_noise` or by a generator seeded with
    `base_seed`; the remaining candidates come from `generator` (the global stream when it is None).

    Everything is drawn on the CPU so the CUDA stream does not decide the sample.
    """
    if base_noise is not None:
        base = base_noise.detach().to("cpu", torch.float32).reshape(batch, chunk, dim)
    elif base_seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(base_seed))
        base = torch.randn((batch, chunk, dim), generator=g)
    else:
        base = torch.randn((batch, chunk, dim), generator=generator)
    if n > 1:
        others = torch.randn((batch, n - 1, chunk, dim), generator=generator)
        noise = torch.cat([base[:, None], others], dim=1)
    else:
        noise = base[:, None]
    return noise.to(device)


@torch.no_grad()
def sample_candidates(model, env_obs: dict, n_candidates: int, chunk_h: int, *,
                      base_noise: Optional[torch.Tensor] = None, base_seed: Optional[int] = None,
                      generator: Optional[torch.Generator] = None,
                      candidate_chunk: Optional[int] = None, state_dim: int = 8) -> dict:
    """Draw N chunks per environment from the frozen policy.

    Returns a dict with
      candidates   [B, N, h, A] float32, NORMALISED (policy space), first h steps of the cropped chunk; this is
                   what the critic sees
      full_actions [B, N, C, Dmax] the padded chunk as the integrator produced it, for `chosen_sampled`
      features     [B, D] float32 pooled prefix features
      state        [B, state_dim] float32, the policy-normalised state (padding cropped)
    `candidate_chunk` bounds how many candidates are integrated at once, to cap memory.
    """
    n_candidates = int(n_candidates)
    images, img_masks, lang_tokens, lang_masks, state, _ = model.prep_inputs(env_obs)
    bsz = state.shape[0]
    pad_masks, pkv, prefix_out = model.build_prefix_cache(images, img_masks, lang_tokens, lang_masks, state)
    features = pool_prefix_features(prefix_out, pad_masks)

    chunk = int(model.lerobot_cfg.chunk_size)
    dim = int(model.lerobot_cfg.max_action_dim)
    noise = make_noise(bsz, n_candidates, chunk, dim, state.device,
                       base_noise=base_noise, base_seed=base_seed, generator=generator)

    step = int(candidate_chunk) if candidate_chunk else n_candidates
    outs = []
    for s in range(0, n_candidates, step):
        n = min(step, n_candidates - s)
        vfn = model.make_velocity_fn(repeat_batch(pad_masks, n), repeat_kv_cache(pkv, n))
        res = sde_sample(velocity_fn=vfn, noise=noise[:, s:s + n].reshape(bsz * n, chunk, dim),
                         num_steps=int(model.lerobot_cfg.num_steps), noise_method="flow_ode",
                         noise_level=0.0, action_chunk=model.action_chunk,
                         action_env_dim=model.action_env_dim, mode="eval", value_fn=None)
        outs.append(res["actions"].reshape(bsz, n, chunk, dim))
    full = torch.cat(outs, dim=1)
    act_dim = int(model.action_env_dim)
    candidates = full[:, :, :int(chunk_h), :act_dim].to(torch.float32)
    return {"candidates": candidates, "full_actions": full, "features": features,
            "state": state[:, :state_dim].to(torch.float32)}


def chosen_sampled(result: dict, idx: torch.Tensor) -> dict:
    """The `sampled` dict `rollout.exec_action` expects, holding the chosen candidate's full padded chunk."""
    full = result["full_actions"]
    rows = torch.arange(full.shape[0], device=full.device)
    return {"actions": full[rows, idx.to(full.device)]}


def chosen_chunk(result: dict, idx: torch.Tensor) -> torch.Tensor:
    """The chosen normalised chunk [B, h, A], as stored for the critic."""
    c = result["candidates"]
    rows = torch.arange(c.shape[0], device=c.device)
    return c[rows, idx.to(c.device)]


def env_actions(model, result: dict, idx: torch.Tensor, env_post, chunk_h: int):
    """Unnormalise the chosen chunk through the policy's own path: one [B, 7] numpy array per executed step."""
    try:
        from .rollout import exec_action
    except ImportError:
        from rollout import exec_action
    sampled = chosen_sampled(result, idx)
    return [exec_action(model, sampled, env_post, step=k) for k in range(int(chunk_h))]
