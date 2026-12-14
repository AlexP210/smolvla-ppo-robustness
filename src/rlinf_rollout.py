# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Collect complete LIBERO episodes for the RLinf PPO port, and recompute their likelihoods for the update.

RLinf's LIBERO recipe runs with auto_reset off: every environment plays one episode per rollout epoch, and an
environment whose episode ended idles until the others finish. A round here is one such rollout epoch over all
`ve.num_envs` workers. Each decision samples one chunk with the stochastic flow sampler (`flow_sde`: one random
integration step is a Gaussian with `noise_level`), executes its first `chunk_h` actions, and stores what the
update needs: the observation, the sampling chain, the stochastic step's index, the chunk-level log probability
over the executed actions, and the rollout value. The reward is RLinf's relative success reward folded over the
chunk: 1 on the decision during which the task was solved, 0 otherwise.

Importable without the simulator; the environment and LeRobot are reached through the objects passed in.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from .flow_sde import recompute_logprob_value
    from .qc_eval import step_chunk
    from .rlinf_ppo import chunk_logprob
except ImportError:
    from flow_sde import recompute_logprob_value
    from qc_eval import step_chunk
    from rlinf_ppo import chunk_logprob

IMAGE_KEYS = ("main_images", "wrist_images")


# observation storage ---------------------------------------------------------------------------------------------

def _to_uint8_if_exact(x: torch.Tensor):
    """Return (tensor, was_quantised). A [0, 1] image that came from 8-bit pixels is stored as uint8."""
    if not torch.is_tensor(x) or not x.is_floating_point():
        return x, False
    q = torch.round(x.float() * 255.0)
    if q.min() < 0 or q.max() > 255 or not torch.equal(q / 255.0, x.float()):
        return x, False
    return q.to(torch.uint8), True


class ObsStore:
    """Per-row observation storage on the host, images as uint8 when that is lossless."""

    def __init__(self):
        self.rows: List[dict] = []
        self.quantised = {k: None for k in IMAGE_KEYS}

    def add_rows(self, env_obs: dict, which: Sequence[int]) -> List[int]:
        out = []
        cpu = {}
        for k in IMAGE_KEYS:
            v = env_obs[k].detach().to("cpu")
            qv, ok = _to_uint8_if_exact(v)
            if self.quantised[k] is None:
                self.quantised[k] = ok
            elif self.quantised[k] != ok:
                raise RuntimeError("image key %s switched between uint8-exact and not; refusing to mix" % k)
            cpu[k] = qv if ok else v
        states = env_obs["states"].detach().to("cpu")
        tasks = list(env_obs["task_descriptions"])
        for i in which:
            self.rows.append({"main_images": cpu["main_images"][i], "wrist_images": cpu["wrist_images"][i],
                              "states": states[i], "task": tasks[i]})
            out.append(len(self.rows) - 1)
        return out

    def batch(self, idx: Sequence[int], device) -> dict:
        rows = [self.rows[int(i)] for i in idx]
        out = {}
        for k in IMAGE_KEYS:
            t = torch.stack([r[k] for r in rows])
            if self.quantised[k]:
                t = t.float() / 255.0
            out[k] = t.to(device)
        out["states"] = torch.stack([r["states"] for r in rows]).to(device)
        out["task_descriptions"] = [r["task"] for r in rows]
        return out


# collection ------------------------------------------------------------------------------------------------------

@torch.no_grad()
def collect_round(model, ve, env_pre, env_post, prompts, *, chunk_h: int, horizon: int, reset_seeds: Sequence[int],
                  store: ObsStore, device) -> List[dict]:
    """Play one episode in every worker. Returns one dict per worker, in worker order.

    Each episode dict has per-decision lists `rows` (indices into `store`), `chains`, `denoise_inds`, `logprobs`
    (chunk level, [] floats), `values`, `rewards`, plus `success`, `decisions`, `env_steps` and `init_state`.
    """
    try:
        from .env_libero import adapt_observation
    except ImportError:
        from env_libero import adapt_observation
    n = ve.num_envs
    use_cuda = torch.device(device).type == "cuda"
    init_states = [int(s) for s in ve.get_attr("init_state_id")]
    raw, _ = ve.reset(seed=list(reset_seeds))
    eps = [{"rows": [], "chains": [], "denoise_inds": [], "logprobs": [], "values": [], "rewards": [],
            "success": False, "decisions": 0, "env_steps": 0, "init_state": init_states[i] % 50}
           for i in range(n)]
    done = np.zeros(n, dtype=bool)
    n_dec = -(-int(horizon) // int(chunk_h))
    env_dim = int(model.action_env_dim)
    for t in range(n_dec):
        active = np.flatnonzero(~done)
        obs = adapt_observation(raw, env_pre, prompts)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            s = model.sample_actions(obs, mode="train")
        chains = s["chains"].detach().float().cpu()
        dinds = s["denoise_inds"].detach().cpu()
        lp = chunk_logprob(s["prev_logprobs"].detach().float(), chunk_h, env_dim).cpu()
        vals = s["prev_values"].detach().float().reshape(n, -1)[:, 0].cpu()
        rows = store.add_rows(obs, active.tolist())
        for j, i in enumerate(active):
            e = eps[i]
            e["rows"].append(rows[j])
            e["chains"].append(chains[i])
            e["denoise_inds"].append(dinds[i])
            e["logprobs"].append(float(lp[i]))
            e["values"].append(float(vals[i]))
        result = {"full_actions": s["actions"][:, None]}
        idx = torch.zeros(n, dtype=torch.long, device=s["actions"].device)
        out = step_chunk(ve, model, result, idx, env_post, chunk_h, frozen=done)
        solved = out["success"].any(axis=0)
        last = t == n_dec - 1
        for i in active:
            e = eps[i]
            e["rewards"].append(1.0 if solved[i] else 0.0)
            e["decisions"] += 1
            steps_here = chunk_h - int(out["idle_steps"][i]) if out["ended"][i] else chunk_h
            e["env_steps"] += steps_here
            if solved[i]:
                e["success"] = True
            if out["ended"][i] or solved[i] or last:
                done[i] = True
        raw = out["raw"]
        if done.all():
            break
    return eps


def flatten_episodes(episodes: Sequence[dict], reference_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
    """Row-aligned tensors over every decision of every episode, in episode order.

    With `reference_length` (the episode length in env steps) each row also gets `loss_mask_ratio`: its episode's
    env steps, up to and including the step that ended it, over `reference_length`. This is RLinf's
    `loss_mask_sum / reference_length` (`add_loss_weights`, `max_episode_steps` as the reference).
    """
    out = {
        "rows": torch.tensor([r for e in episodes for r in e["rows"]], dtype=torch.long),
        "chains": torch.stack([c for e in episodes for c in e["chains"]]),
        "denoise_inds": torch.stack([d for e in episodes for d in e["denoise_inds"]]),
        "old_logprobs": torch.tensor([x for e in episodes for x in e["logprobs"]], dtype=torch.float32),
        "prev_values": torch.tensor([x for e in episodes for x in e["values"]], dtype=torch.float32),
    }
    if reference_length is not None:
        out["loss_mask_ratio"] = torch.tensor([e["env_steps"] / float(reference_length) for e in episodes
                                               for _ in e["rows"]], dtype=torch.float32)
    return out


# recompute -------------------------------------------------------------------------------------------------------

def make_recompute(model, store: ObsStore, flat: Dict[str, torch.Tensor], *, chunk_h: int, noise_level: float,
                   device, compute_values: bool = True):
    """`recompute(rows)` for `rlinf_ppo.run_update`: current chunk-level log probability and value, with gradients.

    The backbone is frozen, so its prefix pass runs without gradients; the action expert, the action projections
    and the value head are recomputed at the stored stochastic step, as RLinf's openpi `default_forward` does with
    joint_logprob off. Without `compute_values` (GRPO, no critic) the value is None.
    """
    env_dim = int(model.action_env_dim)
    use_cuda = torch.device(device).type == "cuda"

    def recompute(rows: torch.Tensor):
        obs = store.batch(flat["rows"][rows].tolist(), device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            with torch.no_grad():
                images, img_masks, lang_tokens, lang_masks, state, _ = model.prep_inputs(obs)
                pad_masks, pkv, _ = model.build_prefix_cache(images, img_masks, lang_tokens, lang_masks, state)
            logp, values = recompute_logprob_value(
                velocity_fn=model.make_velocity_fn(pad_masks, pkv),
                chains=flat["chains"][rows].to(device), denoise_inds=flat["denoise_inds"][rows].to(device),
                num_steps=int(model.lerobot_cfg.num_steps), noise_method="flow_sde", noise_level=noise_level,
                compute_values=compute_values, value_fn=model.make_value_fn() if compute_values else None)
        lp = chunk_logprob(logp[:, 0].float(), chunk_h, env_dim)
        return lp, (values.float().reshape(len(rows), -1)[:, 0] if compute_values else None)

    return recompute
