# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""GPU-resident replay for chunked best-of-N critic learning.

One row is one decision: the pooled prefix features, the state, the N candidate chunks that were on offer, which
one was executed, the discounted reward summed over the executed chunk, and whether the chunk ended in success.
The same row also carries the NEXT decision's features, state and candidate set, so the TD target never has to run
the policy again. No images are stored.

Termination and truncation are different. `term` is set only for a true success; a chunk that ends because the
episode hit its time limit has `term` 0 and its row holds the features of the final observation as the next
state, so the target bootstraps through it.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

FIELDS = ("feat", "state", "cands", "idx", "rew", "term", "ep_id", "next_feat", "next_state", "next_cands",
          "mc", "has_mc")


def fold_chunk(success: np.ndarray, term: np.ndarray, trunc: np.ndarray, gamma: float):
    """Fold per-step results of one chunk into one decision's reward and flags.

    Inputs are [h, B]: `success` (task solved on this step), `term` and `trunc` (environment episode end flags).
    Steps after an environment's first episode end are ignored (the simulator has already reset it).
    Returns numpy arrays over B: discounted reward sum `rsum` (sum_j gamma^j r_j, j counted from the chunk start),
    `terminal` (a success ended the chunk; the only flag that stops bootstrapping), `ended` (success or time limit
    ended the episode inside the chunk) and `end_step` (index of the ending step, -1 if none).
    """
    success = np.asarray(success, dtype=bool)
    ends = np.asarray(term, dtype=bool) | np.asarray(trunc, dtype=bool) | success
    h = success.shape[0]
    first = np.where(ends.any(axis=0), ends.argmax(axis=0), -1)
    alive = np.ones_like(success, dtype=bool)
    for b in range(success.shape[1]):
        if first[b] >= 0:
            alive[first[b] + 1:, b] = False
    disc = (float(gamma) ** np.arange(h, dtype=np.float64))[:, None]
    rsum = (success & alive).astype(np.float64) * disc
    rsum = rsum.sum(axis=0)
    terminal = (success & alive).any(axis=0)
    return rsum.astype(np.float32), terminal, first >= 0, first.astype(np.int64)


def mc_returns(rewards: np.ndarray, gamma_h: float) -> np.ndarray:
    """Discounted return to go over the decisions of one episode, G_t = r_t + gamma^h G_{t+1}, G_T = 0."""
    out = np.zeros(len(rewards), dtype=np.float32)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = float(rewards[t]) + float(gamma_h) * g
        out[t] = g
    return out


class ReplayBuffer:
    def __init__(self, capacity: int, feature_dim: int, state_dim: int, n_candidates: int, chunk_h: int,
                 act_dim: int = 7, device="cpu", store_dtype: torch.dtype = torch.float16):
        self.capacity, self.feature_dim, self.state_dim = int(capacity), int(feature_dim), int(state_dim)
        self.n_candidates, self.chunk_h, self.act_dim = int(n_candidates), int(chunk_h), int(act_dim)
        self.device = torch.device(device)
        self.store_dtype = store_dtype
        c, d, s, n, h, a = self.capacity, self.feature_dim, self.state_dim, self.n_candidates, self.chunk_h, \
            self.act_dim
        z = lambda *shape, dtype=store_dtype: torch.zeros(shape, dtype=dtype, device=self.device)  # noqa: E731
        self.data: Dict[str, torch.Tensor] = {
            "feat": z(c, d), "state": z(c, s), "cands": z(c, n, h, a),
            "idx": z(c, dtype=torch.int64), "rew": z(c, dtype=torch.float32),
            "term": z(c, dtype=torch.float32), "ep_id": z(c, dtype=torch.int64),
            "next_feat": z(c, d), "next_state": z(c, s), "next_cands": z(c, n, h, a),
            "mc": z(c, dtype=torch.float32), "has_mc": z(c, dtype=torch.bool),
        }
        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, feat, state, cands, idx, rew, term, ep_id, next_feat, next_state, next_cands) -> torch.Tensor:
        """Append B rows. Returns the row indices they were written to."""
        b = int(feat.shape[0])
        if b > self.capacity:
            raise ValueError("batch of %d rows exceeds the buffer capacity %d" % (b, self.capacity))
        rows = (self.ptr + torch.arange(b)) % self.capacity
        rows = rows.to(self.device)
        d, dev = self.data, self.device
        sd = self.store_dtype

        def put(name, value, dtype):
            d[name][rows] = torch.as_tensor(value).to(device=dev, dtype=dtype)

        put("feat", feat, sd); put("state", state, sd); put("cands", cands, sd)  # noqa: E702
        put("idx", idx, torch.int64); put("rew", rew, torch.float32); put("term", term, torch.float32)  # noqa: E702
        put("ep_id", ep_id, torch.int64)
        put("next_feat", next_feat, sd); put("next_state", next_state, sd); put("next_cands", next_cands, sd)  # noqa: E702
        d["mc"][rows] = 0.0
        d["has_mc"][rows] = False
        self.ptr = (self.ptr + b) % self.capacity
        self.size = min(self.capacity, self.size + b)
        return rows

    def set_mc(self, rows: torch.Tensor, ep_id: int, values) -> None:
        """Record Monte Carlo returns for rows of one finished episode. Rows already overwritten by the ring are
        skipped (their episode id no longer matches)."""
        rows = rows.to(self.device)
        keep = self.data["ep_id"][rows] == int(ep_id)
        vals = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        self.data["mc"][rows[keep]] = vals[keep]
        self.data["has_mc"][rows[keep]] = True

    def sample(self, batch_size: int, generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty buffer")
        ids = torch.randint(0, self.size, (int(batch_size),), generator=generator,
                            device="cpu").to(self.device)
        return self.gather(ids)

    def gather(self, ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in self.data.items():
            x = v[ids]
            out[k] = x.to(torch.float32) if x.is_floating_point() else x
        return out

    # persistence ----------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        n = self.size
        return {"meta": {"capacity": self.capacity, "feature_dim": self.feature_dim,
                         "state_dim": self.state_dim, "n_candidates": self.n_candidates,
                         "chunk_h": self.chunk_h, "act_dim": self.act_dim, "ptr": self.ptr, "size": n},
                "data": {k: v[:n].detach().cpu() for k, v in self.data.items()}}

    def load_state_dict(self, sd: dict) -> None:
        meta = sd["meta"]
        for key in ("feature_dim", "state_dim", "n_candidates", "chunk_h", "act_dim"):
            if int(meta[key]) != getattr(self, key):
                raise ValueError("buffer checkpoint %s=%s does not match this run (%s)"
                                 % (key, meta[key], getattr(self, key)))
        n = min(int(meta["size"]), self.capacity)
        for k, v in sd["data"].items():
            self.data[k][:n] = v[:n].to(device=self.device, dtype=self.data[k].dtype)
        self.size = n
        same = int(meta["capacity"]) == self.capacity
        self.ptr = int(meta["ptr"]) if same else n % self.capacity

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
