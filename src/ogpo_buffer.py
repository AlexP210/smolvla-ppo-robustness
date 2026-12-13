# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Replay storage for OGPO on SmolVLA.

The critic side is the same ring as QC (`qc_buffer.ReplayBuffer`: pooled prefix features, state, the N candidate chunks
on offer, the chosen index, the h-step reward, and the next state's features and candidates). The actor side needs
what the critic does not: the raw observation of each stored decision, so the frozen VLM prefix can be rebuilt when the
actor is updated, and the executed padded chunk for the success-buffer cloning loss.

Both live in one ring with the same row index. Raw observations are the large part (two 256x256 RGB frames, about
0.4 MB a decision), so they sit in memory-mapped files in the run directory rather than in RAM: a restart after an
out-of-memory kill reattaches them and the actor keeps its history.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    from .qc_buffer import ReplayBuffer
except ImportError:
    from qc_buffer import ReplayBuffer


def flatten_raw(raw, prefix: str = "") -> Dict[str, np.ndarray]:
    """Nested dict of [B, ...] arrays -> {'a/b': array}."""
    if isinstance(raw, dict):
        out: Dict[str, np.ndarray] = {}
        for k, v in raw.items():
            out.update(flatten_raw(v, prefix + str(k) + "/"))
        return out
    return {prefix[:-1]: np.asarray(raw)}


def unflatten_raw(leaves: Dict[str, np.ndarray]) -> dict:
    out: dict = {}
    for key, v in leaves.items():
        parts = key.split("/")
        d = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


class ObsRing:
    """Memory-mapped ring of raw observations, one row per stored decision."""

    def __init__(self, directory: str, capacity: int, example_leaves: Dict[str, np.ndarray], resume: bool):
        self.dir, self.capacity = directory, int(capacity)
        os.makedirs(directory, exist_ok=True)
        self.arrays: Dict[str, np.ndarray] = {}
        for key, ex in example_leaves.items():
            path = os.path.join(directory, key.replace("/", "__") + ".npy")
            shape = (self.capacity,) + tuple(ex.shape[1:])
            if resume and os.path.exists(path):
                arr = np.lib.format.open_memmap(path, mode="r+")
                if arr.shape != shape or arr.dtype != ex.dtype:
                    raise ValueError("observation ring %s has shape %s dtype %s, expected %s %s"
                                     % (path, arr.shape, arr.dtype, shape, ex.dtype))
            else:
                arr = np.lib.format.open_memmap(path, mode="w+", dtype=ex.dtype, shape=shape)
            self.arrays[key] = arr

    def put(self, rows: torch.Tensor, leaves: Dict[str, np.ndarray]) -> None:
        r = rows.cpu().numpy()
        for k, arr in self.arrays.items():
            arr[r] = leaves[k]

    def get(self, rows: torch.Tensor) -> Dict[str, np.ndarray]:
        r = rows.cpu().numpy()
        return {k: np.asarray(arr[r]) for k, arr in self.arrays.items()}

    def flush(self) -> None:
        for arr in self.arrays.values():
            arr.flush()


class OgpoBuffer:
    def __init__(self, directory: str, capacity: int, feature_dim: int, state_dim: int, n_candidates: int,
                 chunk_h: int, chunk: int, max_dim: int, example_raw: dict, device="cpu", resume: bool = False):
        self.rb = ReplayBuffer(capacity, feature_dim, state_dim, n_candidates, chunk_h, device=device)
        self.obs = ObsRing(os.path.join(directory, "obs"), capacity, flatten_raw(example_raw), resume)
        self.capacity = int(capacity)
        mm = os.path.join(directory, "obs", "full_chunk.npy")
        sm = os.path.join(directory, "obs", "success_row.npy")
        mode = "r+" if resume and os.path.exists(mm) else "w+"
        self.full = np.lib.format.open_memmap(mm, mode=mode, dtype=np.float16, shape=(capacity, chunk, max_dim))
        self.succ = np.lib.format.open_memmap(sm, mode="r+" if resume and os.path.exists(sm) else "w+",
                                              dtype=np.bool_, shape=(capacity,))

    def __len__(self) -> int:
        return len(self.rb)

    def add(self, feat, state, cands, idx, rew, term, ep_id, next_feat, next_state, next_cands,
            raw_leaves: Dict[str, np.ndarray], full_chunk: torch.Tensor) -> torch.Tensor:
        rows = self.rb.add(feat, state, cands, idx, rew, term, ep_id, next_feat, next_state, next_cands)
        self.obs.put(rows, raw_leaves)
        self.full[rows.cpu().numpy()] = full_chunk.detach().to("cpu", torch.float16).numpy()
        self.succ[rows.cpu().numpy()] = False
        return rows

    def mark_success(self, rows: torch.Tensor, ep_id: int) -> None:
        """Rows of a finished successful episode join the success buffer (rows the ring has since reused are skipped)."""
        rows = rows.to(self.rb.device)
        keep = self.rb.data["ep_id"][rows] == int(ep_id)
        self.succ[rows[keep].cpu().numpy()] = True

    def sample(self, batch_size: int, generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
        return self.rb.sample(batch_size, generator=generator)

    def success_ids(self) -> torch.Tensor:
        n = len(self.rb)
        return torch.as_tensor(np.flatnonzero(np.asarray(self.succ[:n])), dtype=torch.long)

    def sample_success(self, batch_size: int, generator: Optional[torch.Generator] = None):
        ids = self.success_ids()
        if len(ids) == 0:
            return None, None
        pick = ids[torch.randint(0, len(ids), (int(batch_size),), generator=generator)]
        return pick, self.rb.gather(pick.to(self.rb.device))

    def raw_batch(self, ids: torch.Tensor) -> dict:
        return unflatten_raw(self.obs.get(ids))

    def full_chunks(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.full[ids.cpu().numpy()])).to(torch.float32)

    def save(self, path: str) -> None:
        self.rb.save(path)
        self.obs.flush()
        self.full.flush()
        self.succ.flush()

    def load(self, path: str) -> None:
        self.rb.load(path)
