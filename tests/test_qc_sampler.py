#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the best-of-N sampler: KV-cache repetition, pinned candidate 0, pooled features. No checkpoint."""

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from qc_sampler import (chosen_chunk, chosen_sampled, make_noise, pool_prefix_features,  # noqa: E402
                        repeat_batch, repeat_kv_cache, sample_candidates)

B, L, C, DM, A = 3, 5, 6, 8, 7


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


def _cache():
    return {li: {"key_states": torch.arange(B * L * 2 * 4, dtype=torch.float32).reshape(B, L, 2, 4) + li,
                 "value_states": torch.randn(B, L, 2, 4)} for li in range(2)}


def test_repeat_kv_cache_layout():
    kv = _cache()
    rep = repeat_kv_cache(kv, 4)
    _check(set(rep) == {0, 1}, "layer keys must survive")
    for li in rep:
        for name in ("key_states", "value_states"):
            _check(rep[li][name].shape == (B * 4, L, 2, 4), "batch must grow to B*N")
            r = rep[li][name].reshape(B, 4, L, 2, 4)
            for b in range(B):
                for n in range(4):
                    _check(torch.equal(r[b, n], kv[li][name][b]), "row b*N+n must copy env b")
    _check(repeat_batch(torch.zeros(B, L), 3).shape == (B * 3, L), "pad masks repeat")
    tup = repeat_kv_cache((torch.zeros(2, 3), [torch.ones(2, 1)]), 2)
    _check(tup[0].shape[0] == 4 and tup[1][0].shape[0] == 4, "nested containers repeat")


def test_pool_masked_mean():
    h = torch.zeros(2, 4, 3)
    h[0, :2] = 2.0
    h[0, 2:] = 100.0
    h[1] = 5.0
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    f = pool_prefix_features([h, None], mask)
    _check(f.dtype == torch.float32 and torch.allclose(f[0], torch.full((3,), 2.0)), "padding must be ignored")
    _check(torch.allclose(f[1], torch.full((3,), 5.0)), "full rows average everything")


def test_noise_pinning():
    base = torch.randn(B, C, DM)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
    n1 = make_noise(B, 4, C, DM, "cpu", base_noise=base, generator=g1)
    n2 = make_noise(B, 4, C, DM, "cpu", base_noise=base, generator=g2)
    _check(n1.shape == (B, 4, C, DM), "noise shape")
    _check(torch.equal(n1[:, 0], base) and torch.equal(n2[:, 0], base), "candidate 0 is the pinned draw")
    _check(not torch.equal(n1[:, 1:], n2[:, 1:]), "other candidates follow the generator")
    s1 = make_noise(B, 1, C, DM, "cpu", base_seed=7)
    s2 = make_noise(B, 5, C, DM, "cpu", base_seed=7, generator=g1)
    _check(torch.equal(s1[:, 0], s2[:, 0]), "base_seed pins candidate 0 regardless of N")


class FakeModel:
    """Velocity depends on the env's cache, so a wrong repeat shows up as a wrong candidate."""

    def __init__(self):
        self.lerobot_cfg = SimpleNamespace(chunk_size=C, max_action_dim=DM, num_steps=3)
        self.action_chunk, self.action_env_dim = C, A
        self.kv = _cache()
        self.seen = []

    def prep_inputs(self, env_obs):
        state = torch.randn(B, 10)
        return None, None, None, None, state, None

    def build_prefix_cache(self, *a):
        pad = torch.ones(B, L, dtype=torch.bool)
        out = [torch.arange(B, dtype=torch.float32)[:, None, None].expand(B, L, 4).clone(), None]
        return pad, self.kv, out

    def make_velocity_fn(self, pad, pkv):
        self.seen.append(pkv[0]["key_states"].shape[0])

        def fn(x, t):
            n = x.shape[0] // B
            key = pkv[0]["key_states"].reshape(x.shape[0], -1).mean(1)
            return x * 0.0 + key[:, None, None] * 0.001 + x * 0.1, None
        return fn


def test_sample_candidates_shapes_and_pinning():
    m = FakeModel()
    base = torch.randn(B, C, DM)
    r = sample_candidates(m, {}, 4, 3, base_noise=base, generator=torch.Generator().manual_seed(0))
    _check(r["candidates"].shape == (B, 4, 3, A), "candidates [B,N,h,7]")
    _check(r["full_actions"].shape == (B, 4, C, DM), "full chunks kept")
    _check(r["features"].shape == (B, 4) and r["features"].dtype == torch.float32, "pooled features [B,D]")
    _check(torch.allclose(r["features"][:, 0], torch.arange(B, dtype=torch.float32)), "features per env")
    _check(r["state"].shape == (B, 8), "state cropped to 8")
    _check(m.seen[0] == B * 4, "velocity saw the repeated cache")
    r1 = sample_candidates(m, {}, 1, 3, base_noise=base)
    _check(torch.allclose(r1["candidates"][:, 0], r["candidates"][:, 0], atol=1e-6),
           "candidate 0 must not depend on N")
    rc = sample_candidates(m, {}, 4, 3, base_noise=base, generator=torch.Generator().manual_seed(0),
                           candidate_chunk=2)
    _check(torch.allclose(rc["candidates"], r["candidates"], atol=1e-6), "chunked integration equals joint")
    idx = torch.tensor([0, 3, 1])
    ch = chosen_chunk(r, idx)
    _check(torch.equal(ch[1], r["candidates"][1, 3]), "chosen chunk gather")
    _check(torch.equal(chosen_sampled(r, idx)["actions"][2], r["full_actions"][2, 1]), "chosen full gather")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
