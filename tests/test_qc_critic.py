#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the chunk critic: shapes, TD target, truncation versus termination, argmax over stored candidates."""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from qc_critic import QCritic  # noqa: E402

D, S, H, A, N, K = 6, 8, 2, 7, 4, 3


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


class Fake(nn.Module):
    """Q = scale * sum(chunk entries) over the last H*A inputs; identical for all members."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        v = self.scale * x[:, -H * A:].sum(-1)
        return v[None].expand(K, -1)


def _critic(**kw):
    c = QCritic(D, S, H, A, k=K, hidden=16, layers=2, gamma=0.9, **kw)
    c.online, c.target = Fake(1.0), Fake(10.0)
    return c


def _batch(term, rew=0.0, b=2):
    nc = torch.zeros(b, N, H, A)
    for n in range(N):
        nc[:, n, 0, 0] = float(n)  # candidate n has fake online value n
    nc[:, :, 0, 0] = torch.tensor([0.0, 1.0, 3.0, 2.0])  # best at index 2
    return {"next_feat": torch.randn(b, D), "next_state": torch.randn(b, S), "next_cands": nc,
            "rew": torch.full((b,), rew), "term": torch.tensor(term, dtype=torch.float32)}


def test_shapes_and_select():
    c = QCritic(D, S, H, A, k=K, hidden=16, layers=2)
    q = c.q_cands(torch.randn(5, D), torch.randn(5, S), torch.randn(5, N, H, A))
    _check(q.shape == (K, 5, N), "q_cands is [K,B,N]")
    idx, info = c.select(torch.randn(5, D), torch.randn(5, S), torch.randn(5, N, H, A))
    _check(idx.shape == (5,) and {"q_spread", "ens_std", "q_gain"} <= set(info), "select outputs")


def test_target_argmax_uses_online_value_with_target_net():
    c = _critic()
    y = c.td_target(_batch([0, 0]))
    # online picks candidate 2 (sum 3); target net values it 10 * 3; y = 0 + 0.9^2 * 30
    _check(torch.allclose(y, torch.full((2,), 0.81 * 30.0)), "argmax by online, value by target: %s" % y)


def test_termination_masks_truncation_bootstraps():
    c = _critic()
    y = c.td_target(_batch([1, 0], rew=0.5))
    _check(abs(float(y[0]) - 0.5) < 1e-6, "success terminal must not bootstrap")
    _check(abs(float(y[1]) - (0.5 + 0.81 * 30.0)) < 1e-4, "truncation (term 0) must bootstrap")


def test_mc_floor():
    b = _batch([1, 1], rew=0.0)
    b["mc"] = torch.tensor([0.7, 0.0])
    b["has_mc"] = torch.tensor([True, False])
    y = _critic(mc_floor=True).td_target(b)
    _check(abs(float(y[0]) - 0.7) < 1e-6 and abs(float(y[1])) < 1e-6, "floor lifts only rows with an MC return")
    y2 = _critic(mc_floor=False).td_target(b)
    _check(float(y2[0]) == 0.0, "floor off leaves the target alone")


def test_update_learns_and_polyak():
    torch.manual_seed(0)
    c = QCritic(D, S, H, A, k=K, hidden=32, layers=2, lr=1e-2, tau=0.5, gamma=0.9)
    n = 64
    cands = torch.randn(n, N, H, A)
    batch = {"feat": torch.randn(n, D), "state": torch.randn(n, S), "cands": cands,
             "idx": torch.zeros(n, dtype=torch.long), "rew": cands[:, 0, 0, 0].clamp(0, 1),
             "term": torch.ones(n), "next_feat": torch.randn(n, D), "next_state": torch.randn(n, S),
             "next_cands": cands}
    first = c.update(batch)["td_loss"]
    for _ in range(150):
        last = c.update(batch)["td_loss"]
    _check(last < first * 0.5, "TD loss should fall on a fixed batch (%g -> %g)" % (first, last))
    p0 = [p.clone() for p in c.target.parameters()]
    c.online.w_out.data.add_(1.0)
    c.polyak()
    moved = [not torch.equal(a, b) for a, b in zip(p0, c.target.parameters())]
    _check(any(moved), "polyak must move the target")


def test_save_load(tmp="/tmp"):
    import tempfile
    c = QCritic(D, S, H, A, k=K, hidden=16, layers=2)
    path = os.path.join(tempfile.mkdtemp(), "c.pt")
    c.save(path)
    c2 = QCritic.load(path)
    x = (torch.randn(3, D), torch.randn(3, S), torch.randn(3, H, A))
    _check(torch.allclose(c.q(*x), c2.q(*x)), "reloaded critic must agree")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
