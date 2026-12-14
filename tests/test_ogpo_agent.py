#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the OGPO pieces that need no checkpoint: schedule, critic target, EMA swap, cache slicing, buffer."""

import math
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ogpo_agent import (ExpertEMA, OgpoCritic, actor_update, cosine_restart_lr, sdpa_attention, slice_kv_cache)  # noqa: E402
from ogpo_buffer import OgpoBuffer, flatten_raw, unflatten_raw  # noqa: E402

FD, SD, H, A, N = 12, 8, 3, 7, 4


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


def test_schedule():
    base, end = 4.5e-5, 1e-8
    _check(abs(cosine_restart_lr(0, base, 500, 5000, end) - end) < 1e-12, "starts at the end value")
    _check(abs(cosine_restart_lr(500, base, 500, 5000, end) - base) < 1e-12, "peak after warmup")
    _check(cosine_restart_lr(2750, base, 500, 5000, end) < base, "decays")
    _check(abs(cosine_restart_lr(5000, base, 500, 5000, end) - end) < 1e-12, "restarts after one period")
    _check(abs(cosine_restart_lr(5500, base, 500, 5000, end) - base) < 1e-12, "peak again in the second period")


def _batch(b=6):
    g = torch.Generator().manual_seed(0)
    return {"feat": torch.randn(b, FD, generator=g), "state": torch.randn(b, SD, generator=g),
            "cands": torch.randn(b, N, H, A, generator=g), "idx": torch.randint(0, N, (b,), generator=g),
            "rew": torch.rand(b, generator=g), "term": torch.zeros(b),
            "next_feat": torch.randn(b, FD, generator=g), "next_state": torch.randn(b, SD, generator=g),
            "next_cands": torch.randn(b, N, H, A, generator=g)}


def test_critic_target_and_update():
    torch.manual_seed(0)
    c = OgpoCritic(FD, SD, H, act_dim=A, k=3, hidden=16, layers=2, gamma=0.9, tau=0.5, warmup=2, period=10)
    b = _batch()
    y = c.td_target(b)
    q = c.q_cands(b["next_feat"], b["next_state"], b["next_cands"], target=True)       # [K, B, N]
    want = b["rew"] + (0.9 ** H) * q.mean(dim=(0, 2))
    _check(torch.allclose(y, want, atol=1e-6), "bootstrap must be the mean over members and candidates")
    b2 = dict(b, term=torch.ones(6))
    _check(torch.allclose(c.td_target(b2), b["rew"]), "terminal rows must not bootstrap")
    lrs = []
    for _ in range(3):
        out = c.update(b)
        lrs.append(out["critic_lr"])
    _check(c.steps == 3 and lrs[0] < lrs[1], "learning rate should warm up: %s" % lrs)
    pick, info = c.select_bon(b["feat"], b["state"], b["cands"], generator=torch.Generator().manual_seed(1))
    _check(pick.shape == (6,) and int(pick.max()) < N, "select_bon shape")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.pt")
        c.save(path)
        c2 = OgpoCritic.load(path, device="cpu")
        _check(c2.steps == 3 and c2.online.k == 3, "checkpoint roundtrip keeps the step counter and ensemble size")
        _check(torch.allclose(c2.q(b["feat"], b["state"], b["cands"][:, 0]), c.q(b["feat"], b["state"], b["cands"][:, 0])),
               "reloaded critic differs")


def test_ema_swap():
    lin = torch.nn.Linear(3, 2)
    ema = ExpertEMA(list(lin.parameters()), tau=0.5)
    w0 = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(1.0)
    ema.update()
    _check(torch.allclose(ema.ema[0], w0 + 0.5), "EMA after one half step")
    live = lin.weight.detach().clone()
    with ema.swapped():
        _check(torch.allclose(lin.weight, w0 + 0.5), "EMA weights inside the swap")
    _check(torch.allclose(lin.weight, live), "live weights restored after the swap")
    ema.load_into_live()
    _check(torch.allclose(lin.weight, w0 + 0.5), "load_into_live")


def test_slice_kv_cache():
    cache = {0: {"key_states": torch.arange(24.0).reshape(3, 2, 4), "value_states": torch.zeros(3, 2, 4)}}
    s = slice_kv_cache(cache, 1)
    _check(s[0]["key_states"].shape == (1, 2, 4) and torch.equal(s[0]["key_states"][0], cache[0]["key_states"][1]),
           "slice picks one batch row and keeps the dimension")


def test_buffer_roundtrip_and_success_flags():
    raw = {"pixels": {"image": np.zeros((2, 4, 4, 3), np.uint8)}, "agent_pos": np.zeros((2, 8), np.float32)}
    leaves = flatten_raw(raw)
    _check(set(leaves) == {"pixels/image", "agent_pos"}, "flatten keys")
    _check(set(unflatten_raw(leaves)["pixels"]) == {"image"}, "unflatten structure")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        buf = OgpoBuffer(d, 10, FD, SD, N, H, 5, 6, raw, device="cpu")
        lv = {"pixels/image": np.arange(2 * 48, dtype=np.uint8).reshape(2, 4, 4, 3),
              "agent_pos": np.ones((2, 8), np.float32)}
        full = torch.randn(2, 5, 6)
        rows = buf.add(torch.randn(2, FD), torch.randn(2, SD), torch.randn(2, N, H, A), torch.zeros(2, dtype=torch.long),
                       torch.zeros(2), torch.zeros(2), torch.tensor([7, 8]), torch.randn(2, FD), torch.randn(2, SD),
                       torch.randn(2, N, H, A), lv, full)
        got = buf.raw_batch(rows)
        _check(np.array_equal(got["pixels"]["image"], lv["pixels/image"]), "observation roundtrip")
        _check(torch.allclose(buf.full_chunks(rows), full.to(torch.float16).to(torch.float32)), "chunk roundtrip")
        _check(len(buf.success_ids()) == 0 and buf.sample_success(2)[0] is None, "no success rows yet")
        buf.mark_success(rows[:1], 7)
        buf.mark_success(rows[1:], 999)      # wrong episode id (row reused): must be skipped
        _check(buf.success_ids().tolist() == [int(rows[0])], "only the matching episode joins the success buffer")
        ids, batch = buf.sample_success(3)
        _check(ids.tolist() == [int(rows[0])] * 3 and batch["feat"].shape[0] == 3, "success sampling")
        del buf  # release the memory-mapped files before the directory is removed (network filesystem)


def test_actor_microbatch_preserves_group_update():
    batch = _batch(b=2)
    critic = OgpoCritic(FD, SD, H, act_dim=A, k=2, hidden=12, layers=1)
    with torch.no_grad():
        for parameter in critic.target.parameters():
            parameter[1].copy_(parameter[0])
    prefix = {"pad": torch.ones(2, 1, dtype=torch.bool), "pkv": None}

    def one_update(width, batch_timesteps=False):
        param = torch.nn.Parameter(torch.tensor(0.2))
        ema = ExpertEMA([param], 0.005)
        ema.ema[0].fill_(0.19)
        model = SimpleNamespace(lerobot_cfg=SimpleNamespace(chunk_size=H, max_action_dim=A),
                                make_velocity_fn=lambda pad, kv: lambda x, t: param * x)
        opt = torch.optim.SGD([param], lr=0.01)
        stats = actor_update(model, ema, opt, critic, batch, prefix, steps=3, sigma0=0.05,
                             h=H, act_dim=A, group=5, clip_eps=0.01, lr=0.01, grad_clip=1000,
                             generator=torch.Generator().manual_seed(42), use_cuda=False, microbatch=width,
                             batch_timesteps=batch_timesteps)
        return param.detach(), stats

    full, expected = one_update(0)
    assert expected["adv_abs"] > 0
    for batch_timesteps in (False, True):
        split, actual = one_update(2, batch_timesteps)
        torch.testing.assert_close(full, split)
        for key in ("pg_loss", "ratio_mean", "clip_frac", "actor_grad_norm"):
            assert math.isclose(expected[key], actual[key], rel_tol=1e-5, abs_tol=1e-7)


def test_sdpa_matches_eager_grouped_masked_attention():
    rng = torch.Generator().manual_seed(12)
    q = torch.randn(2, 3, 4, 8, generator=rng, requires_grad=True)
    k = torch.randn(2, 5, 2, 8, generator=rng)
    v = torch.randn(2, 5, 2, 8, generator=rng)
    mask = torch.rand(2, 3, 5, generator=rng) > 0.35
    mask[0, 0] = False
    k_wide, v_wide = (x.transpose(1, 2).repeat_interleave(2, dim=1) for x in (k, v))
    logits = q.transpose(1, 2) @ k_wide.transpose(-1, -2) / math.sqrt(8)
    probs = logits.masked_fill(~mask[:, None], torch.finfo(logits.dtype).min).softmax(dim=-1)
    eager = (probs @ v_wide).transpose(1, 2).reshape(2, 3, 32)
    actual = sdpa_attention(mask, 2, 8, q, k, v)
    torch.testing.assert_close(actual, eager)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), q)[0],
                               torch.autograd.grad(eager.square().sum(), q)[0])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
