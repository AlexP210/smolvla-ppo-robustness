#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the replay buffer, the h-step reward fold, MC returns, final-obs merging and paired statistics."""

import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from qc_buffer import ReplayBuffer, fold_chunk, mc_returns  # noqa: E402
from qc_eval import merge_final_obs, paired_flips, sign_test_p, summarize, wilson_interval  # noqa: E402

D, S, N, H, A = 4, 8, 3, 2, 7


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


def test_fold_chunk():
    h, g = 5, 0.9
    succ = np.zeros((h, 4), bool)
    term = np.zeros((h, 4), bool)
    trunc = np.zeros((h, 4), bool)
    succ[2, 0] = term[2, 0] = True          # success at step 2
    succ[4, 0] = True                       # ignored: after the end
    trunc[3, 1] = True                      # time limit at step 3
    succ[1, 2] = True                       # success at step 1 (no env flag yet in this fake)
    r, terminal, ended, end = fold_chunk(succ, term, trunc, g)
    _check(abs(r[0] - g ** 2) < 1e-6 and terminal[0] and ended[0] and end[0] == 2, "success folds gamma^j")
    _check(r[1] == 0 and not terminal[1] and ended[1] and end[1] == 3, "truncation is not terminal")
    _check(abs(r[2] - g) < 1e-6 and terminal[2], "success alone ends the chunk")
    _check(r[3] == 0 and not ended[3] and end[3] == -1, "quiet env")


def test_mc_returns():
    g = mc_returns(np.array([0.0, 0.0, 1.0]), 0.5)
    _check(np.allclose(g, [0.25, 0.5, 1.0]), "return to go %s" % g)


def _rows(b, ep=0, fill=1.0):
    return dict(feat=torch.full((b, D), fill), state=torch.zeros(b, S), cands=torch.randn(b, N, H, A),
                idx=torch.arange(b) % N, rew=torch.arange(b).float(), term=torch.zeros(b),
                ep_id=torch.full((b,), ep), next_feat=torch.full((b, D), fill + 1), next_state=torch.ones(b, S),
                next_cands=torch.randn(b, N, H, A))


def test_ring_wraps_and_samples():
    buf = ReplayBuffer(5, D, S, N, H)
    r = buf.add(**_rows(3, fill=1.0))
    _check(r.tolist() == [0, 1, 2] and len(buf) == 3, "first rows")
    r = buf.add(**_rows(3, fill=2.0))
    _check(r.tolist() == [3, 4, 0] and len(buf) == 5, "ring wraps")
    _check(float(buf.data["feat"][0, 0]) == 2.0 and float(buf.data["feat"][1, 0]) == 1.0, "oldest overwritten")
    b = buf.sample(8)
    _check(b["cands"].shape == (8, N, H, A) and b["feat"].dtype == torch.float32, "sample shapes and dtype")
    _check(b["idx"].dtype == torch.int64 and b["next_cands"].shape == (8, N, H, A), "next state stored")


def test_mc_and_persistence():
    buf = ReplayBuffer(6, D, S, N, H)
    rows = buf.add(**_rows(3, ep=7))
    buf.set_mc(rows, 7, torch.tensor([0.1, 0.2, 0.3]))
    _check(bool(buf.data["has_mc"][:3].all()) and abs(float(buf.data["mc"][2]) - 0.3) < 1e-6, "mc stored")
    buf.set_mc(rows, 99, torch.ones(3))
    _check(abs(float(buf.data["mc"][2]) - 0.3) < 1e-6, "stale episode id must not overwrite")
    path = os.path.join(tempfile.mkdtemp(), "b.pt")
    buf.save(path)
    b2 = ReplayBuffer(6, D, S, N, H)
    b2.load(path)
    _check(len(b2) == 3 and b2.ptr == 3 and torch.equal(b2.data["cands"][:3], buf.data["cands"][:3]), "reload")
    bad = ReplayBuffer(6, D + 1, S, N, H)
    try:
        bad.load(path)
        raise AssertionError("shape mismatch must be refused")
    except ValueError:
        pass


def test_merge_final_obs():
    raw = {"pixels": {"image": np.zeros((3, 2, 2))}, "state": np.zeros((3, 4))}
    finals = [None, {"pixels": {"image": np.ones((2, 2))}, "state": np.full(4, 5.0)}, None]
    out = merge_final_obs(raw, finals)
    _check(out["pixels"]["image"][1].sum() == 4 and out["pixels"]["image"][0].sum() == 0, "row substituted")
    _check(out["state"][1, 0] == 5.0 and raw["state"][1, 0] == 0.0, "input untouched")


def test_stats():
    p, lo, hi = wilson_interval(41, 100)
    _check(abs(p - 0.41) < 1e-9 and 0.318 < lo < 0.320 and 0.507 < hi < 0.509, "wilson %s %s" % (lo, hi))
    f = paired_flips([1, 1, 0, 0], [1, 0, 1, 0])
    _check(f == {"both_success": 1, "both_fail": 1, "fail_to_success": 1, "success_to_fail": 1}, "flips")
    _check(sign_test_p(0, 0) == 1.0 and sign_test_p(5, 0) < 0.07, "sign test")
    base = [{"episode_id": i, "success": i % 2 == 0} for i in range(4)]
    st = [{"episode_id": i, "success": i < 3} for i in range(4)]
    s = summarize(base, st)
    _check(s["flips"]["fail_to_success"] == 1 and s["base"]["successes"] == 2, "summary")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
