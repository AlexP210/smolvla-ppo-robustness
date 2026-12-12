#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the initial state restriction. A fake vector env replays the LiberoEnv reset rule
(`table[id % len(table)]`, then `id += stride`); no simulator is built."""

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from env_libero import set_initial_states  # noqa: E402
from init_states import parse_states, restrict_train_states  # noqa: E402
from qc_eval import state_for_episode, summarize  # noqa: E402


class FakeVE:
    def __init__(self, n):
        self.num_envs = n
        self.attrs = {"_init_states": [np.arange(50)[:, None].astype(float) for _ in range(n)],
                      "init_state_id": list(range(n)), "_reset_stride": [n] * n}

    def set_attr(self, name, values):
        assert len(values) == self.num_envs
        self.attrs[name] = list(values)

    def get_attr(self, name):
        return tuple(self.attrs[name])

    def reset(self):
        out = []
        for i in range(self.num_envs):
            t = self.attrs["_init_states"][i]
            out.append(int(t[self.attrs["init_state_id"][i] % len(t)][0]))
            self.attrs["init_state_id"][i] += self.attrs["_reset_stride"][i]
        return out


def _sequence(n, train_ids, n_resets=200):
    ve = FakeVE(n)
    if train_ids is not None:
        restrict_train_states(ve, ve.get_attr("_init_states"), train_ids)
    set_initial_states(ve, "train", n, per_task=1, eval_batch=0, n_init_states=n)
    return [ve.reset() for _ in range(n_resets)]


def test_subset_only_and_full_coverage():
    train = sorted(set(range(50)) - set(sorted(random.Random(0).sample(range(50), 10))))
    assert len(train) == 40
    for n in (3, 16):
        seen = {s for row in _sequence(n, train) for s in row}
        assert seen <= set(train), seen - set(train)
        assert seen == set(train), set(train) - seen


def test_default_matches_old_sequence():
    for n in (3, 16):
        old = FakeVE(n)  # old code path: no restriction at all
        set_initial_states(old, "train", n, per_task=1, eval_batch=0, n_init_states=n)
        want = [old.reset() for _ in range(200)]
        assert _sequence(n, None) == want
        assert _sequence(n, list(range(50))) == want


def test_restore_full_table():
    ve = FakeVE(3)
    full = ve.get_attr("_init_states")
    restrict_train_states(ve, full, [1, 2])
    restrict_train_states(ve, full, None)
    assert all(len(t) == 50 for t in ve.get_attr("_init_states"))


def test_parse_and_episode_map():
    assert parse_states("0,3,10-12") == [0, 3, 10, 11, 12]
    assert parse_states(None) is None and parse_states("") is None
    for bad in ("50", "1,1", "5-3"):
        try:
            parse_states(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert [state_for_episode(i) for i in (0, 49, 50, 51)] == [0, 49, 0, 1]
    assert [state_for_episode(i, [7, 9, 20]) for i in range(5)] == [7, 9, 20, 7, 9]


def test_summary_uses_actual_ids():
    states = [7, 9, 20]
    recs = [{"episode_id": i, "success": i % 2 == 0, "init_state": state_for_episode(i, states)} for i in range(6)]
    out = summarize(recs, recs)
    assert sorted(out["per_init_state"]) == ["20", "7", "9"]
    assert out["per_init_state"]["7"]["n"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
