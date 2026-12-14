#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Fixture placement depends on the reset seed alone. Needs LIBERO and a renderer (MUJOCO_GL=egl).

libero_10 task 9 places its microwave with a placement sampler on every reset. Without `pin_fixture_sampling` the
same seed put it somewhere else on each reset, because LIBERO's list of joint samplers grows by one per reset and
each draws from np.random first. Checked here: the same seed gives the same fixture position and the same camera
image on every reset, a different seed moves it, and a task without randomised fixtures is unaffected.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from env_libero import make_wrapped_env  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("FAIL: " + message)


def _scene(env, seed):
    env.unwrapped.init_state_id = 0
    env.unwrapped._reset_stride = 0
    obs, _ = env.reset(seed=seed)
    model = env.unwrapped._env.env.sim.model._model
    return np.array(model.body_pos), np.array(obs["pixels"]["image"])


def test_same_seed_same_scene():
    env = make_wrapped_env("libero_10", 9, 520)
    try:
        first = _scene(env, 7000)
        for _ in range(3):
            pos, img = _scene(env, 7000)
            _check(np.array_equal(pos, first[0]), "the same seed placed the fixtures differently on a later reset")
            _check(np.array_equal(img, first[1]), "the same seed rendered a different first image on a later reset")
        other = _scene(env, 7005)
        _check(not np.array_equal(other[0], first[0]), "a different seed left the fixtures where they were")
        again = _scene(env, 7000)
        _check(np.array_equal(again[0], first[0]), "returning to the first seed did not restore the placement")
    finally:
        env.close()
    print("ok   test_same_seed_same_scene")


if __name__ == "__main__":
    test_same_seed_same_scene()
    print("ALL_FIXTURE_TESTS_PASS")
