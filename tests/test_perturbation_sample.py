#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the seeded perturbation draws.

These do not import PPO, evaluation, the simulator, or PyTorch.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_sample as sample  # noqa: E402
import perturbation_spec as ps  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _spec(name: str, split: str = "seen", severity: int = 2, **extra) -> dict:
    return dict({"schema": "perturbation_v1", "name": name, "family": ps.REGISTRY[name]["family"],
                 "split": split, "severity": severity, "params": {}}, **extra)


def test_the_same_key_gives_the_same_draw() -> None:
    for name in ps.REGISTRY:
        first = sample.episode_params(_spec(name), episode_id=7, base_seed=11)
        again = sample.episode_params(_spec(name), episode_id=7, base_seed=11)
        _check(first == again, "%s drew different values from the same key" % name)


def test_each_part_of_the_key_changes_the_draw() -> None:
    base = sample.episode_params(_spec("brightness"), 7, 11)
    _check(base != sample.episode_params(_spec("brightness"), 8, 11), "the episode id must change the draw")
    _check(base != sample.episode_params(_spec("brightness"), 7, 12), "the perturbation seed must change it")
    _check(base != sample.episode_params(_spec("brightness", severity=3), 7, 11), "severity must change it")
    _check(base != sample.episode_params(_spec("brightness", split="unseen"), 7, 11), "the split must change it")
    _check(sample.episode_params(_spec("brightness"), 7, 11)["delta"]
           != sample.episode_params(_spec("contrast"), 7, 11)["delta"], "the name must change it")


def test_draws_stay_inside_their_own_band() -> None:
    for name, entry in ps.REGISTRY.items():
        for split in ("seen", "unseen"):
            for severity in (1, 2, 3):
                for episode in range(40):
                    drawn = sample.episode_params(_spec(name, split, severity), episode, 3)
                    for param in entry["params"]:
                        low, high = ps.band(name, param, split, severity)
                        _check(low <= abs(drawn[param]) <= high,
                               "%s.%s drew %r outside %s severity %d" % (name, param, drawn[param], split, severity))


def test_seen_and_unseen_draws_never_share_a_magnitude() -> None:
    for name in ps.REGISTRY:
        param = ps.main_param(name)
        seen = [abs(sample.episode_params(_spec(name, "seen", 3), e, 0)[param]) for e in range(60)]
        unseen = [abs(sample.episode_params(_spec(name, "unseen", 1), e, 0)[param]) for e in range(60)]
        if ps.REGISTRY[name]["descending"]:
            _check(max(unseen) <= min(seen), "%s unseen draws reached into the seen range" % name)
        else:
            _check(max(seen) <= min(unseen), "%s seen draws reached into the unseen range" % name)


def test_derived_values_agree_with_their_parameters() -> None:
    shift = sample.episode_params(_spec("target_shift", "unseen", 3), 5, 0)
    _check(abs(np.hypot(shift["dx_m"], shift["dy_m"]) - shift["distance_m"]) < 1e-12,
           "the shift components must add up to the distance")
    _check(np.hypot(shift["dx_m"], shift["dy_m"]) <= ps.MAX_SHIFT_M + 1e-12, "a shift passed the bound")
    color = sample.episode_params(_spec("color_shift", "unseen", 2), 5, 0)
    _check(abs(sum(color["gains"]) - 3.0) < 1e-9, "color gains must average 1 so brightness is unchanged")
    _check(max(abs(g - 1.0) for g in color["gains"]) <= color["spread"] + 1e-12, "a gain left the spread")
    burst = sample.episode_params(_spec("distractor_burst"), 5, 0)
    _check(0 <= burst["start_decision"] < sample.BURST_START_WINDOW, "the burst started outside its window")
    _check(isinstance(burst["burst_length"], int), "the burst length must be a whole number of decisions")


def test_a_fixed_param_is_kept_and_does_not_move_the_others() -> None:
    free = sample.episode_params(_spec("camera_pose"), 9, 0)
    fixed = sample.episode_params(_spec("camera_pose", params={"offset_m": 0.015}), 9, 0)
    _check(fixed["offset_m"] == 0.015, "a fixed parameter must be kept")
    _check(fixed["yaw_deg"] == free["yaw_deg"], "fixing one parameter must not change the draw of another")


def test_identity_draws_nothing_and_combined_draws_each_component_independently() -> None:
    _check(sample.episode_params(_spec("brightness", severity=0), 1, 0)["active"] is False,
           "severity 0 must not be active")
    _check(sample.episode_params(_spec("brightness", split="nominal"), 1, 0)["active"] is False,
           "nominal must not be active")
    combined = {"schema": "perturbation_v1", "name": "combined", "family": "combined", "split": "seen",
                "severity": 2, "components": [_spec("brightness"), _spec("brightness")]}
    parts = sample.episode_params(combined, 4, 0)["components"]
    _check(len(parts) == 2 and parts[0]["delta"] != parts[1]["delta"],
           "two components of one name must not share a draw")
    _check(parts == sample.episode_params(combined, 4, 0)["components"], "combined draws must be reproducible")


def test_the_global_generators_are_left_alone() -> None:
    np.random.seed(123)
    before = np.random.random(4)
    np.random.seed(123)
    for name in ps.REGISTRY:
        sample.episode_params(_spec(name), 2, 0)
    after = np.random.random(4)
    _check(np.array_equal(before, after), "a perturbation draw used the global NumPy generator")


def main() -> None:
    test_the_same_key_gives_the_same_draw()
    test_each_part_of_the_key_changes_the_draw()
    test_draws_stay_inside_their_own_band()
    test_seen_and_unseen_draws_never_share_a_magnitude()
    test_derived_values_agree_with_their_parameters()
    test_a_fixed_param_is_kept_and_does_not_move_the_others()
    test_identity_draws_nothing_and_combined_draws_each_component_independently()
    test_the_global_generators_are_left_alone()
    print("PERTURBATION_SAMPLE_PASS")


if __name__ == "__main__":
    main()
