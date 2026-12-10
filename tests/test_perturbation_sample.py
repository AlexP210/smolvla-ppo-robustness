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


def test_probability_zero_never_fires_and_one_always_fires() -> None:
    for name in ps.REGISTRY:
        never = _spec(name, probability=0.0)
        always = _spec(name, probability=1.0)
        if ps.REGISTRY[name]["randomness"] == "episode":
            # Observation level specs are gated per decision below, not once per episode.
            for episode in range(50):
                _check(not sample.episode_params(never, episode, 0)["active"], "%s fired at probability 0" % name)
                _check(sample.episode_params(always, episode, 0)["active"], "%s skipped at probability 1" % name)
        for decision in range(50):
            _check(not sample.observation_params(never, 3, decision, 0)["active"],
                   "%s fired on a decision at probability 0" % name)
            _check(sample.observation_params(always, 3, decision, 0)["active"],
                   "%s skipped a decision at probability 1" % name)


def test_the_firing_rate_follows_the_probability() -> None:
    episode_level = _spec("brightness", probability=0.3)
    rate = np.mean([sample.episode_params(episode_level, e, 0)["active"] for e in range(4000)])
    _check(abs(rate - 0.3) < 0.03, "episode level firing rate was %.3f, not near 0.3" % rate)
    observation_level = _spec("gaussian_noise", probability=0.7)
    rate = np.mean([sample.observation_params(observation_level, 1, d, 0)["active"] for d in range(4000)])
    _check(abs(rate - 0.7) < 0.03, "decision level firing rate was %.3f, not near 0.7" % rate)


def test_the_gate_does_not_change_the_values_a_draw_would_have_had() -> None:
    fired = 0
    for episode in range(200):
        full = sample.episode_params(_spec("brightness", probability=1.0), episode, 0)
        half = sample.episode_params(_spec("brightness", probability=0.5), episode, 0)
        if half["active"]:
            fired += 1
            _check(half["delta"] == full["delta"], "changing the probability changed the drawn magnitude")
    _check(0 < fired < 200, "the probability 0.5 check needs some episodes that fire and some that do not")


def test_episode_level_params_are_constant_across_decisions() -> None:
    for name in ("brightness", "contrast", "color_shift", "camera_pose", "target_shift", "obstacle"):
        spec = _spec(name, randomness="episode")
        first = sample.observation_params(spec, 5, 0, 0)
        for decision in range(1, 30):
            later = sample.observation_params(spec, 5, decision, 0)
            for param in ps.REGISTRY[name]["params"]:
                _check(later[param] == first[param], "%s changed %s between decisions" % (name, param))
            _check(later["decision"] == decision, "the decision index must be recorded")


def test_observation_level_params_change_per_decision_and_repeat_exactly() -> None:
    spec = _spec("brightness", randomness="observation")
    deltas = [sample.observation_params(spec, 5, d, 0)["delta"] for d in range(30)]
    _check(len(set(deltas)) > 20, "observation level brightness should be redrawn on every decision")
    _check(deltas == [sample.observation_params(spec, 5, d, 0)["delta"] for d in range(30)],
           "observation level draws must repeat for the same decision")
    other = [sample.observation_params(spec, 6, d, 0)["delta"] for d in range(30)]
    _check(deltas != other, "a different episode must change the observation level draws")


def test_pixel_seeds_change_each_decision_and_fit_a_generator_seed() -> None:
    spec = _spec("gaussian_noise")
    seeds = [sample.observation_params(spec, 2, d, 0)["pixel_seed"] for d in range(50)]
    _check(len(set(seeds)) == 50, "noise seeds must differ from one decision to the next")
    _check(all(0 <= s < 2 ** 63 for s in seeds), "a pixel seed must fit a signed 64 bit generator seed")
    _check(seeds == [sample.observation_params(spec, 2, d, 0)["pixel_seed"] for d in range(50)],
           "pixel seeds must repeat")
    _check(sample.observation_params(spec, 3, 0, 0)["pixel_seed"] != seeds[0], "the episode must change them")


def test_combined_observation_params_carry_every_component() -> None:
    combined = {"schema": "perturbation_v1", "name": "combined", "family": "combined", "split": "unseen",
                "severity": 1, "components": [_spec("brightness", "unseen", 1), _spec("gaussian_noise", "unseen", 1)]}
    first = sample.observation_params(combined, 4, 0, 0)
    second = sample.observation_params(combined, 4, 1, 0)
    _check(first["active"] and len(first["components"]) == 2, "a combined draw must list its components")
    _check(first["components"][0]["delta"] == second["components"][0]["delta"], "episode level part must hold")
    _check(first["components"][1]["pixel_seed"] != second["components"][1]["pixel_seed"], "noise must vary")
    off = dict(combined, probability=0.0)
    _check(not sample.observation_params(off, 4, 0, 0)["active"], "a combined spec at probability 0 must not fire")


def main() -> None:
    test_the_same_key_gives_the_same_draw()
    test_each_part_of_the_key_changes_the_draw()
    test_draws_stay_inside_their_own_band()
    test_seen_and_unseen_draws_never_share_a_magnitude()
    test_derived_values_agree_with_their_parameters()
    test_a_fixed_param_is_kept_and_does_not_move_the_others()
    test_identity_draws_nothing_and_combined_draws_each_component_independently()
    test_the_global_generators_are_left_alone()
    test_probability_zero_never_fires_and_one_always_fires()
    test_the_firing_rate_follows_the_probability()
    test_the_gate_does_not_change_the_values_a_draw_would_have_had()
    test_episode_level_params_are_constant_across_decisions()
    test_observation_level_params_change_per_decision_and_repeat_exactly()
    test_pixel_seeds_change_each_decision_and_fit_a_generator_seed()
    test_combined_observation_params_carry_every_component()
    print("PERTURBATION_SAMPLE_PASS")


if __name__ == "__main__":
    main()
