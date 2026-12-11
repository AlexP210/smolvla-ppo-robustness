#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the perturbation module. These do not start the simulator.

The simulator side (severity zero renders bit for bit like the unperturbed environment, every perturbation runs at
severity one) is checked by scripts/render_perturbations.py, which needs LIBERO.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from paraphrases import PARAPHRASES, TIERS, paraphrase  # noqa: E402
from perturbations import (CLASSES, FAMILY_IDS, RANGES, SEVERITY_ONE, Language, blackbody_rgb,  # noqa: E402
                           episode_rng, gaussian_blur, in_frame, look_target, orbit_camera, parse_severity_args,
                           scale_brightness, signed_factor, validate_severities)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _refused(fn, *args) -> bool:
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_validation() -> None:
    _check(validate_severities({"blur": 0.0, "brightness": 0.5}) == {"brightness": 0.5},
           "severity zero must be dropped, since it is the identity")
    _check(validate_severities(None) == {}, "no severities is the identity")
    _check(validate_severities({"brightness": -1.0, "camera_pose": 0.3}) == {"brightness": -1.0, "camera_pose": 0.3},
           "signed perturbations take negative severities")
    for bad in ({"brightnes": 0.5}, {"blur": 1.5}, {"blur": -0.1}, {"language": -0.5}, {"brightness": -1.01},
                {"blur": True}, {"blur": float("nan")}, {"blur": "0.5"}, {"light_color": 0.5}):
        _check(_refused(validate_severities, bad), "%r must be refused" % (bad,))
    _check(parse_severity_args(["blur=0.5", "brightness=-0.5"]) == {"blur": 0.5, "brightness": -0.5},
           "NAME=SEV parsing, including a negative severity")
    _check(_refused(parse_severity_args, ["blur"]), "an item without '=' must be refused")
    _check(_refused(parse_severity_args, ["blur=0.1", "blur=0.2"]), "a name given twice must be refused")


def test_tables_agree() -> None:
    _check(set(CLASSES) == set(FAMILY_IDS) == set(SEVERITY_ONE) == set(RANGES),
           "every perturbation needs a class, id, range and maximum")
    _check(3 not in FAMILY_IDS.values(), "id 3 (the retired light_color) must not be reused")
    _check(all(r in ((0.0, 1.0), (-1.0, 1.0)) for r in RANGES.values()), "ranges are [0, 1] or [-1, 1]")
    _check(len(set(FAMILY_IDS.values())) == len(FAMILY_IDS), "family ids must be distinct")


def test_pixels() -> None:
    img = np.array([[[10, 100, 200], [0, 50, 255]], [[30, 60, 90], [120, 130, 140]]], dtype=np.uint8)
    _check(scale_brightness(img, 1.0) is img, "factor one is the identity")
    half = scale_brightness(img, 0.5)
    _check(np.array_equal(half, np.rint(img.astype(np.float32) * 0.5).astype(np.uint8)), "brightness is a scale")
    _check(int(scale_brightness(img, 1.8).max()) == 255, "brightness clips at 255")
    _check(gaussian_blur(img, 0.0) is img, "sigma zero is the identity")
    flat = np.full((16, 16, 3), 77, dtype=np.uint8)
    _check(np.array_equal(gaussian_blur(flat, 3.0), flat), "blurring a constant image leaves it unchanged")
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    _check(gaussian_blur(noisy, 3.0).std() < noisy.std() / 2, "blur must smooth a noisy image")


def test_seeding() -> None:
    a = episode_rng(0, "camera_pose", "libero_10", 3, 7, "eval", 0).random(4)
    b = episode_rng(0, "camera_pose", "libero_10", 3, 7, "eval", 0).random(4)
    _check(np.array_equal(a, b), "the same episode must draw the same parameters")
    for other in (episode_rng(1, "camera_pose", "libero_10", 3, 7, "eval", 0),
                  episode_rng(0, "blur", "libero_10", 3, 7, "eval", 0),
                  episode_rng(0, "camera_pose", "libero_10", 4, 7, "eval", 0),
                  episode_rng(0, "camera_pose", "libero_10", 3, 8, "eval", 0),
                  episode_rng(0, "camera_pose", "libero_10", 3, 7, "train", 0),
                  episode_rng(0, "camera_pose", "libero_10", 3, 7, "eval", 1)):
        _check(not np.array_equal(a, other.random(4)), "every part of the key must change the draw")


def _params(name, s):
    p = CLASSES[name](s)
    p.begin(episode_rng(0, name, "libero_10", 3, 0, "eval", 0))
    return p.params


def test_severity_scales_magnitude() -> None:
    for name in ("brightness", "object_mass", "joint_damping", "object_friction"):
        for sign in (1.0, -1.0):
            dist = lambda v: abs(np.log(v))  # noqa: E731
            _check(dist(_params(name, 0.5 * sign)["factor"]) < dist(_params(name, sign)["factor"]),
                   "%s: higher |severity| must be further from nominal" % name)
    _check(abs(_params("brightness", -1.0)["factor"] - 0.1) < 1e-9, "brightness -1 is x0.1")
    b = SEVERITY_ONE["brightness"]
    _check(abs(_params("brightness", 1.0)["factor"] - b["factor_plus_one"]) < 1e-9, "brightness +1 is the plus end")
    _check(_params("brightness", -0.5)["factor"] < 1.0 < _params("brightness", 0.5)["factor"], "sign is direction")
    m = SEVERITY_ONE["object_mass"]
    _check(abs(_params("object_mass", 1.0)["factor"] - m["factor_plus_one"]) < 1e-9, "+1 is the plus end")
    _check(abs(_params("object_mass", -1.0)["factor"] - m["factor_minus_one"]) < 1e-12, "-1 is the minus end")
    _check(signed_factor(0.0, 0.01, 100.0) == 1.0, "zero is the identity factor")


def test_light_temperature() -> None:
    m = SEVERITY_ONE["light_temperature"]
    _check(abs(_params("light_temperature", 1.0)["kelvin"] - m["kelvin_plus_one"]) < 1.0, "+1 is the cool end")
    _check(abs(_params("light_temperature", -1.0)["kelvin"] - m["kelvin_minus_one"]) < 1.0, "-1 is the warm end")
    warm, cool = blackbody_rgb(2000), blackbody_rgb(15000)
    _check(warm[0] > warm[2] and cool[2] > cool[0], "blackbody colours: warm is red-heavy, cool blue-heavy")
    k = [_params("light_temperature", s)["kelvin"] for s in (-1.0, -0.5, 0.5, 1.0)]
    _check(k == sorted(k), "temperature rises with severity")


def test_camera_orbit_geometry() -> None:
    pos = np.array([0.659, 0.0, 1.61])
    quat = np.array([0.638, 0.3048, 0.3048, 0.638])  # the libero_10 agentview pose
    target = look_target(pos, quat, 0.9)
    p2, q2 = orbit_camera(pos, quat, target, 45.0)
    _check(np.allclose(look_target(p2, q2, 0.9), target, atol=1e-6), "the orbit keeps aiming at the pivot")
    _check(abs(np.linalg.norm(p2 - target) - np.linalg.norm(pos - target)) < 1e-9, "the orbit keeps the distance")
    _check(abs(p2[2] - pos[2]) < 1e-9, "the orbit keeps the height")
    p0, q0 = orbit_camera(pos, quat, target, 0.0)
    _check(np.allclose(p0, pos) and np.allclose(q0, quat / np.linalg.norm(quat)), "a zero orbit is the identity")
    _check(bool(in_frame(pos, quat, 45.0, target[None, :])[0]), "the pivot is in frame")
    behind = pos + 0.5 * (pos - target)
    _check(not bool(in_frame(pos, quat, 45.0, behind[None, :])[0]), "a point behind the camera is not in frame")


def test_language() -> None:
    for task in range(10):
        entry = PARAPHRASES[("libero_10", task)]
        _check(set(entry) == set(TIERS), "task %d needs every tier" % task)
        _check(all(len(v) >= 1 and all(isinstance(x, str) and x for x in v) for v in entry.values()),
               "task %d has an empty paraphrase" % task)
    tiers = [Language(s).tier() for s in (0.01, 0.25, 0.26, 0.5, 0.75, 1.0)]
    _check(tiers == [1, 1, 2, 2, 3, 4], "severity maps to tier ceil(4 s), got %s" % tiers)
    _check(_refused(paraphrase, "libero_90", 0, 1, 0), "an uncovered task must be refused, not passed through")


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok   %s" % name)
    print("ALL_PERTURBATION_TESTS_PASS")


if __name__ == "__main__":
    main()
