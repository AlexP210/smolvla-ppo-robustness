# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""The perturbation specification, `perturbation_v1`, shared by training, evaluation, and the sampler.

This module only describes perturbations. It does not apply them, it does not draw random numbers, and it does
not import PPO, evaluation, the simulator, or PyTorch. Other code reads a spec and decides what to do with it.

Every perturbation has one magnitude scale that starts at nominal (zero change) and grows. The scale is cut
into two parts:

    seen    the mild middle of the scale, used when training with perturbations
    unseen  the extreme end beyond the seen limit, held out to test whether a policy generalizes

Each part is cut into three severity bands. Seen severity 3 ends where unseen severity 1 begins, so the six
levels form one increasing ladder. The seen and unseen ranges never overlap, which means a policy trained on
seen perturbations has not observed any unseen magnitude.

Lengths are in meters, angles are in degrees, and image values are on the [0, 1] scale that the policy
preprocessor receives. A "signed" parameter can go in either direction (dimmer or brighter, lower or higher
contrast), so its range describes the absolute value and the sampler chooses the sign.
"""

from __future__ import annotations

SCHEMA = "perturbation_v1"
SPLITS = ("nominal", "seen", "unseen")
FAMILIES = ("visual", "spatial")
SEVERITIES = (0, 1, 2, 3)
RANDOMNESS = ("episode", "observation")

# Where in the pipeline a perturbation is applied. "image" runs on the camera tensors after the LIBERO
# processor. "reset" runs inside the simulator worker after the stored initial state is loaded.
STAGES = ("image", "reset")

CM = 0.01
MAX_SHIFT_M = 0.10  # no object is moved farther than this, whatever the severity


def _bands(seen, unseen):
    """Pair the three seen bands and the three unseen bands of one parameter."""
    return {"seen": tuple(seen), "unseen": tuple(unseen)}


# One entry per perturbation name. `params` maps a parameter name to its bands per split. The first parameter
# listed is the main one: the monotonic and non-overlap checks use it, and it is the one a short spec sets.
# `descending` is True when a smaller value is a stronger perturbation (the obstacle gets closer to the path).
REGISTRY = {
    "brightness": {
        "family": "visual", "stage": "image", "randomness": "episode", "descending": False,
        "params": {
            "delta": {"signed": True, **_bands(
                [(0.02, 0.05), (0.05, 0.08), (0.08, 0.12)],
                [(0.12, 0.20), (0.20, 0.30), (0.30, 0.40)])},
        },
    },
    "contrast": {
        "family": "visual", "stage": "image", "randomness": "episode", "descending": False,
        "params": {
            # The contrast factor is 1 + delta, so a negative delta lowers contrast.
            "delta": {"signed": True, **_bands(
                [(0.03, 0.08), (0.08, 0.14), (0.14, 0.20)],
                [(0.20, 0.35), (0.35, 0.50), (0.50, 0.65)])},
        },
    },
    "color_shift": {
        "family": "visual", "stage": "image", "randomness": "episode", "descending": False,
        "params": {
            # Spread of the per-channel gains around 1. The hue direction is drawn by the sampler.
            "spread": {"signed": False, **_bands(
                [(0.02, 0.04), (0.04, 0.06), (0.06, 0.08)],
                [(0.08, 0.14), (0.14, 0.20), (0.20, 0.28)])},
        },
    },
    "gaussian_noise": {
        "family": "visual", "stage": "image", "randomness": "observation", "descending": False,
        "params": {
            "sigma": {"signed": False, **_bands(
                [(0.005, 0.01), (0.01, 0.02), (0.02, 0.03)],
                [(0.03, 0.05), (0.05, 0.08), (0.08, 0.12)])},
        },
    },
    "distractor_burst": {
        "family": "visual", "stage": "image", "randomness": "episode", "descending": False,
        "params": {
            # Fraction of the image covered by each patch, and how many decisions in a row the burst lasts.
            "area_fraction": {"signed": False, **_bands(
                [(0.01, 0.02), (0.02, 0.03), (0.03, 0.05)],
                [(0.05, 0.08), (0.08, 0.12), (0.12, 0.16)])},
            "burst_length": {"signed": False, "integer": True, **_bands(
                [(2, 2), (3, 3), (4, 4)],
                [(5, 5), (6, 6), (8, 8)])},
        },
    },
    "camera_pose": {
        "family": "visual", "stage": "reset", "randomness": "episode", "descending": False,
        "params": {
            # Offset of the scene camera, in a random direction, and a turn about the vertical axis.
            "offset_m": {"signed": False, **_bands(
                [(0.5 * CM, 1 * CM), (1 * CM, 2 * CM), (2 * CM, 3 * CM)],
                [(3 * CM, 4 * CM), (4 * CM, 5 * CM), (5 * CM, 6 * CM)])},
            "yaw_deg": {"signed": True, **_bands(
                [(1, 2), (2, 4), (4, 6)],
                [(6, 9), (9, 12), (12, 16)])},
        },
    },
    "target_shift": {
        "family": "spatial", "stage": "reset", "randomness": "episode", "descending": False,
        "params": {
            "distance_m": {"signed": False, **_bands(
                [(0.5 * CM, 1.5 * CM), (1.5 * CM, 2.5 * CM), (2.5 * CM, 4 * CM)],
                [(4 * CM, 6 * CM), (6 * CM, 8 * CM), (8 * CM, MAX_SHIFT_M)])},
        },
    },
    "receptacle_shift": {
        "family": "spatial", "stage": "reset", "randomness": "episode", "descending": False,
        "params": {
            "distance_m": {"signed": False, **_bands(
                [(0.5 * CM, 1.5 * CM), (1.5 * CM, 2.5 * CM), (2.5 * CM, 4 * CM)],
                [(4 * CM, 6 * CM), (6 * CM, 8 * CM), (8 * CM, MAX_SHIFT_M)])},
        },
    },
    "obstacle": {
        "family": "spatial", "stage": "reset", "randomness": "episode", "descending": True,
        "params": {
            # Sideways distance of the obstacle from the gripper to target line. Smaller blocks more.
            "lateral_offset_m": {"signed": False, **_bands(
                [(8 * CM, 10 * CM), (6 * CM, 8 * CM), (4 * CM, 6 * CM)],
                [(2 * CM, 4 * CM), (1 * CM, 2 * CM), (0.0, 1 * CM)])},
        },
    },
}

# Names that may be redrawn on every decision instead of once per episode. Reset stage perturbations act once
# at reset, so they cannot change during an episode.
OBSERVATION_LEVEL_NAMES = ("brightness", "contrast", "color_shift", "gaussian_noise")


def main_param(name):
    """Name of the first parameter of a perturbation, the one that carries its strength."""
    return next(iter(REGISTRY[name]["params"]))


def band(name, param, split, severity):
    """The (low, high) range of one parameter for one split and one severity from 1 to 3."""
    if name not in REGISTRY:
        raise ValueError("unknown perturbation name %r" % (name,))
    entry = REGISTRY[name]["params"].get(param)
    if entry is None:
        raise ValueError("%s has no parameter %r" % (name, param))
    if split not in ("seen", "unseen"):
        raise ValueError("only seen and unseen have ranges, got split %r" % (split,))
    if severity not in (1, 2, 3):
        raise ValueError("severity must be 1, 2, or 3 to have a range, got %r" % (severity,))
    return entry[split][severity - 1]
