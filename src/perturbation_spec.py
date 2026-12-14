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

import json

SCHEMA = "perturbation_v1"
SPLITS = ("nominal", "seen", "unseen")
FAMILIES = ("visual", "spatial", "dynamics", "language")
SEVERITIES = (0, 1, 2, 3)
RANDOMNESS = ("episode", "observation")

# A combined spec applies several perturbations in one episode. It carries a list of ordinary specs, called
# components, and every component must use the same split as the combined spec itself.
COMBINED = "combined"

# Where in the pipeline a perturbation is applied. "image" runs on the camera tensors after the LIBERO
# processor. "reset" runs inside the simulator worker after the stored initial state is loaded.
STAGES = ("image", "reset", "instruction")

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
            # Seen tops at 90 / 75 / 60 % of the base success rate, from a severity sweep of the darker side.
            "delta": {"signed": True, **_bands(
                [(0.02, 0.10), (0.10, 0.125), (0.125, 0.14)],
                [(0.14, 0.20), (0.20, 0.30), (0.30, 0.40)])},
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
            # Seen tops at 90 / 75 / 60 % of the base success rate, from a severity sweep of the base policy on
            # LIBERO-10 tasks 0, 2 and 5. Above 1 the weakest gain is negative and the clamp turns that channel off.
            "spread": {"signed": False, **_bands(
                [(0.10, 0.60), (0.60, 0.76), (0.76, 1.50)],
                [(1.50, 2.00), (2.00, 2.50), (2.50, 3.00)])},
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
    # Blur, mass, damping, and language: see docs/PERTURBATIONS_BLUR_DYNAMICS_LANGUAGE.md for units and ranges.
    "blur": {
        "family": "visual", "stage": "image", "randomness": "episode", "descending": False,
        "params": {
            "sigma_px": {"signed": False, **_bands(
                [(0.15, 0.30), (0.30, 0.45), (0.45, 0.60)],
                [(0.60, 1.00), (1.00, 1.50), (1.50, 2.00)])},
        },
    },
    "object_mass_heavy": {
        "family": "dynamics", "stage": "reset", "randomness": "episode", "descending": False,
        "params": {
            "factor": {"signed": False, **_bands(
                [(1.10, 1.40), (1.40, 1.80), (1.80, 2.50)],
                [(2.50, 6.00), (6.00, 15.0), (15.0, 40.0)])},
        },
    },
    "object_mass_light": {
        "family": "dynamics", "stage": "reset", "randomness": "episode", "descending": True,
        "params": {
            "factor": {"signed": False, **_bands(
                [(0.50, 0.80), (0.30, 0.50), (0.10, 0.30)],
                [(0.03, 0.10), (0.01, 0.03), (0.001, 0.01)])},
        },
    },
    "joint_damping": {
        "family": "dynamics", "stage": "reset", "randomness": "episode", "descending": False,
        "params": {
            # Seen tops at 90 / 75 / 60 % of the base success rate, from a severity sweep.
            "factor": {"signed": False, **_bands(
                [(1.5, 50.0), (50.0, 75.0), (75.0, 135.0)],
                [(135.0, 250.0), (250.0, 500.0), (500.0, 1000.0)])},
        },
    },
    "language": {
        "family": "language", "stage": "instruction", "randomness": "episode", "descending": False,
        "params": {
            # One tier per severity; see paraphrases.py for what each tier changes.
            "tier": {"signed": False, "integer": True, **_bands(
                [(1, 1), (2, 2), (3, 3)],
                [(4, 4), (5, 5), (6, 6)])},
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


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_params(name, split, severity, params):
    """Reject a fixed parameter that is unknown, not a number, or outside the range of its split and severity.

    A fixed value must sit in its own band. Accepting an extreme value under the seen split would let a run
    train on a magnitude that the evaluation treats as unseen, which is the leak the split exists to prevent.
    """
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object, got %r" % (type(params).__name__,))
    for param, value in params.items():
        if param not in REGISTRY[name]["params"]:
            raise ValueError("%s has no parameter %r" % (name, param))
        if not _is_number(value):
            raise ValueError("parameter %s of %s must be a number, got %r" % (param, name, value))
        if split == "nominal" or severity == 0:
            raise ValueError("an identity spec must have empty params, got %r" % (param,))
        low, high = band(name, param, split, severity)
        if not low <= abs(value) <= high:
            raise ValueError("parameter %s of %s is %r, outside the %s severity %d range %r"
                             % (param, name, value, split, severity, (low, high)))
        if not REGISTRY[name]["params"][param]["signed"] and value < 0:
            raise ValueError("parameter %s of %s cannot be negative" % (param, name))


def validate_spec(document):
    """Check one perturbation_v1 document and return a normalized copy with the defaults filled in.

    Unknown keys are dropped, since a reader of a shared schema ignores keys it does not know. The probability
    defaults to 1 and the randomness level defaults to the one the registry lists for that name.
    """
    if not isinstance(document, dict):
        raise ValueError("a perturbation spec must be a JSON object")
    if document.get("schema") != SCHEMA:
        raise ValueError("schema must be %r, got %r" % (SCHEMA, document.get("schema")))

    name = document.get("name")
    if name == COMBINED:
        return _validate_combined(document)
    if name not in REGISTRY:
        raise ValueError("unknown perturbation name %r" % (name,))

    family = document.get("family")
    if family != REGISTRY[name]["family"]:
        raise ValueError("%s is a %s perturbation, got family %r" % (name, REGISTRY[name]["family"], family))

    # Exactly one split, as a plain string. A list or a joined string naming both seen and unseen is refused.
    split = document.get("split")
    if not isinstance(split, str) or split not in SPLITS:
        raise ValueError("split must be exactly one of %s, got %r" % (", ".join(SPLITS), split))

    severity = document.get("severity")
    if isinstance(severity, bool) or severity not in SEVERITIES:
        raise ValueError("severity must be one of %s, got %r" % (SEVERITIES, severity))

    probability = document.get("probability", 1.0)
    if not _is_number(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be a number in [0, 1], got %r" % (probability,))

    randomness = document.get("randomness", REGISTRY[name]["randomness"])
    if randomness not in RANDOMNESS:
        raise ValueError("randomness must be one of %s, got %r" % (RANDOMNESS, randomness))
    if randomness == "observation" and name not in OBSERVATION_LEVEL_NAMES:
        raise ValueError("%s acts once at reset, so its randomness cannot be observation" % name)

    params = document.get("params", {})
    _check_params(name, split, severity, params)

    return {
        "schema": SCHEMA, "name": name, "family": family, "split": split, "severity": severity,
        "probability": float(probability), "randomness": randomness, "params": dict(params),
    }


def _validate_combined(document):
    """Check a combined spec. Its components are validated as ordinary specs and may not be combined again."""
    if document.get("family") != COMBINED:
        raise ValueError("a combined spec must have family %r, got %r" % (COMBINED, document.get("family")))
    split = document.get("split")
    if not isinstance(split, str) or split not in SPLITS:
        raise ValueError("split must be exactly one of %s, got %r" % (", ".join(SPLITS), split))
    severity = document.get("severity")
    if isinstance(severity, bool) or severity not in SEVERITIES:
        raise ValueError("severity must be one of %s, got %r" % (SEVERITIES, severity))
    probability = document.get("probability", 1.0)
    if not _is_number(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be a number in [0, 1], got %r" % (probability,))
    if document.get("params"):
        raise ValueError("a combined spec has no params of its own, set them on its components")

    components = document.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("a combined spec needs a non-empty list of components")
    checked = []
    for component in components:
        if isinstance(component, dict) and component.get("name") == COMBINED:
            raise ValueError("a combined spec cannot contain another combined spec")
        checked.append(validate_spec(component))
        if checked[-1]["split"] != split:
            raise ValueError("every component must use the split of the combined spec (%s), got %s for %s"
                             % (split, checked[-1]["split"], checked[-1]["name"]))
    return {
        "schema": SCHEMA, "name": COMBINED, "family": COMBINED, "split": split, "severity": severity,
        "probability": float(probability), "randomness": "episode", "params": {}, "components": checked,
    }


def load_spec(path):
    """Read a perturbation_v1 file and return the validated spec."""
    with open(path, encoding="utf-8") as handle:
        return validate_spec(json.load(handle))


def save_spec(spec, path):
    """Validate a spec and write it as JSON. A spec that would not load back is never written."""
    document = validate_spec(spec)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")


def is_identity(spec):
    """True when applying this spec changes neither the observation nor the simulator state.

    The nominal split and severity zero are both the identity, whatever the probability or the params say. This
    is the rule that lets one code path run nominal and perturbed episodes with no special case.
    """
    spec = validate_spec(spec)
    if spec["split"] == "nominal" or spec["severity"] == 0:
        return True
    if spec["name"] == COMBINED:
        return all(is_identity(component) for component in spec["components"])
    return False


def identity_spec():
    """The one canonical identity spec, which every identity spec normalizes to."""
    return {"schema": SCHEMA, "name": "brightness", "family": "visual", "split": "nominal", "severity": 0,
            "probability": 1.0, "randomness": "episode", "params": {}}


def normalized(spec):
    """Validate a spec and map every identity spec to the same canonical identity, so they compare equal."""
    spec = validate_spec(spec)
    if is_identity(spec):
        return identity_spec()
    return spec
