# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Seeded draws of perturbation parameters.

A spec says how strong a perturbation is. This module turns a spec into the numbers that one episode uses, such
as the sign of a brightness change or the direction of an object shift. It does not apply anything and it does
not import PPO, evaluation, the simulator, or PyTorch.

Every draw comes from its own `SeedSequence`. The key is the perturbation seed, a domain tag, the name, the
severity, the split, the episode id, and for observation level draws the decision index. Three consequences
follow from that key.

The same key always gives the same numbers, so two checkpoints evaluated on one scenario see the same
perturbation. A seen draw and an unseen draw at the same severity differ, because the split is in the key. And
the stream is separate from the environment reset seeds and the policy noise in `eval_noise.py`, because the
domain tags here (3 and above) are different from theirs (1 and 2). No draw touches the global NumPy or PyTorch
generators, so adding a perturbation cannot change how the policy samples its actions.

The episode id is the same identity that `eval_noise.py` uses, so a given episode gets the same perturbation
whatever the batch layout is.
"""

from __future__ import annotations

import zlib

import numpy as np

try:
    from . import perturbation_spec as spec_module
except ImportError:
    import perturbation_spec as spec_module

EPISODE_DOMAIN = 3
OBSERVATION_DOMAIN = 4
_PARAMS_PURPOSE = 1
_SPLIT_CODES = {"nominal": 0, "seen": 1, "unseen": 2}

# The distractor burst starts somewhere in the first part of an episode, so that it can fall on the approach
# and not only on the final seconds.
BURST_START_WINDOW = 100


def _key(base_seed, domain, purpose, spec, episode_id, salt=0):
    """The integer list that identifies one stream of draws."""
    return [int(base_seed), int(domain), int(purpose), zlib.crc32(spec["name"].encode("utf-8")),
            int(spec["severity"]), _SPLIT_CODES[spec["split"]], int(episode_id), int(salt)]


def _generator(key):
    return np.random.default_rng(np.random.SeedSequence(key))


def _draw_value(rng, name, param, split, severity):
    """One value of one parameter, uniform in its band, with a random sign when the parameter is signed."""
    entry = spec_module.REGISTRY[name]["params"][param]
    low, high = spec_module.band(name, param, split, severity)
    if entry.get("integer"):
        return int(rng.integers(int(low), int(high) + 1))
    value = float(rng.uniform(low, high))
    if entry["signed"] and rng.random() < 0.5:
        value = -value
    return value


def _draw_values(rng, spec):
    """All parameters of one non-combined spec. A parameter set in the spec is kept as it is."""
    name, split, severity = spec["name"], spec["split"], spec["severity"]
    values = {}
    for param in spec_module.REGISTRY[name]["params"]:
        # Draw in a fixed order even when a value is fixed, so fixing one parameter does not move the others.
        drawn = _draw_value(rng, name, param, split, severity)
        values[param] = spec["params"].get(param, drawn)

    if name == "color_shift":
        # A zero-mean direction in RGB scaled to the spread, so the shift changes hue and not overall brightness.
        direction = rng.normal(size=3)
        direction -= direction.mean()
        direction /= np.abs(direction).max()
        values["gains"] = [float(1.0 + values["spread"] * u) for u in direction]
    elif name == "distractor_burst":
        values["start_decision"] = int(rng.integers(0, BURST_START_WINDOW))
        values["center"] = [float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8))]
        values["color"] = [float(c) for c in rng.uniform(0.0, 1.0, size=3)]
    elif name == "camera_pose":
        values["direction_rad"] = float(rng.uniform(0.0, 2.0 * np.pi))
    elif name in ("target_shift", "receptacle_shift"):
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        values["angle_rad"] = angle
        values["dx_m"] = float(values["distance_m"] * np.cos(angle))
        values["dy_m"] = float(values["distance_m"] * np.sin(angle))
    elif name == "obstacle":
        values["side"] = 1 if rng.random() < 0.5 else -1
    return values


def episode_params(spec, episode_id, base_seed=0, salt=0):
    """The parameters one episode uses, drawn once for the whole episode.

    Returns a plain dictionary, so it can be written into an episode record. `active` is False for an identity
    spec, in which case nothing else is drawn.
    """
    spec = spec_module.validate_spec(spec)
    if spec_module.is_identity(spec):
        return {"name": spec["name"], "split": spec["split"], "severity": spec["severity"], "active": False}

    if spec["name"] == spec_module.COMBINED:
        parts = [episode_params(component, episode_id, base_seed, salt=index + 1)
                 for index, component in enumerate(spec["components"])]
        return {"name": spec["name"], "split": spec["split"], "severity": spec["severity"],
                "active": True, "components": parts}

    rng = _generator(_key(base_seed, EPISODE_DOMAIN, _PARAMS_PURPOSE, spec, episode_id, salt))
    values = _draw_values(rng, spec)
    return dict({"name": spec["name"], "split": spec["split"], "severity": spec["severity"], "active": True},
                **values)
