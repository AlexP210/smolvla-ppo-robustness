# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Per-episode training perturbations for OGPO: darker images, a color shift, or stiffer arm joints.

Each training episode is perturbed with probability `prob`. A perturbed episode gets one of `NAMES`, chosen
uniformly, at a seen severity chosen uniformly from 1 up to the severity named by `band` ("seen1", "seen2" or
"seen3"). Its magnitudes come from `perturbation_sample.episode_params`, so they lie in that severity's registry
band (`perturbation_spec`). Brightness is always made darker. Every draw comes from one seeded generator whose
state is saved with the training counters, so a resumed run continues the same sequence of draws.

The two image perturbations are applied to the raw camera frames, before they are stored in the replay buffer,
because the actor update re-encodes stored frames: the policy, the critic and the stored frames all see the same
perturbed image. Joint damping acts at reset, inside the simulator worker, through the worker's `reset_params`
(`env_libero.install_reset_callback`). With gymnasium's same-step autoreset an episode starts inside the step
that ends the previous one, so each worker always holds the parameters of its next episode: `Schedule` keeps
the current and the next draw of every environment.

Importable without a GPU or the simulator.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    from . import perturbation_sample as sample
    from . import perturbation_spec as ps
    from . import perturbation_visual as pv
except ImportError:
    import perturbation_sample as sample
    import perturbation_spec as ps
    import perturbation_visual as pv

NAMES = ("brightness", "color_shift", "joint_damping")
BANDS = {"seen1": 1, "seen2": 2, "seen3": 3}
CAMERAS = ("image", "image2")  # raw["pixels"] keys: main camera, then wrist camera
_STREAM = 0x5EED0  # separates this generator from the run's other seeded streams


class EpisodePerturber:
    """Draws one episode's perturbation at a time from a single seeded stream."""

    def __init__(self, prob: float, band: str, seed: int, state: dict = None):
        if not 0.0 <= prob <= 1.0:
            raise ValueError("perturbation probability must be in [0, 1], got %r" % (prob,))
        if band not in BANDS:
            raise ValueError("perturbation band must be one of %s, got %r" % (sorted(BANDS), band))
        self.prob, self.band, self.seed = float(prob), band, int(seed)
        self.rng = np.random.default_rng([self.seed, _STREAM])
        self.draws = 0
        if state is not None:
            self.rng.bit_generator.state = state["rng"]
            self.draws = int(state["draws"])

    def state(self) -> dict:
        """JSON-serializable state, saved with the training counters."""
        return {"rng": self.rng.bit_generator.state, "draws": self.draws}

    def draw(self):
        """The next episode's perturbation: None (nominal), or its name, severity and drawn parameters."""
        self.draws += 1
        # Draw all three numbers every time, so the sequence of choices does not depend on the outcomes.
        fire = self.rng.random() < self.prob
        name = NAMES[int(self.rng.integers(len(NAMES)))]
        severity = int(self.rng.integers(1, BANDS[self.band] + 1))
        if not fire:
            return None
        spec = {"schema": ps.SCHEMA, "name": name, "family": ps.REGISTRY[name]["family"], "split": "seen",
                "severity": severity}
        params = sample.episode_params(spec, self.draws, self.seed)
        if name == "brightness":
            params["delta"] = -abs(params["delta"])
        return {"name": name, "severity": severity, "params": params}


def stage(pert) -> str:
    return None if pert is None else ps.REGISTRY[pert["name"]]["stage"]


def reset_params(pert):
    """What a worker's reset hook should apply for this episode: the parameters of a reset-stage draw, else None."""
    return pert["params"] if stage(pert) == "reset" else None


def summary(pert) -> dict:
    """A small record for the episode log."""
    if pert is None:
        return {"perturbation": None}
    main = ps.main_param(pert["name"])
    return {"perturbation": pert["name"], "perturbation_severity": pert["severity"],
            "perturbation_value": float(pert["params"][main])}


def perturb_raw(raw: dict, perts) -> dict:
    """Apply each row's image-stage draw to the raw camera frames. Returns a new dictionary; `raw` is not changed.

    Rows whose draw is None or acts at reset keep their frames. The frames are uint8 [B, H, W, C] arrays under
    raw["pixels"]; each perturbed frame is converted to [0, 1], perturbed as `perturbation_visual` does for the
    policy input, and rounded back to uint8.
    """
    rows = [i for i, pert in enumerate(perts) if stage(pert) == "image"]
    if not rows:
        return raw
    pixels = dict(raw["pixels"])
    for camera_index, key in enumerate(CAMERAS):
        frames = np.array(pixels[key], copy=True)
        for i in rows:
            image = torch.from_numpy(frames[i]).permute(2, 0, 1).to(torch.float32) / 255.0
            image = pv.apply_params(image, perts[i]["params"], camera_index)
            frames[i] = (image * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
        pixels[key] = frames
    return dict(raw, pixels=pixels)


class Schedule:
    """The current and the next draw of every environment, and the reset parameters each worker must hold."""

    def __init__(self, perturber: EpisodePerturber, n_envs: int):
        self.perturber = perturber
        self.current = [perturber.draw() for _ in range(n_envs)]
        self.next = [None] * n_envs

    def worker_params(self, which: str):
        return [reset_params(pert) for pert in getattr(self, which)]

    def arm_next(self):
        """Draw every environment's next episode. Call after the current episodes have been reset."""
        self.next = [self.perturber.draw() for _ in self.current]

    def advance(self, rows) -> bool:
        """Environments in `rows` started a new episode: it is their next draw, and a new next draw is made."""
        for i in rows:
            self.current[i] = self.next[i]
            self.next[i] = self.perturber.draw()
        return len(rows) > 0
