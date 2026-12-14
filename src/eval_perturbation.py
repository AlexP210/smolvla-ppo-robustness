# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Episode perturbations for evaluation, drawn so every checkpoint meets the same one in the same episode.

An evaluation condition is one perturbation from the training set (`ogpo_perturb.NAMES`: brightness, color_shift,
joint_damping), one split of the registry (seen or unseen), one level from 1 to 3, and one of two modes:

    upto   each episode draws its severity uniformly from 1 up to and including the level
    at     every episode uses exactly the level

An episode's draw is a function of the perturbation seed, the task and the episode index alone. It does not
depend on the checkpoint, the worker slot, the number of workers, or the other tasks in the run, so two
checkpoints evaluated under the same condition and seed see the same perturbation, at the same severity and
magnitude, in every episode. The magnitudes come from `perturbation_sample.episode_params`, so they lie in the
registry band of the drawn split and severity, and an episode that draws severity s under `upto` gets the same
magnitude as that episode under `at` level s. Brightness is always made darker, as in training
(`ogpo_perturb.EpisodePerturber`), because the registry bands were calibrated on the darker side.

Application reuses the training code unchanged: image perturbations through `ogpo_perturb.perturb_raw` on the
raw camera frames, joint damping through the workers' `reset_params` reset hook (`env_libero.install_reset_callback`).

Importable without a GPU or the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

try:
    from . import perturbation_sample as sample
    from . import perturbation_spec as ps
    from .ogpo_perturb import NAMES, perturb_raw, reset_params
except ImportError:
    import perturbation_sample as sample
    import perturbation_spec as ps
    from ogpo_perturb import NAMES, perturb_raw, reset_params

MODES = ("upto", "at")
SPLITS = ("seen", "unseen")
LEVELS = (1, 2, 3)
# LIBERO suites in a fixed order. libero_10 is first so that its task keys equal its task indices.
SUITES = ("libero_10", "libero_spatial", "libero_object", "libero_goal", "libero_90")
_SEVERITY_STREAM = 0x5EED0E  # keeps the severity draw apart from every other seeded stream in the repository
_EPISODES_PER_TASK_KEY = 100000  # episode indices per task in the magnitude key; far above any evaluation length


def task_key(suite: str, task_id: int) -> int:
    """A stable integer for one task, the same whatever position it holds in a run's task list."""
    if suite not in SUITES:
        raise ValueError("unknown suite %r; known suites are %s" % (suite, ", ".join(SUITES)))
    return SUITES.index(suite) * 1000 + int(task_id)


@dataclass(frozen=True)
class EvalPerturbation:
    name: str
    level: int
    mode: str = "upto"
    split: str = "seen"
    seed: int = 0

    def __post_init__(self):
        if self.name not in NAMES:
            raise ValueError("perturbation must be one of %s, got %r" % (", ".join(NAMES), self.name))
        if self.mode not in MODES:
            raise ValueError("mode must be one of %s, got %r" % (", ".join(MODES), self.mode))
        if self.split not in SPLITS:
            raise ValueError("split must be one of %s, got %r" % (", ".join(SPLITS), self.split))
        if self.level not in LEVELS:
            raise ValueError("level must be one of %s, got %r" % (LEVELS, self.level))

    @property
    def label(self) -> str:
        """Directory-safe name of the condition, e.g. brightness_upto_seen3 or joint_damping_at_seen2."""
        return "%s_%s_%s%d" % (self.name, self.mode, self.split, self.level)

    def severity(self, tkey: int, episode: int) -> int:
        if self.mode == "at":
            return self.level
        rng = np.random.default_rng([int(self.seed), _SEVERITY_STREAM, NAMES.index(self.name),
                                     SPLITS.index(self.split), int(self.level), int(tkey), int(episode)])
        return int(rng.integers(1, self.level + 1))

    def draw(self, tkey: int, episode: int) -> dict:
        """One episode's perturbation, in the form `ogpo_perturb` applies: name, severity and parameters."""
        severity = self.severity(tkey, episode)
        spec = {"schema": ps.SCHEMA, "name": self.name, "family": ps.REGISTRY[self.name]["family"],
                "split": self.split, "severity": severity}
        params = sample.episode_params(spec, int(tkey) * _EPISODES_PER_TASK_KEY + int(episode), int(self.seed))
        if self.name == "brightness":
            params["delta"] = -abs(params["delta"])
        return {"name": self.name, "severity": severity, "split": self.split, "params": params}

    def describe(self) -> dict:
        return {"perturbation": self.name, "mode": self.mode, "split": self.split, "level": self.level,
                "perturbation_seed": self.seed, "label": self.label}


def draws_for(perturbation: Optional[EvalPerturbation], tkeys: Sequence[int], episodes: Sequence[int]) -> List:
    """The draw of each worker: worker i runs episode `episodes[i]` of the task with key `tkeys[i]`."""
    if perturbation is None:
        return [None] * len(tkeys)
    return [perturbation.draw(k, e) for k, e in zip(tkeys, episodes)]


def arm(ve, draws) -> None:
    """Hand each worker the reset parameters of its next episode. Call before `ve.reset`."""
    ve.set_attr("reset_params", [reset_params(d) for d in draws])


def disarm(ve) -> None:
    """Return every worker to nominal resets."""
    ve.set_attr("reset_params", [None] * ve.num_envs)


def apply(raw: dict, draws) -> dict:
    """Apply each worker's image-stage draw to the raw camera frames; reset-stage and None draws pass through."""
    if all(d is None for d in draws):
        return raw
    return perturb_raw(raw, draws)


def record_fields(perturbation: Optional[EvalPerturbation], draw) -> dict:
    """Fields added to one episode record."""
    if perturbation is None:
        return {"perturbation": None}
    main = ps.main_param(draw["name"])
    return {"perturbation": draw["name"], "perturbation_mode": perturbation.mode,
            "perturbation_split": draw["split"], "perturbation_level": perturbation.level,
            "perturbation_seed": perturbation.seed, "perturbation_severity": draw["severity"],
            "perturbation_value": float(draw["params"][main]),
            "perturbation_params": {k: v for k, v in draw["params"].items()
                                    if isinstance(v, (int, float, bool, str)) or v is None}}


def add_cli_args(parser) -> None:
    """The same flags for every evaluation entry point."""
    parser.add_argument("--perturbation", choices=NAMES, default=None,
                        help="perturb every episode with this training perturbation; omit for nominal")
    level = parser.add_mutually_exclusive_group()
    level.add_argument("--perturb_upto", type=int, choices=LEVELS, default=None,
                       help="draw each episode's severity uniformly from 1 up to and including this level")
    level.add_argument("--perturb_at", type=int, choices=LEVELS, default=None,
                       help="use exactly this severity level in every episode")
    parser.add_argument("--perturb_split", choices=SPLITS, default="seen",
                        help="registry split the severities come from (default seen, the training split)")
    parser.add_argument("--perturbation_seed", type=int, default=0,
                        help="seed of the per-episode severity and magnitude draws")


def from_cli_args(args, error) -> Optional[EvalPerturbation]:
    """Build the condition from parsed flags; `error` is the parser's error function."""
    level = args.perturb_upto if args.perturb_upto is not None else args.perturb_at
    if args.perturbation is None:
        if level is not None:
            error("--perturb_upto/--perturb_at need --perturbation")
        return None
    if level is None:
        error("--perturbation needs --perturb_upto LEVEL or --perturb_at LEVEL")
    mode = "upto" if args.perturb_upto is not None else "at"
    return EvalPerturbation(args.perturbation, level, mode, args.perturb_split, args.perturbation_seed)
