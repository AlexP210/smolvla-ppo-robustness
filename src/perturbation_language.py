# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""The language perturbation: the policy reads a paraphrase of its instruction instead of the original.

It acts on the `task_descriptions` list of the dictionary that `adapt_observation` returns, the way
`perturbation_visual.perturb_images` acts on the camera tensors. Every paraphrase keeps the task the same, so the
simulator, the reward, and LIBERO's success check are untouched (see `paraphrases.py`).

The tier comes from the spec's severity band and the variant from a seeded draw, both through
`perturbation_sample`, so an episode reads the same paraphrase on every decision and in every batch layout.

Only LIBERO-10 has paraphrases. An instruction outside the table raises rather than passing through unchanged,
since an unchanged prompt would read as a policy that is robust to language.
"""

from __future__ import annotations

try:
    from . import paraphrases
    from . import perturbation_sample as sample
    from . import perturbation_spec as spec_module
except ImportError:
    import paraphrases
    import perturbation_sample as sample
    import perturbation_spec as spec_module

TEXT_KEY = "task_descriptions"


def _language_part(params):
    """The active language draw inside one episode's parameters, or None. A combined draw is searched."""
    if not params.get("active"):
        return None
    if params["name"] == spec_module.COMBINED:
        parts = [part for part in params["components"] if part["name"] == "language" and part.get("active")]
        return parts[0] if parts else None
    return params if params["name"] == "language" else None


def apply_params(instruction: str, params: dict) -> str:
    """The instruction one episode reads under its drawn parameters. Anything but an active language draw keeps it."""
    part = _language_part(params)
    if part is None:
        return instruction
    suite, task_id = paraphrases.task_of(instruction)
    return paraphrases.paraphrase(suite, task_id, int(part["tier"]), int(part["variant_draw"]))


def perturb_instructions(env_obs: dict, spec: dict, episode_ids, base_seed: int = 0) -> dict:
    """Return a copy of an observation dictionary whose instructions carry the perturbation.

    `episode_ids` has one id per row, in row order, as for `perturb_images`. Only `task_descriptions` is replaced,
    with a new list. The images, the states, and the input dictionary are not changed. An identity spec, or one
    without a language part, returns a copy with the original list.
    """
    spec = spec_module.validate_spec(spec)
    result = dict(env_obs)
    texts = env_obs.get(TEXT_KEY)
    if spec_module.is_identity(spec) or texts is None:
        return result
    ids = [int(episode_id) for episode_id in episode_ids]
    if len(texts) != len(ids):
        raise ValueError("%s has %d rows and %d episode ids were given" % (TEXT_KEY, len(texts), len(ids)))
    result[TEXT_KEY] = [apply_params(text, sample.episode_params(spec, episode_id, base_seed))
                        for text, episode_id in zip(texts, ids)]
    return result
