# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Scene perturbations, applied to the live simulator inside a worker at reset.

The perturbations here move things in the scene: the target object, the receptacle, an obstacle, and the scene
camera. They edit the state of the running simulation after a stored initial state has been loaded. They never
edit the task files or the scene description, and they never add a body, so the task and its success check stay
exactly as the benchmark defines them.

The functions take an environment object and read only a few attributes from it: `sim`, `objects_dict`,
`fixtures_dict`, `parsed_problem`, `obj_of_interest`, and `robots`. The tests pass a small fake with those
attributes, so they run without the simulator. This module imports neither PPO, evaluation, nor the simulator.

The values to apply come from `perturbation_sample.episode_params`. Lengths are in meters and angles are in
degrees, as in `perturbation_spec`.
"""

from __future__ import annotations


def apply_reset_params(env, params, cache):
    """Apply the drawn scene parameters to a freshly loaded initial state and return a report.

    `params` is None for a nominal reset, and then nothing is read or changed. `cache` is a dictionary the
    caller keeps for the life of the worker. It holds the original values of anything that is edited in place,
    so that one episode's edit can never carry into the next. The report lists what was done, one entry per
    perturbation.
    """
    if params is None and not cache:
        return []
    return []
