# Copyright 2026 the course project authors.
#
# Licensed under the Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE file at the
# root of this repository or at http://www.apache.org/licenses/LICENSE-2.0
"""Dynamics perturbations, applied to the live simulator inside a worker at reset.

These change the physics of the scene, not where things are: the mass of the objects the robot handles and the
damping of the arm joints. Like the scene perturbations they edit the running simulation after a stored initial
state has been loaded and before the settle steps, so objects settle under the changed physics before the policy
sees the first frame. They never edit the task files or the scene description.

Every edit scales the simulator's own value by a factor, starting from the original value, which is cached the
first time. `perturbation_scene` restores the cache at the start of every reset, so factors never compound
across episodes. Within one reset a second edit of the same field also starts from the original, so if a
combined spec holds both mass perturbations, the later one wins.

The functions take an environment object and read only `sim`, `objects_dict`, and `obj_body_id` from it. The
tests pass a small fake with those attributes, so they run without the simulator. This module imports neither
PPO, evaluation, nor the simulator.
"""

from __future__ import annotations

import numpy as np

# The two mass perturbations differ only in which side of 1 their factor lies on.
MASS_NAMES = ("object_mass_heavy", "object_mass_light")
# The seven arm joints of the Panda in LIBERO. The gripper fingers are named differently and are left alone.
ARM_JOINT_PREFIX = "robot0_joint"
# The model fields an edit here may change, so that the restore in `perturbation_scene` knows them.
FIELDS = ("body_mass", "body_inertia", "dof_damping")


def object_bodies(env):
    """Every body of every movable object: the object's root and the bodies under it.

    An object's mass can sit on child bodies as well as its root, so scaling only the root would leave part of
    a composite object at its old mass.
    """
    model = env.sim.model
    roots = {int(env.obj_body_id[name]) for name in env.objects_dict}
    parent = np.asarray(model.body_parentid)
    bodies = []
    for body in range(int(model.nbody)):
        ancestor = body
        while ancestor != 0 and ancestor not in roots:
            ancestor = int(parent[ancestor])
        if ancestor in roots:
            bodies.append(body)
    return bodies


def arm_dofs(env):
    """The degree of freedom index of each arm joint."""
    model = env.sim.model
    return [int(model.jnt_dofadr[joint]) for joint in range(int(model.njnt))
            if (model.joint_id2name(joint) or "").startswith(ARM_JOINT_PREFIX)]


def _scale(model, field, index, factor, cache):
    """Set one entry of a model field to its original value times `factor`, caching the original first."""
    key = ("field", field, int(index))
    values = getattr(model, field)
    cache.setdefault(key, np.array(values[index], dtype=float, copy=True))
    values[index] = cache[key] * factor


def restore_field(model, key, original):
    """Put back one cached entry. `key` is ("field", field name, index), as `_scale` writes it."""
    _, field, index = key
    if field not in FIELDS:
        raise ValueError("unknown cached field %r" % (field,))
    getattr(model, field)[index] = original


def _skip(part, reason):
    return {"name": part["name"], "applied": False, "reason": reason}


def _object_mass(env, part, cache):
    """Scale the mass and the inertia of every movable object by the same factor.

    Scaling both keeps each object a consistent rigid body: the same shape and mass distribution, only heavier
    or lighter. Fixtures (cabinets, stoves, racks) and the robot are not changed.
    """
    bodies = object_bodies(env)
    if not bodies:
        return _skip(part, "the scene has no movable object")
    factor = float(part["factor"])
    model = env.sim.model
    for body in bodies:
        _scale(model, "body_mass", body, factor, cache)
        _scale(model, "body_inertia", body, factor, cache)
    return {"name": part["name"], "applied": True, "factor": factor, "bodies": len(bodies)}


def _joint_damping(env, part, cache):
    """Scale the damping of the seven arm joints. The controller is unchanged and has to work against it."""
    dofs = arm_dofs(env)
    if not dofs:
        return _skip(part, "no joint is named %s*" % ARM_JOINT_PREFIX)
    factor = float(part["factor"])
    for dof in dofs:
        _scale(env.sim.model, "dof_damping", dof, factor, cache)
    return {"name": part["name"], "applied": True, "factor": factor, "dofs": len(dofs)}


HANDLERS = {"object_mass_heavy": _object_mass, "object_mass_light": _object_mass, "joint_damping": _joint_damping}
# Physics first, so that any object the scene perturbations move afterwards settles under the changed masses.
ORDER = ("object_mass_heavy", "object_mass_light", "joint_damping")
