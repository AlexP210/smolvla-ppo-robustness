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

import numpy as np

try:
    from . import perturbation_dynamics as dynamics
    from .perturbation_spec import COMBINED, MAX_SHIFT_M
except ImportError:
    import perturbation_dynamics as dynamics
    from perturbation_spec import COMBINED, MAX_SHIFT_M

# A moved object must stay at least this far, in the table plane, from every other object. The grocery items in
# the LIBERO tasks are a few centimeters wide, so this keeps a shifted object from starting inside a neighbor.
CLEARANCE_M = 0.06
# Coarse limit on where an object may be placed, in meters from the table center, so a shift cannot push an
# object off the table edge.
WORKSPACE_LIMIT_M = 0.45
# A shift that lands on a neighbor is tried again in a direction turned by a multiple of 45 degrees, at the same
# distance, so a blocked draw does not need a second random number and the result stays reproducible.
CANDIDATE_TURNS = 8
# An obstacle must rest on the same surface as the target, so only objects whose height is within this distance
# of the target's height are used. Objects on a shelf or stacked on others are left where they are.
SURFACE_TOLERANCE_M = 0.03
# An obstacle is a whole grocery item dropped into the scene, and some of them are large. It must start at least
# this far from the target so that it does not knock the target out of place while it settles. A rendered check
# showed that a carton dropped 0.08 m from a can pushed the can about 0.1 m.
OBSTACLE_TARGET_CLEARANCE_M = 0.10
# Where along the line from the gripper to the target the obstacle goes, as a fraction of that line. The middle
# is tried first, then others, if the middle is taken.
LINE_FRACTIONS = (0.5, 0.4, 0.6, 0.3, 0.7)

# The scene camera that produces the main image the policy sees.
CAMERA_NAME = "agentview"

SCENE_ORDER = dynamics.ORDER + ("target_shift", "receptacle_shift", "obstacle", "camera_pose")


def goal_names(env):
    """The target object and the receptacle named by the first goal of the task, from the parsed task file.

    A goal looks like `["in", "alphabet_soup_1", "basket_1_contain_region"]`. The second item is the object to
    move. The third names a region of the receptacle, and the receptacle is the object whose name starts that
    region name. Either value is None when the goal does not name one.
    """
    goals = env.parsed_problem["goal_state"]
    if not goals:
        return None, None
    goal = goals[0]
    target = goal[1] if len(goal) > 1 else None
    receptacle = None
    if len(goal) > 2:
        known = list(env.objects_dict) + list(env.fixtures_dict)
        owners = [name for name in known if goal[2] == name or goal[2].startswith(name + "_")]
        receptacle = max(owners, key=len) if owners else None
    return target, receptacle


def _object_xy(env, name):
    return np.asarray(env.sim.data.get_joint_qpos(env.objects_dict[name].joints[-1])[:2], dtype=float)


def _neighbor_xy(env, name):
    """Table plane positions of every free object except the one being moved."""
    return [_object_xy(env, other) for other in env.objects_dict if other != name and env.objects_dict[other].joints]


def _is_clear(xy, neighbors):
    if np.abs(xy).max() > WORKSPACE_LIMIT_M:
        return False
    return all(np.linalg.norm(xy - other) >= CLEARANCE_M for other in neighbors)


def _skip(part, reason, **extra):
    return dict({"name": part["name"], "applied": False, "reason": reason}, **extra)


def _shift_free_object(env, name, dx, dy):
    """Move one free object in the table plane. Height and orientation are kept and its velocity is zeroed."""
    distance = min(float(np.hypot(dx, dy)), MAX_SHIFT_M)
    angle = float(np.arctan2(dy, dx))
    start = _object_xy(env, name)
    neighbors = _neighbor_xy(env, name)
    for turn in range(CANDIDATE_TURNS):
        direction = angle + turn * np.pi / 4.0
        goal = start + distance * np.array([np.cos(direction), np.sin(direction)])
        if _is_clear(goal, neighbors):
            joint = env.objects_dict[name].joints[-1]
            qpos = np.array(env.sim.data.get_joint_qpos(joint), dtype=float)
            qpos[:2] = goal
            env.sim.data.set_joint_qpos(joint, qpos)
            env.sim.data.set_joint_qvel(joint, np.zeros(6))
            return True, {"moved_m": distance, "turns": turn, "from": start.tolist(), "to": goal.tolist()}
    return False, {}


def _shift_fixture(env, name, dx, dy, cache):
    """Move a fixture by editing its body position. The original is cached so the next reset can restore it."""
    body = env.sim.model.body_name2id(env.fixtures_dict[name].root_body)
    original = np.array(env.sim.model.body_pos[body], dtype=float)
    cache.setdefault(("body", body), original)
    distance = min(float(np.hypot(dx, dy)), MAX_SHIFT_M)
    scale = distance / float(np.hypot(dx, dy)) if np.hypot(dx, dy) > 0 else 0.0
    goal = original[:2] + scale * np.array([dx, dy])
    if np.abs(goal).max() > WORKSPACE_LIMIT_M:
        return False, {}
    env.sim.model.body_pos[body][:2] = goal
    return True, {"moved_m": distance, "turns": 0, "from": original[:2].tolist(), "to": goal.tolist()}


def _restore_edits(env, cache):
    """Undo in-place edits from an earlier episode so that no shift carries over into the next one."""
    restored = False
    for key, original in list(cache.items()):
        if key[0] == "body":
            env.sim.model.body_pos[key[1]] = original
            restored = True
        elif key[0] == "camera":
            env.sim.model.cam_pos[key[1]] = original[0]
            env.sim.model.cam_quat[key[1]] = original[1]
            restored = True
        elif key[0] == "field":
            dynamics.restore_field(env.sim.model, key, original)
            restored = True
        del cache[key]
    if restored:
        env.sim.forward()


def _shift_named(env, name, part, cache):
    if name is None:
        return _skip(part, "the task names no such object")
    if name in env.objects_dict and env.objects_dict[name].joints:
        moved, detail = _shift_free_object(env, name, part["dx_m"], part["dy_m"])
    elif name in env.fixtures_dict:
        moved, detail = _shift_fixture(env, name, part["dx_m"], part["dy_m"], cache)
    else:
        return _skip(part, "%s cannot be moved" % name, object=name)
    if not moved:
        return _skip(part, "no clear place within the bound", object=name)
    return dict({"name": part["name"], "applied": True, "object": name}, **detail)


def _target_shift(env, part, cache):
    target, _ = goal_names(env)
    return _shift_named(env, target, part, cache)


def _receptacle_shift(env, part, cache):
    _, receptacle = goal_names(env)
    return _shift_named(env, receptacle, part, cache)


def _task_objects(env):
    """Every object the task cares about, which an obstacle must never be taken from."""
    names = set(env.obj_of_interest)
    for goal in env.parsed_problem["goal_state"]:
        names.update(goal[1:2])
    return names


def _eef_xy(env):
    """Table plane position of the gripper. The simulator is updated first so the site position is current."""
    env.sim.forward()
    return np.asarray(env.sim.data.site_xpos[env.robots[0].eef_site_id][:2], dtype=float)


def _obstacle(env, part, cache):
    """Move one existing object onto the line from the gripper to the target.

    The object is the free object on the target's surface, outside the task, that is nearest to the middle of
    that line, so the move is as small as it can be. The surface test uses heights at the moment of the reset,
    before the simulator settles, so it only excludes objects that the stored state places far from the target. It is placed a sideways distance `lateral_offset_m` from the
    line, on the side the draw chose. A small offset blocks the approach and a large one only crowds it.
    """
    target, _ = goal_names(env)
    if target is None or target not in env.objects_dict:
        return _skip(part, "the task names no target to block the approach to")
    target_xy = _object_xy(env, target)
    target_z = float(env.sim.data.get_joint_qpos(env.objects_dict[target].joints[-1])[2])
    protected = _task_objects(env)

    eef = _eef_xy(env)
    line = target_xy - eef
    length = float(np.linalg.norm(line))
    if length < 1e-6:
        return _skip(part, "the gripper is already at the target")
    normal = np.array([-line[1], line[0]]) / length

    candidates = []
    for name, obj in env.objects_dict.items():
        if name in protected or not obj.joints:
            continue
        height = float(env.sim.data.get_joint_qpos(obj.joints[-1])[2])
        if abs(height - target_z) <= SURFACE_TOLERANCE_M:
            candidates.append(name)
    if not candidates:
        return _skip(part, "no free object on the target's surface")
    middle = eef + 0.5 * line
    name = min(candidates, key=lambda other: (float(np.linalg.norm(_object_xy(env, other) - middle)), other))

    neighbors = _neighbor_xy(env, name)
    for fraction in LINE_FRACTIONS:
        goal = eef + fraction * line + part["side"] * part["lateral_offset_m"] * normal
        if _is_clear(goal, neighbors) and np.linalg.norm(goal - target_xy) >= OBSTACLE_TARGET_CLEARANCE_M:
            joint = env.objects_dict[name].joints[-1]
            qpos = np.array(env.sim.data.get_joint_qpos(joint), dtype=float)
            qpos[:2] = goal
            env.sim.data.set_joint_qpos(joint, qpos)
            env.sim.data.set_joint_qvel(joint, np.zeros(6))
            return {"name": part["name"], "applied": True, "object": name, "fraction": fraction,
                    "lateral_offset_m": float(part["lateral_offset_m"]), "to": goal.tolist()}
    return _skip(part, "no clear place on the approach line", object=name)


def quat_multiply(first, second):
    """Product of two MuJoCo quaternions, stored as (w, x, y, z). The result turns by `second`, then `first`."""
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _camera_pose(env, part, cache):
    """Move the scene camera sideways and turn it about the vertical axis, from its original pose.

    The original pose is cached the first time and the cache is restored at the start of every reset, so two
    resets never stack their shifts. The offset is in the table plane, in the direction the draw chose, and the
    turn is about the world vertical axis, so the camera keeps its tilt.
    """
    model = env.sim.model
    camera = model.camera_name2id(CAMERA_NAME)
    cache.setdefault(("camera", camera), (np.array(model.cam_pos[camera], dtype=float),
                                          np.array(model.cam_quat[camera], dtype=float)))
    original_pos, original_quat = cache[("camera", camera)]

    direction = float(part["direction_rad"])
    shift = float(part["offset_m"]) * np.array([np.cos(direction), np.sin(direction), 0.0])
    half = np.radians(float(part["yaw_deg"])) / 2.0
    turn = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    quat = quat_multiply(turn, original_quat)

    model.cam_pos[camera] = original_pos + shift
    model.cam_quat[camera] = quat / np.linalg.norm(quat)
    return {"name": part["name"], "applied": True, "offset_m": float(part["offset_m"]),
            "yaw_deg": float(part["yaw_deg"])}


HANDLERS = {"target_shift": _target_shift, "receptacle_shift": _receptacle_shift, "obstacle": _obstacle,
            "camera_pose": _camera_pose, **dynamics.HANDLERS}


def apply_reset_params(env, params, cache):
    """Apply the drawn scene parameters to a freshly loaded initial state and return a report.

    `params` is None for a nominal reset, and then nothing is read or changed. `cache` is a dictionary the
    caller keeps for the life of the worker. It holds the original values of anything that is edited in place,
    so that one episode's edit can never carry into the next. The report lists what was done, one entry per
    perturbation, including the ones that were skipped and why.
    """
    if params is None and not cache:
        return []
    _restore_edits(env, cache)
    if params is None:
        return []
    parts = params["components"] if params["name"] == COMBINED else [params]
    parts = [part for part in parts if part.get("active") and part["name"] in HANDLERS]
    parts.sort(key=lambda part: SCENE_ORDER.index(part["name"]))
    report = [HANDLERS[part["name"]](env, part, cache) for part in parts]
    if any(entry["applied"] for entry in report):
        env.sim.forward()
    return report
