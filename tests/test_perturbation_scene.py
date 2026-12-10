#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the scene perturbations and the worker reset callback.

These do not import the simulator. The reset callback lives in `env_libero.py`, which cannot be imported
without LIBERO, so its wiring is checked by reading the source. The scene functions run on a small fake.
"""

import ast
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_scene as scene  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


class FakeData:
    def __init__(self, poses):
        self.qpos = {joint: np.array(pose, dtype=float) for joint, pose in poses.items()}
        self.qvel = {joint: np.ones(6) for joint in poses}

    def get_joint_qpos(self, joint):
        return self.qpos[joint].copy()

    def set_joint_qpos(self, joint, value):
        self.qpos[joint] = np.array(value, dtype=float)

    def set_joint_qvel(self, joint, value):
        self.qvel[joint] = np.array(value, dtype=float)


class FakeModel:
    def __init__(self, bodies):
        self.names = list(bodies)
        self.body_pos = np.array([bodies[name] for name in self.names], dtype=float)
        self.cam_pos = np.array([[0.6066, 0.0, 0.96]])
        self.cam_quat = np.array([[0.6182, 0.3432, 0.3432, 0.6182]])

    def body_name2id(self, name):
        return self.names.index(name)

    def camera_name2id(self, name):
        _check(name == "agentview", "the scene camera must be agentview, got %r" % (name,))
        return 0


class FakeSim:
    def __init__(self, poses, bodies):
        self.data = FakeData(poses)
        self.model = FakeModel(bodies)
        self.forwards = 0
        self.data.site_xpos = np.array([[0.10, 0.10, 0.70]])

    def forward(self):
        self.forwards += 1


class FakeRobot:
    eef_site_id = 0


class FakeObject:
    def __init__(self, joints=(), root_body=None):
        self.joints = list(joints)
        self.root_body = root_body


QUAT = [1.0, 0.0, 0.0, 0.0]


def _pose(x, y, z=0.45):
    return [x, y, z] + QUAT


class FakeEnv:
    """Two grocery items and a basket, as in the first LIBERO-Long task, with the same goal wording."""

    def __init__(self, extra_poses=None, fixtures=None):
        poses = {"soup_joint": _pose(-0.10, -0.15), "sauce_joint": _pose(-0.12, 0.06),
                 "basket_joint": _pose(0.0, 0.27, 0.43)}
        poses.update(extra_poses or {})
        self.objects_dict = {"soup_1": FakeObject(["soup_joint"]), "sauce_1": FakeObject(["sauce_joint"]),
                             "basket_1": FakeObject(["basket_joint"])}
        for joint in (extra_poses or {}):
            self.objects_dict[joint.replace("_joint", "")] = FakeObject([joint])
        self.fixtures_dict = {name: FakeObject(root_body=name + "_main") for name in (fixtures or {})}
        self.sim = FakeSim(poses, {name + "_main": pos for name, pos in (fixtures or {}).items()})
        self.parsed_problem = {"goal_state": [["in", "soup_1", "basket_1_contain_region"],
                                              ["in", "sauce_1", "basket_1_contain_region"]]}
        self.obj_of_interest = ["soup_1", "sauce_1", "basket_1"]
        self.robots = [FakeRobot()]


def _block(lateral, side=1, **extra):
    return dict({"name": "obstacle", "split": "unseen", "severity": 2, "active": True,
                 "lateral_offset_m": lateral, "side": side}, **extra)


def _shift(name, dx, dy, **extra):
    return dict({"name": name, "split": "seen", "severity": 2, "active": True, "dx_m": dx, "dy_m": dy,
                 "distance_m": float(np.hypot(dx, dy))}, **extra)


def _env_libero_tree():
    with open(os.path.join(ROOT, "src", "env_libero.py"), encoding="utf-8") as handle:
        text = handle.read()
    return text, ast.parse(text)


def test_reset_params_is_forwarded_into_the_worker() -> None:
    _, tree = _env_libero_tree()
    forwarded = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "EpisodeCapWrapper":
            for item in node.body:
                if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", "") == "_FORWARD_ATTRS":
                    forwarded = [element.value for element in item.value.elts]
    _check(forwarded is not None, "EpisodeCapWrapper._FORWARD_ATTRS is missing")
    _check("reset_params" in forwarded, "reset_params must be forwarded to the inner environment")
    _check("init_state_id" in forwarded and "_reset_stride" in forwarded, "the existing forwarded names must stay")


def test_the_callback_runs_after_the_state_is_loaded_and_defaults_to_none() -> None:
    text, tree = _env_libero_tree()
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "install_reset_callback")
    source = ast.get_source_segment(text, function)
    _check("libero_env.reset_params = None" in source, "reset_params must default to None")
    _check("original = inner.set_init_state" in source, "the call that loads the stored state must be wrapped")
    loaded = source.index("obs = original(init_state)")
    perturbed = source.index("apply_reset_params(")
    _check(loaded < perturbed, "the hook must run after the stored state is loaded")
    _check("inner.set_init_state = set_init_state_then_perturb" in source, "the wrapper must be installed")
    make = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "make_wrapped_env")
    _check("install_reset_callback(" in ast.get_source_segment(text, make), "make_wrapped_env must install the hook")


def test_a_nominal_reset_changes_nothing() -> None:
    _check(scene.apply_reset_params(object(), None, {}) == [], "no params and an empty cache must be a no-op")


def test_the_goal_names_the_target_and_the_receptacle() -> None:
    target, receptacle = scene.goal_names(FakeEnv())
    _check(target == "soup_1", "the target is the first goal object, got %r" % (target,))
    _check(receptacle == "basket_1", "the receptacle owns the region name, got %r" % (receptacle,))
    env = FakeEnv(fixtures={"basket_1_big": [0.0, 0.0, 0.8]})
    env.parsed_problem["goal_state"] = [["on", "soup_1", "basket_1_big_top_region"]]
    _check(scene.goal_names(env)[1] == "basket_1_big", "the longest matching owner must win")
    env.parsed_problem["goal_state"] = [["turnon", "soup_1"]]
    _check(scene.goal_names(env) == ("soup_1", None), "a goal with no region has no receptacle")


def test_a_target_moves_by_exactly_the_requested_shift_and_keeps_height_and_turn() -> None:
    env = FakeEnv()
    before = env.sim.data.get_joint_qpos("soup_joint")
    report = scene.apply_reset_params(env, _shift("target_shift", 0.03, -0.04), {})
    after = env.sim.data.get_joint_qpos("soup_joint")
    _check(np.allclose(after[:2] - before[:2], [0.03, -0.04]), "the target must move by the requested shift")
    _check(np.allclose(after[2:], before[2:]), "height and orientation must be kept")
    _check(np.allclose(env.sim.data.qvel["soup_joint"], 0.0), "the velocity must be zeroed")
    _check(env.sim.forwards == 1, "the simulator must be updated once")
    _check(report[0]["applied"] and report[0]["object"] == "soup_1" and abs(report[0]["moved_m"] - 0.05) < 1e-9,
           "the report must say what moved and how far")
    _check(np.allclose(env.sim.data.get_joint_qpos("sauce_joint")[:2], [-0.12, 0.06]), "other objects must stay")


def test_nothing_moves_for_a_nominal_reset_an_inactive_draw_or_an_image_perturbation() -> None:
    env = FakeEnv()
    snapshot = {joint: pose.copy() for joint, pose in env.sim.data.qpos.items()}
    inactive = dict(_shift("target_shift", 0.05, 0.0), active=False)
    for params in (None, inactive, {"name": "brightness", "active": True, "delta": 0.1}):
        _check(scene.apply_reset_params(env, params, {}) == [], "no scene change must give an empty report")
    _check(all(np.array_equal(snapshot[j], env.sim.data.qpos[j]) for j in snapshot), "a pose changed")
    _check(env.sim.forwards == 0, "the simulator must not be touched when nothing is applied")


def test_a_shift_is_clipped_to_the_declared_bound() -> None:
    env = FakeEnv()
    before = env.sim.data.get_joint_qpos("soup_joint")
    scene.apply_reset_params(env, _shift("target_shift", 0.30, 0.0), {})
    moved = np.linalg.norm(env.sim.data.get_joint_qpos("soup_joint")[:2] - before[:2])
    _check(moved <= 0.10 + 1e-9, "an object moved %.3f m, past the 0.10 m bound" % moved)


def test_the_receptacle_moves_through_its_own_joint() -> None:
    env = FakeEnv()
    scene.apply_reset_params(env, _shift("receptacle_shift", -0.02, -0.03), {})
    _check(np.allclose(env.sim.data.get_joint_qpos("basket_joint")[:2], [-0.02, 0.24]), "the basket must move")
    _check(np.allclose(env.sim.data.get_joint_qpos("soup_joint")[:2], [-0.10, -0.15]), "the target must stay")


def test_a_fixture_receptacle_moves_by_body_position_and_is_restored() -> None:
    env = FakeEnv(fixtures={"plate_1": [0.1, 0.2, 0.9]})
    env.parsed_problem["goal_state"] = [["on", "soup_1", "plate_1_region"]]
    cache = {}
    report = scene.apply_reset_params(env, _shift("receptacle_shift", 0.04, 0.0), cache)
    _check(report[0]["applied"] and np.allclose(env.sim.model.body_pos[0], [0.14, 0.2, 0.9]),
           "the fixture body must move in the table plane")
    scene.apply_reset_params(env, None, cache)
    _check(np.allclose(env.sim.model.body_pos[0], [0.1, 0.2, 0.9]), "the next reset must restore the fixture")
    _check(cache == {}, "the cache must be empty after a restore")


def test_a_blocked_shift_turns_by_45_degrees_and_gives_up_when_every_turn_is_blocked() -> None:
    env = FakeEnv(extra_poses={"mug_joint": _pose(-0.05, -0.15)})
    scene.apply_reset_params(env, _shift("target_shift", 0.05, 0.0), {})
    after = env.sim.data.get_joint_qpos("soup_joint")[:2]
    _check(abs(np.linalg.norm(after - [-0.10, -0.15]) - 0.05) < 1e-9, "a turned shift keeps its distance")
    _check(np.linalg.norm(after - [-0.05, -0.15]) >= scene.CLEARANCE_M, "a shift must not land on a neighbor")
    crowded = FakeEnv()
    angle = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for k, a in enumerate(angle):
        joint = "blocker%d_joint" % k
        crowded.sim.data.set_joint_qpos(joint, _pose(-0.10 + 0.05 * np.cos(a), -0.15 + 0.05 * np.sin(a)))
        crowded.objects_dict["blocker%d" % k] = FakeObject([joint])
    report = scene.apply_reset_params(crowded, _shift("target_shift", 0.05, 0.0), {})
    _check(not report[0]["applied"] and "clear place" in report[0]["reason"], "a boxed-in target must be skipped")
    _check(np.allclose(crowded.sim.data.get_joint_qpos("soup_joint")[:2], [-0.10, -0.15]), "a skip must not move it")


def test_an_object_is_not_pushed_off_the_table() -> None:
    env = FakeEnv(extra_poses={"edge_joint": _pose(0.44, 0.0)})
    env.parsed_problem["goal_state"] = [["in", "edge_1", "basket_1_contain_region"]]
    scene.apply_reset_params(env, _shift("target_shift", 0.05, 0.0), {})
    _check(abs(env.sim.data.get_joint_qpos("edge_joint")[0]) <= scene.WORKSPACE_LIMIT_M, "left the workspace")


def test_a_combined_draw_applies_scene_parts_in_order_and_ignores_image_parts() -> None:
    env = FakeEnv()
    combined = {"name": "combined", "active": True, "components": [
        _shift("receptacle_shift", 0.0, 0.03), {"name": "brightness", "active": True, "delta": 0.1},
        _shift("target_shift", 0.02, 0.0)]}
    report = scene.apply_reset_params(env, combined, {})
    _check([entry["name"] for entry in report] == ["target_shift", "receptacle_shift"],
           "scene parts must be applied in the fixed order and image parts skipped")
    _check(env.sim.forwards == 1, "one simulator update must cover the whole combined draw")


def test_an_unknown_target_is_reported_not_raised() -> None:
    env = FakeEnv()
    env.parsed_problem["goal_state"] = [["in", "ghost_1", "basket_1_contain_region"]]
    report = scene.apply_reset_params(env, _shift("target_shift", 0.02, 0.0), {})
    _check(not report[0]["applied"] and "cannot be moved" in report[0]["reason"], "an unknown object must be skipped")


EEF = np.array([0.10, 0.10])
SOUP = np.array([-0.10, -0.15])


def _line_frame():
    line = SOUP - EEF
    return line, np.array([-line[1], line[0]]) / np.linalg.norm(line)


def test_the_obstacle_lands_on_the_line_from_the_gripper_to_the_target() -> None:
    env = FakeEnv(extra_poses={"mug_joint": _pose(0.2, 0.2)})
    line, normal = _line_frame()
    report = scene.apply_reset_params(env, _block(0.0), {})
    placed = env.sim.data.get_joint_qpos("mug_joint")
    _check(report[0]["applied"] and report[0]["object"] == "mug", "the free object must be the obstacle")
    _check(np.allclose(placed[:2], EEF + 0.5 * line), "a zero offset must sit on the middle of the line")
    _check(np.isclose(placed[2], 0.45) and np.allclose(env.sim.data.qvel["mug_joint"], 0.0),
           "the obstacle keeps its height and loses its velocity")
    side = FakeEnv(extra_poses={"mug_joint": _pose(0.2, 0.2)})
    scene.apply_reset_params(side, _block(0.08, side=-1), {})
    _check(np.allclose(side.sim.data.get_joint_qpos("mug_joint")[:2], EEF + 0.5 * line - 0.08 * normal),
           "the offset must go to the side the draw chose")


def test_the_obstacle_is_never_a_task_object() -> None:
    env = FakeEnv()
    report = scene.apply_reset_params(env, _block(0.0), {})
    _check(not report[0]["applied"] and "no free object" in report[0]["reason"],
           "with only task objects on the table there is nothing to use")
    _check(np.allclose(env.sim.data.get_joint_qpos("sauce_joint")[:2], [-0.12, 0.06]), "a task object moved")


def test_an_object_on_another_surface_is_not_used() -> None:
    env = FakeEnv(extra_poses={"shelf_item_joint": _pose(0.2, 0.2, 0.90)})
    report = scene.apply_reset_params(env, _block(0.0), {})
    _check(not report[0]["applied"], "an object on a shelf must not be moved onto the table")
    _check(np.isclose(env.sim.data.get_joint_qpos("shelf_item_joint")[2], 0.90), "its height must be kept")


def test_the_nearest_free_object_is_chosen_and_a_taken_middle_falls_back() -> None:
    env = FakeEnv(extra_poses={"far_joint": _pose(0.3, 0.3), "near_joint": _pose(-0.20, -0.05)})
    line, _ = _line_frame()
    scene.apply_reset_params(env, _block(0.0), {})
    _check(np.allclose(env.sim.data.get_joint_qpos("near_joint")[:2], EEF + 0.5 * line),
           "the object nearest the middle of the line must be the obstacle")
    _check(np.allclose(env.sim.data.get_joint_qpos("far_joint")[:2], [0.3, 0.3]), "the other object must stay")
    # A longer approach line, with a task object parked in the middle of it, so the middle is taken.
    blocked = FakeEnv(extra_poses={"mug_joint": _pose(0.3, 0.3)})
    blocked.sim.data.site_xpos = np.array([[0.2, 0.2, 0.70]])
    long_line = SOUP - np.array([0.2, 0.2])
    blocked.sim.data.set_joint_qpos("sauce_joint", _pose(*(np.array([0.2, 0.2]) + 0.5 * long_line)))
    report = scene.apply_reset_params(blocked, _block(0.0), {})
    _check(report[0]["applied"] and report[0]["fraction"] == 0.3,
           "a taken middle must fall back to the next free point on the line, got %r" % (report[0],))
    _check(np.allclose(blocked.sim.data.get_joint_qpos("sauce_joint")[:2],
                       np.array([0.2, 0.2]) + 0.5 * long_line), "the task object in the way must not move")


def _camera(offset, direction, yaw):
    return {"name": "camera_pose", "split": "unseen", "severity": 2, "active": True, "offset_m": offset,
            "direction_rad": direction, "yaw_deg": yaw}


def _rotate(quat, vector):
    """Rotate a vector by a unit quaternion (w, x, y, z)."""
    w, x, y, z = quat
    matrix = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                       [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return matrix @ vector


def test_the_camera_moves_by_the_offset_and_turns_about_the_vertical_axis() -> None:
    env = FakeEnv()
    original_pos = env.sim.model.cam_pos[0].copy()
    original_quat = env.sim.model.cam_quat[0].copy()
    report = scene.apply_reset_params(env, _camera(0.04, np.pi / 2, 10.0), {})
    _check(report[0]["applied"], "the camera move must be reported")
    shift = env.sim.model.cam_pos[0] - original_pos
    _check(np.allclose(shift, [0.0, 0.04, 0.0], atol=1e-12), "the camera must move by the offset in the plane")
    quat = env.sim.model.cam_quat[0]
    _check(abs(np.linalg.norm(quat) - 1.0) < 1e-9, "the camera quaternion must stay a unit quaternion")
    probe = np.array([1.0, 0.0, 0.0])
    turned = _rotate(quat, probe)
    expected = _rotate(scene.quat_multiply([np.cos(np.radians(5)), 0, 0, np.sin(np.radians(5))],
                                           original_quat / np.linalg.norm(original_quat)), probe)
    _check(np.allclose(turned, expected, atol=1e-6), "the camera must turn by the yaw about the world vertical")
    before = _rotate(original_quat / np.linalg.norm(original_quat), np.array([0.0, 0.0, 1.0]))
    after = _rotate(quat, np.array([0.0, 0.0, 1.0]))
    _check(abs(before[2] - after[2]) < 1e-6, "a turn about the vertical axis must keep the camera's tilt")


def test_a_zero_camera_move_changes_nothing_and_the_next_reset_restores_it() -> None:
    env = FakeEnv()
    original_pos = env.sim.model.cam_pos[0].copy()
    original_quat = env.sim.model.cam_quat[0].copy()
    cache = {}
    scene.apply_reset_params(env, _camera(0.0, 1.0, 0.0), cache)
    _check(np.allclose(env.sim.model.cam_pos[0], original_pos), "a zero offset must not move the camera")
    _check(np.allclose(env.sim.model.cam_quat[0], original_quat / np.linalg.norm(original_quat), atol=1e-9),
           "a zero yaw must not turn the camera")
    scene.apply_reset_params(env, _camera(0.05, 0.3, 12.0), cache)
    _check(not np.allclose(env.sim.model.cam_pos[0], original_pos), "the camera must move")
    scene.apply_reset_params(env, None, cache)
    _check(np.allclose(env.sim.model.cam_pos[0], original_pos), "a nominal reset must restore the position")
    _check(np.allclose(env.sim.model.cam_quat[0], original_quat), "a nominal reset must restore the turn")


def test_two_camera_resets_do_not_stack_their_shifts() -> None:
    env = FakeEnv()
    original_pos = env.sim.model.cam_pos[0].copy()
    cache = {}
    scene.apply_reset_params(env, _camera(0.03, 0.0, 5.0), cache)
    once = env.sim.model.cam_pos[0].copy()
    scene.apply_reset_params(env, _camera(0.03, 0.0, 5.0), cache)
    _check(np.allclose(env.sim.model.cam_pos[0], once), "a second identical reset must give the same camera")
    _check(np.allclose(once - original_pos, [0.03, 0.0, 0.0]), "the shift must be measured from the original")


def test_scene_parts_and_a_camera_move_combine_in_one_draw() -> None:
    env = FakeEnv()
    combined = {"name": "combined", "active": True,
                "components": [_camera(0.02, 0.0, 3.0), _shift("target_shift", 0.02, 0.0)]}
    report = scene.apply_reset_params(env, combined, {})
    _check([entry["name"] for entry in report] == ["target_shift", "camera_pose"],
           "the target must be shifted before the camera moves")


def test_the_obstacle_keeps_its_distance_from_the_target() -> None:
    # The gripper starts close to the target, so the middle of the line is within 0.10 m of the target.
    env = FakeEnv(extra_poses={"mug_joint": _pose(0.3, 0.3)})
    env.sim.data.site_xpos = np.array([[-0.05, 0.0, 0.70]])
    report = scene.apply_reset_params(env, _block(0.0), {})
    placed = env.sim.data.get_joint_qpos("mug_joint")[:2]
    _check(report[0]["applied"] and report[0]["fraction"] == 0.3, "a close middle must fall back to 0.3")
    _check(np.linalg.norm(placed - SOUP) >= scene.OBSTACLE_TARGET_CLEARANCE_M, "the obstacle is too close to the target")
    close = FakeEnv(extra_poses={"mug_joint": _pose(0.3, 0.3)})
    close.sim.data.site_xpos = np.array([[-0.09, -0.10, 0.70]])
    report = scene.apply_reset_params(close, _block(0.0), {})
    _check(not report[0]["applied"] and "approach line" in report[0]["reason"],
           "with the gripper over the target there is no point 0.10 m from it on the line")


def main() -> None:
    test_reset_params_is_forwarded_into_the_worker()
    test_the_callback_runs_after_the_state_is_loaded_and_defaults_to_none()
    test_a_nominal_reset_changes_nothing()
    test_the_goal_names_the_target_and_the_receptacle()
    test_a_target_moves_by_exactly_the_requested_shift_and_keeps_height_and_turn()
    test_nothing_moves_for_a_nominal_reset_an_inactive_draw_or_an_image_perturbation()
    test_a_shift_is_clipped_to_the_declared_bound()
    test_the_receptacle_moves_through_its_own_joint()
    test_a_fixture_receptacle_moves_by_body_position_and_is_restored()
    test_a_blocked_shift_turns_by_45_degrees_and_gives_up_when_every_turn_is_blocked()
    test_an_object_is_not_pushed_off_the_table()
    test_a_combined_draw_applies_scene_parts_in_order_and_ignores_image_parts()
    test_an_unknown_target_is_reported_not_raised()
    test_the_obstacle_lands_on_the_line_from_the_gripper_to_the_target()
    test_the_obstacle_is_never_a_task_object()
    test_an_object_on_another_surface_is_not_used()
    test_the_nearest_free_object_is_chosen_and_a_taken_middle_falls_back()
    test_the_obstacle_keeps_its_distance_from_the_target()
    test_the_camera_moves_by_the_offset_and_turns_about_the_vertical_axis()
    test_a_zero_camera_move_changes_nothing_and_the_next_reset_restores_it()
    test_two_camera_resets_do_not_stack_their_shifts()
    test_scene_parts_and_a_camera_move_combine_in_one_draw()
    print("PERTURBATION_SCENE_PASS")


if __name__ == "__main__":
    main()
