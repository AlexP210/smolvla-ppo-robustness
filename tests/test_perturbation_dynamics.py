#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the dynamics perturbations, on a fake simulator.

These do not import PPO, evaluation, the simulator, or LeRobot. The fake model has the few fields the edits use:
a body tree with masses and inertias, and joints with damping.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_dynamics as dyn  # noqa: E402
import perturbation_sample as sample  # noqa: E402
import perturbation_scene as scene  # noqa: E402
import perturbation_spec as ps  # noqa: E402


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


# Bodies: 0 world, 1 robot base, 2 cabinet (a fixture), 3 bowl, 4 a part of the bowl, 5 can.
PARENTS = [0, 0, 0, 0, 3, 0]
JOINTS = ["robot0_joint1", "robot0_joint2", "robot0_joint3", "robot0_joint4", "robot0_joint5", "robot0_joint6",
          "robot0_joint7", "gripper0_finger_joint1", "gripper0_finger_joint2", "bowl_joint0", "can_joint0"]
# Free joints take six degrees of freedom, so the bowl's starts at 9 and the can's at 15.
DOF_ADR = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15]


class FakeModel:
    def __init__(self):
        self.nbody = len(PARENTS)
        self.body_parentid = np.array(PARENTS)
        self.body_mass = np.array([0.0, 4.0, 20.0, 0.3, 0.05, 0.4])
        self.body_inertia = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0],
                                      [0.01, 0.02, 0.03], [0.001, 0.001, 0.002], [0.004, 0.004, 0.001]])
        self.njnt = len(JOINTS)
        self.jnt_dofadr = np.array(DOF_ADR)
        self.dof_damping = np.concatenate([np.full(7, 0.1), np.full(2, 0.5), np.zeros(12)])

    def joint_id2name(self, joint):
        return JOINTS[joint]


class FakeSim:
    def __init__(self):
        self.model = FakeModel()
        self.forwards = 0

    def forward(self):
        self.forwards += 1


class FakeEnv:
    def __init__(self):
        self.sim = FakeSim()
        self.objects_dict = {"bowl_1": object(), "can_1": object()}
        self.obj_body_id = {"bowl_1": 3, "can_1": 5}


def _part(name, factor, active=True):
    return {"name": name, "split": "seen", "severity": 2, "active": active, "factor": factor}


def _spec(name, split="seen", severity=2):
    return {"schema": ps.SCHEMA, "name": name, "family": "dynamics", "split": split, "severity": severity}


def _snapshot(env):
    model = env.sim.model
    return model.body_mass.copy(), model.body_inertia.copy(), model.dof_damping.copy()


def test_the_movable_objects_and_their_child_bodies_are_found() -> None:
    _check(dyn.object_bodies(FakeEnv()) == [3, 4, 5], "the bowl, its part, and the can are the movable bodies")
    _check(dyn.arm_dofs(FakeEnv()) == list(range(7)), "the arm dofs are the seven robot0_joint dofs")


def test_heavier_objects_scale_mass_and_inertia_and_nothing_else() -> None:
    env = FakeEnv()
    mass, inertia, damping = _snapshot(env)
    report = scene.apply_reset_params(env, _part("object_mass_heavy", 4.0), {})
    _check(report == [{"name": "object_mass_heavy", "applied": True, "factor": 4.0, "bodies": 3}],
           "unexpected report %r" % (report,))
    model = env.sim.model
    for body in range(model.nbody):
        factor = 4.0 if body in (3, 4, 5) else 1.0
        _check(np.isclose(model.body_mass[body], mass[body] * factor), "body %d has the wrong mass" % body)
        _check(np.allclose(model.body_inertia[body], inertia[body] * factor), "body %d has the wrong inertia" % body)
    _check(np.array_equal(model.dof_damping, damping), "a mass edit changed the damping")
    _check(env.sim.forwards == 1, "the simulator must be updated once after the edit")


def test_lighter_objects_use_the_same_edit_with_a_factor_below_one() -> None:
    env = FakeEnv()
    mass, _, _ = _snapshot(env)
    scene.apply_reset_params(env, _part("object_mass_light", 0.01), {})
    _check(np.allclose(env.sim.model.body_mass[[3, 4, 5]], mass[[3, 4, 5]] * 0.01), "light objects not scaled")


def test_damping_scales_the_arm_joints_and_not_the_fingers_or_free_joints() -> None:
    env = FakeEnv()
    mass, _, damping = _snapshot(env)
    scene.apply_reset_params(env, _part("joint_damping", 30.0), {})
    want = damping.copy()
    want[:7] *= 30.0
    _check(np.allclose(env.sim.model.dof_damping, want), "only the seven arm dofs should change")
    _check(np.array_equal(env.sim.model.body_mass, mass), "a damping edit changed a mass")


def test_the_next_reset_restores_the_originals_and_factors_never_compound() -> None:
    env = FakeEnv()
    original = _snapshot(env)
    cache = {}
    for _ in range(3):
        scene.apply_reset_params(env, _part("object_mass_heavy", 2.0), cache)
        scene.apply_reset_params(env, _part("joint_damping", 10.0), cache)
    _check(np.isclose(env.sim.model.dof_damping[0], original[2][0] * 10.0), "damping compounded across resets")
    _check(np.isclose(env.sim.model.body_mass[3], original[0][3]), "the mass edit outlived its reset")
    scene.apply_reset_params(env, None, cache)
    for before, after in zip(original, _snapshot(env)):
        _check(np.array_equal(before, after), "a nominal reset did not restore every original")
    _check(cache == {}, "the cache must be empty after a restore")


def test_an_inactive_draw_or_an_identity_spec_changes_nothing() -> None:
    env = FakeEnv()
    original = _snapshot(env)
    scene.apply_reset_params(env, _part("object_mass_heavy", 3.0, active=False), {})
    params = sample.episode_params(_spec("joint_damping", "nominal", 0), episode_id=5)
    scene.apply_reset_params(env, params, {})
    for before, after in zip(original, _snapshot(env)):
        _check(np.array_equal(before, after), "an inactive or identity draw changed the model")
    _check(env.sim.forwards == 0, "nothing changed, so the simulator should not be updated")


def test_a_sampled_draw_is_in_its_band_and_is_what_gets_applied() -> None:
    for name in ("object_mass_heavy", "object_mass_light", "joint_damping"):
        for split in ("seen", "unseen"):
            for severity in (1, 2, 3):
                params = sample.episode_params(_spec(name, split, severity), episode_id=11)
                low, high = ps.band(name, "factor", split, severity)
                _check(low <= params["factor"] <= high, "%s %s %d drew %s" % (name, split, severity, params))
                env = FakeEnv()
                report = scene.apply_reset_params(env, params, {})
                _check(report[0]["factor"] == params["factor"], "%s applied another factor" % name)


def test_dynamics_run_before_the_scene_moves_in_a_combined_draw() -> None:
    order = scene.SCENE_ORDER
    _check(order[:3] == dyn.ORDER, "the dynamics perturbations must come first")
    for name in dyn.ORDER:
        _check(ps.REGISTRY[name]["family"] == "dynamics" and ps.REGISTRY[name]["stage"] == "reset",
               "%s must be a dynamics perturbation at reset" % name)
    combined = {"schema": ps.SCHEMA, "name": "combined", "family": "combined", "split": "seen", "severity": 2,
                "components": [_spec("joint_damping"), _spec("object_mass_heavy")]}
    env = FakeEnv()
    report = scene.apply_reset_params(env, sample.episode_params(combined, episode_id=2), {})
    _check([entry["name"] for entry in report] == ["object_mass_heavy", "joint_damping"],
           "combined parts ran out of order: %r" % (report,))


def test_two_mass_parts_in_one_reset_start_from_the_original_and_the_later_wins() -> None:
    env = FakeEnv()
    mass, _, _ = _snapshot(env)
    combined = {"name": "combined", "active": True,
                "components": [_part("object_mass_light", 0.5), _part("object_mass_heavy", 3.0)]}
    report = scene.apply_reset_params(env, combined, {})
    _check([entry["name"] for entry in report] == ["object_mass_heavy", "object_mass_light"], "wrong order")
    _check(np.allclose(env.sim.model.body_mass[[3, 4, 5]], mass[[3, 4, 5]] * 0.5),
           "the second mass edit must scale the original, not the first edit's result")


def test_a_scene_without_movable_objects_is_reported_not_raised() -> None:
    env = FakeEnv()
    env.objects_dict, env.obj_body_id = {}, {}
    report = scene.apply_reset_params(env, _part("object_mass_heavy", 2.0), {})
    _check(report[0]["applied"] is False and "no movable object" in report[0]["reason"], "expected a skip")


def main() -> None:
    test_the_movable_objects_and_their_child_bodies_are_found()
    test_heavier_objects_scale_mass_and_inertia_and_nothing_else()
    test_lighter_objects_use_the_same_edit_with_a_factor_below_one()
    test_damping_scales_the_arm_joints_and_not_the_fingers_or_free_joints()
    test_the_next_reset_restores_the_originals_and_factors_never_compound()
    test_an_inactive_draw_or_an_identity_spec_changes_nothing()
    test_a_sampled_draw_is_in_its_band_and_is_what_gets_applied()
    test_dynamics_run_before_the_scene_moves_in_a_combined_draw()
    test_two_mass_parts_in_one_reset_start_from_the_original_and_the_later_wins()
    test_a_scene_without_movable_objects_is_reported_not_raised()
    print("PERTURBATION_DYNAMICS_PASS")


if __name__ == "__main__":
    main()
