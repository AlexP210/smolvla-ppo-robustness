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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import perturbation_scene as scene  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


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


def main() -> None:
    test_reset_params_is_forwarded_into_the_worker()
    test_the_callback_runs_after_the_state_is_loaded_and_defaults_to_none()
    test_a_nominal_reset_changes_nothing()
    print("PERTURBATION_SCENE_PASS")


if __name__ == "__main__":
    main()
