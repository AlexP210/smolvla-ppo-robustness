#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for scripts/eval_dispatch.py: which evaluator each method reaches, with which settings.

Fake run directories are laid out the way each trainer writes them; nothing is evaluated.
"""

import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import eval_dispatch as ed  # noqa: E402


def _check(condition, message):
    if not condition:
        raise SystemExit(message)


def _refused(argv):
    try:
        ed.jobs(ed.parse_args(argv))
    except SystemExit:
        return True
    return False


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def _touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def _summary(run, **args):
    _touch(os.path.join(run, "summary.json"), json.dumps({"args": args}))


def main():
    root = tempfile.mkdtemp()
    common = ["--base_policy", "/policy", "--output_dir", os.path.join(root, "out")]

    # ogpo: run dir, pinned to its checkpoint generation; settings and task from summary.json
    ogpo = os.path.join(root, "ogpo")
    for f in ("actor.pt", "critic.pt", "train_state.json"):
        _touch(os.path.join(ogpo, "checkpoints", "7", f))
    os.symlink(os.path.join("checkpoints", "7"), os.path.join(ogpo, "checkpoint"))
    _summary(ogpo, task_id=2, suite="libero_10", chunk_h=10, denoise_steps=10, episode_length=520,
             n_candidates=8, sigma0=0.05, seed=1)
    for ck in (ogpo, os.path.join(ogpo, "checkpoints", "7"), os.path.join(ogpo, "checkpoint", "actor.pt")):
        (d, cmd, st), = ed.jobs(ed.parse_args(common + ["--method", "ogpo", "--checkpoint", ck,
                                                        "--perturbation", "color_shift", "--perturb_upto", "3"]))
        _check(cmd[1].endswith("src/ogpo_eval.py"), "ogpo must run ogpo_eval.py")
        _check(_flag(cmd, "--actor").endswith(os.path.join("checkpoints", "7", "actor.pt")),
               "ogpo actor must be pinned to the generation: %s" % _flag(cmd, "--actor"))
        _check(_flag(cmd, "--task_id") == "2" and _flag(cmd, "--chunk_h") == "10" and
               _flag(cmd, "--n_candidates") == "8" and _flag(cmd, "--sigma0") == "0.05",
               "ogpo settings must come from the run")
        _check(_flag(cmd, "--seed") == "0", "the evaluation seed must not be the training seed")
        _check(_flag(cmd, "--perturb_upto") == "3" and _flag(cmd, "--perturbation") == "color_shift",
               "perturbation flags must pass through")
        _check(d.endswith(os.path.join("color_shift_upto_seen3", "libero_10_task2")), "output layout: %s" % d)
    _check(_refused(common + ["--method", "ogpo", "--checkpoint", ogpo, "--tasks", "libero_10:5"]),
           "a task other than the run's must be refused")
    _check(_refused(common + ["--method", "ogpo", "--checkpoint", ogpo, "--action_steps", "1"]),
           "acting settings of a trained method must not be overridable")

    # qc
    qc = os.path.join(root, "qc")
    _touch(os.path.join(qc, "critic.pt"))
    _summary(qc, task_id=5, suite="libero_10", chunk_h=10, n_candidates=16, denoise_steps=10, episode_length=520)
    (d, cmd, _), = ed.jobs(ed.parse_args(common + ["--method", "qc", "--checkpoint", qc]))
    _check(cmd[1].endswith("src/qc_eval.py") and "--base_only" not in cmd and
           _flag(cmd, "--n_candidates") == "16" and _flag(cmd, "--task_id") == "5", "qc command wrong: %s" % cmd)
    _check(d.endswith(os.path.join("nominal", "libero_10_task5")), "nominal output layout: %s" % d)

    # ppo / grpo: run dir through latest.txt, or one named file; recipe must match the method
    for method, recipe, tid in (("ppo", "ppo", 0), ("grpo", "grpo_standard", 2)):
        run = os.path.join(root, method)
        _touch(os.path.join(run, "ckpt", "latest.txt"), "step_000050.pt")
        _touch(os.path.join(run, "ckpt", "step_000050.pt"))
        _touch(os.path.join(run, "ckpt_ep000800.pt"))
        _summary(run, task_id=tid, suite="libero_10", chunk_h=10, denoise_steps=10, episode_length=520,
                 recipe=recipe)
        (_, cmd, _), = ed.jobs(ed.parse_args(common + ["--method", method, "--checkpoint", run]))
        _check(cmd[1].endswith("src/rlinf_eval.py") and
               _flag(cmd, "--checkpoint").endswith(os.path.join("ckpt", "step_000050.pt")),
               "%s run dir must resolve through latest.txt" % method)
        (_, cmd, _), = ed.jobs(ed.parse_args(common + ["--method", method, "--checkpoint",
                                                       os.path.join(run, "ckpt_ep000800.pt")]))
        _check(_flag(cmd, "--checkpoint").endswith("ckpt_ep000800.pt") and _flag(cmd, "--task_id") == str(tid),
               "%s milestone file must be loaded as named, with the run's task" % method)
    _check(_refused(common + ["--method", "ppo", "--checkpoint", os.path.join(root, "grpo")]),
           "a GRPO run must not be evaluated as ppo")

    # base: every task in --tasks, 10 actions per decision unless told otherwise
    jobs = ed.jobs(ed.parse_args(common + ["--method", "base", "--tasks", "libero_10:0,libero_10:2,libero_10:5"]))
    _check(len(jobs) == 3 and all("--base_only" in c and _flag(c, "--chunk_h") == "10" for _, c, _ in jobs),
           "base must run qc_eval --base_only once per task at 10 actions per decision")
    (_, cmd, _), = ed.jobs(ed.parse_args(common + ["--method", "base", "--tasks", "libero_10:2",
                                                   "--action_steps", "1"]))
    _check(_flag(cmd, "--chunk_h") == "1", "--action_steps must set the base policy's actions per decision")

    # flow_rl_ppo, and the original no --method usage
    (_, cmd, _), = ed.jobs(ed.parse_args(common + ["--checkpoint", "base", "--tasks", "libero_10:2"]))
    _check(cmd[1].endswith("src/eval_cli.py") and "--base_only" in cmd and _flag(cmd, "--noise_key") == "task" and
           _flag(cmd, "--action_steps") == "1", "the original usage must still reach eval_cli.py")

    # in-progress run: trainer defaults, and the task must be named
    live = os.path.join(root, "live")
    for f in ("actor.pt", "critic.pt", "train_state.json"):
        _touch(os.path.join(live, "checkpoints", "3", f))
    _check(_refused(common + ["--method", "ogpo", "--checkpoint", os.path.join(live, "checkpoints", "3")]),
           "a run that records no task needs --tasks")
    (_, cmd, _), = ed.jobs(ed.parse_args(common + ["--method", "ogpo", "--checkpoint",
                                                   os.path.join(live, "checkpoints", "3"), "--tasks", "libero_10:0"]))
    _check(_flag(cmd, "--chunk_h") == "10" and _flag(cmd, "--task_id") == "0", "defaults for a run in progress")

    # argument errors
    for bad in (["--method", "base", "--perturbation", "brightness"],
                ["--method", "base", "--perturb_at", "2"],
                ["--method", "base", "--checkpoint", "x"],
                ["--method", "qc"]):
        try:
            ed.parse_args(common + bad)
            raise AssertionError
        except SystemExit:
            pass
        except AssertionError:
            raise SystemExit("must be refused: %s" % bad)
    print("EVAL_DISPATCH_PASS")


if __name__ == "__main__":
    main()
