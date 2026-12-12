#!/usr/bin/env python3
# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""CPU checks for the guarded wandb wrapper: disabled mode, a stub module, and failure downgrade. No wandb needed."""

import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from qc_wandb import WandbLogger, checkpoint_revision, resolve_mode  # noqa: E402


def _check(cond, msg):
    if not cond:
        raise SystemExit(msg)


ARGS = SimpleNamespace(task_id=2, seed=1, num_envs=4, base_policy="/x/y/snapshots/abc123/", output_dir="/o")
SUMM = {"base": {"rate": 0.4, "wilson95": [0.3, 0.5]}, "steered": {"rate": 0.5, "wilson95": [0.4, 0.6]},
        "flips": {"both_success": 1, "both_fail": 1, "fail_to_success": 2, "success_to_fail": 0},
        "sign_test_p": 0.5, "per_init_state": {"0": {"n": 1, "base": 0, "steered": 1}}}


class Stub:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    class Settings:
        def __init__(self, **kw):
            pass

    class Table:
        def __init__(self, columns, data):
            self.columns, self.data = columns, data

    class Artifact:
        def __init__(self, name, type):
            self.name = name

        def add_file(self, p):
            pass

    def init(self, **kw):
        self.calls.append(("init", kw))
        if self.fail == "init":
            raise RuntimeError("boom")
        outer = self
        return SimpleNamespace(log_artifact=lambda a: outer.calls.append(("artifact", a.name)))

    def define_metric(self, *a, **k):
        pass

    def log(self, data, step=None):
        self.calls.append(("log", data, step))
        if self.fail == "log":
            raise RuntimeError("boom")

    def finish(self):
        self.calls.append(("finish",))


def test_mode_resolution():
    _check(resolve_mode("auto", environ={}, netrc_path="/nonexistent") == "offline", "no creds -> offline")
    _check(resolve_mode("auto", environ={"WANDB_API_KEY": "k"}) == "online", "key -> online")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "n")
    open(p, "w").write("machine api.wandb.ai login user password x\n")
    _check(resolve_mode("auto", environ={}, netrc_path=p) == "online", "netrc -> online")
    _check(resolve_mode("disabled") == "disabled", "explicit mode wins")
    _check(checkpoint_revision("/a/snapshots/rev1/") == "rev1", "revision from snapshot path")


def test_disabled_never_imports():
    wb = WandbLogger(ARGS, tempfile.mkdtemp(), mode="disabled")
    wb.log_record({"type": "episode", "success": True, "episode": 1, "env_steps": 10, "steered": False,
                   "decisions": 3, "t": 1.0})
    wb.log_eval(SUMM, 10, 1)
    wb.finish()
    _check(not wb.active and wb.wandb is None, "disabled must stay inert")


def test_stub_logs_everything_once():
    stub = Stub()
    d = tempfile.mkdtemp()
    wb = WandbLogger(ARGS, d, mode="offline", wandb_module=stub)
    cfg = stub.calls[0][1]["config"]
    _check(cfg["checkpoint_revision"] == "abc123" and "base_policy" not in cfg and "output_dir" not in cfg,
           "config carries the revision and no paths")
    _check({"git_commit", "task_id", "seed", "num_envs", "gpu"} <= set(cfg), "config fields")
    _check(os.environ.get("WANDB_SILENT") == "true" and os.environ["WANDB_DIR"] == os.path.join(d, "wandb"), "env")
    for i in range(3):
        wb.log_record({"type": "episode", "success": i == 0, "episode": i + 1, "env_steps": 10 * (i + 1),
                       "steered": True, "decisions": 52, "t": 5.0 + i})
    wb.log_record({"type": "train", "env_steps": 40, "episodes": 3, "td_loss": 0.1, "q_gain": 0.2,
                   "utd": 4.0, "env_steps_per_s": 9.0, "buffer": 100, "grad_norm": 1.0, "t": 9.0})
    wb.log_eval(SUMM, 40, 3)
    sm = os.path.join(d, "s.json")
    open(sm, "w").write("{}")
    wb.finish(summary_path=sm, critic_path=sm)
    logs = [c for c in stub.calls if c[0] == "log"]
    _check(abs(logs[2][1]["train/ep_success_rolling50"] - 1 / 3) < 1e-9 and logs[2][2] == 30, "rolling, step")
    _check(logs[3][1]["train/q_gain"] == 0.2 and logs[3][1]["train/utd"] == 4.0, "train metrics")
    ev = logs[4][1]
    _check(ev["eval/base_success"] == 0.4 and ev["eval/fail_to_success"] == 2 and "eval/table" in ev, "eval")
    _check(ev["eval/table"].data[0][3] == "fail_to_success", "flip direction")
    _check([c for c in stub.calls if c[0] == "artifact"] == [("artifact", "qc-summary"), ("artifact", "qc-critic")],
           "artifacts at the end only")
    _check(stub.calls[-1] == ("finish",), "finish called")


def test_failures_are_warnings():
    for mode in ("init", "log"):
        stub = Stub(fail=mode)
        wb = WandbLogger(ARGS, tempfile.mkdtemp(), mode="offline", wandb_module=stub)
        wb.log_record({"type": "episode", "success": True, "episode": 1, "env_steps": 1, "steered": False,
                       "decisions": 1, "t": 0.0})
        wb.log_eval(SUMM, 1, 1)
        wb.finish()
        _check(not wb.active, "a failure switches logging off without raising")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
