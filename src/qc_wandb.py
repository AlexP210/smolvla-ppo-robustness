# Copyright 2026 the course project authors.
# Licensed under the Apache License, Version 2.0.
"""Optional Weights & Biases logging for the QC best-of-N scripts.

wandb is imported lazily and only when a run is not disabled. Every call is guarded: a wandb failure becomes a
warning on stdout and logging switches itself off, so training is never interrupted. Nothing is ever prompted for.
Only run configuration, metrics, the paired-eval table and (at the end) the summary and critic artifacts are sent;
filesystem paths (which can carry account names) are replaced by the checkpoint revision string.
"""

from __future__ import annotations

import importlib
import os
import subprocess
from collections import deque
from typing import Dict, Optional

PATH_KEYS = ("output_dir", "base_policy")


def resolve_mode(mode: str, environ=None, netrc_path: Optional[str] = None) -> str:
    """auto -> online when credentials exist (WANDB_API_KEY or an api.wandb.ai entry in ~/.netrc), else offline."""
    if mode != "auto":
        return mode
    environ = os.environ if environ is None else environ
    if environ.get("WANDB_API_KEY"):
        return "online"
    path = netrc_path or os.path.expanduser("~/.netrc")
    try:
        with open(path) as fh:
            if "api.wandb.ai" in fh.read():
                return "online"
    except OSError:
        pass
    return "offline"


def checkpoint_revision(base_policy: str) -> str:
    p = str(base_policy).rstrip("/")
    if "snapshots/" in p:
        return p.split("snapshots/")[-1].split("/")[0]
    return os.path.basename(p)


def git_commit(repo: Optional[str] = None) -> str:
    repo = repo or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class WandbLogger:
    """Thin guarded wrapper. `wandb_module` lets tests inject a stub."""

    def __init__(self, args, output_dir: str, mode: str = "auto", project: str = "smolvla-qc-bon",
                 run_name: Optional[str] = None, extra_config: Optional[dict] = None, wandb_module=None):
        self.wandb = None
        self.run = None
        self.mode = resolve_mode(mode)
        self.rolling = deque(maxlen=50)
        self.t0 = None
        if self.mode == "disabled":
            return
        try:
            os.environ["WANDB_DIR"] = os.path.join(output_dir, "wandb")
            os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)
            os.environ["WANDB_SILENT"] = "true"
            os.environ["WANDB_MODE"] = self.mode
            if wandb_module is None:
                # importlib keeps the optional dependency out of the static import gate
                wandb_module = importlib.import_module("wandb")
            self.wandb = wandb_module
            cfg = {k: v for k, v in dict(vars(args)).items() if k not in PATH_KEYS}
            cfg.update({"checkpoint_revision": checkpoint_revision(getattr(args, "base_policy", "")),
                        "git_commit": git_commit(), "task_id": getattr(args, "task_id", None),
                        "seed": getattr(args, "seed", None), "num_envs": getattr(args, "num_envs", None),
                        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "")})
            cfg.update(extra_config or {})
            kw = dict(project=project, name=run_name, config=cfg, mode=self.mode, reinit=True)
            try:
                kw["settings"] = self.wandb.Settings(disable_git=True, x_disable_meta=True,
                                                     x_save_requirements=False)
            except Exception:
                pass
            self.run = self.wandb.init(**kw)
            try:
                self.wandb.define_metric("*", step_metric="env_steps")
            except Exception:
                pass
        except Exception as exc:
            self._warn("init", exc)

    def _warn(self, what, exc):
        print("  [wandb] warning: %s failed (%s: %s); wandb logging switched off"
              % (what, type(exc).__name__, exc), flush=True)
        self.run = None

    @property
    def active(self) -> bool:
        return self.run is not None

    def _log(self, data: dict, step: int):
        if not self.active:
            return
        try:
            self.wandb.log(data, step=int(step))
        except Exception as exc:
            self._warn("log", exc)

    def log_record(self, rec: dict) -> None:
        """Mirror one metrics.jsonl record. Step is total env steps; episodes and wall clock ride along."""
        if not self.active:
            return
        step = int(rec.get("env_steps", 0))
        if self.t0 is None:
            self.t0 = rec.get("t", 0.0)
        base = {"env_steps": step, "wall_clock_s": float(rec.get("t", 0.0)) - float(self.t0)}
        kind = rec.get("type")
        if kind == "episode":
            self.rolling.append(float(rec["success"]))
            d = dict(base, episodes=rec["episode"], **{
                "train/ep_success": float(rec["success"]),
                "train/ep_success_rolling50": sum(self.rolling) / len(self.rolling),
                "train/ep_steered": float(rec["steered"]), "train/ep_decisions": rec["decisions"]})
        elif kind == "train":
            d = dict(base, episodes=rec["episodes"])
            for k, v in rec.items():
                if k in ("type", "t", "env_steps", "episodes") or v is None:
                    continue
                d["train/" + k] = float(v)
        else:
            return
        self._log(d, step)

    def log_eval(self, summ: dict, step: int, episodes: int) -> None:
        """Scalars plus a per-init-state table (init_state, base_success, steered_success, flip)."""
        if not self.active:
            return
        try:
            rows = []
            for st, r in summ.get("per_init_state", {}).items():
                b, s = r["base"], r["steered"]
                flip = "none" if b == s else ("fail_to_success" if s > b else "success_to_fail")
                rows.append([int(st), b, s, flip, r["n"]])
            table = self.wandb.Table(columns=["init_state", "base_success", "steered_success", "flip", "n"],
                                     data=rows)
            lo_b, hi_b = summ["base"]["wilson95"]
            lo_s, hi_s = summ["steered"]["wilson95"]
            d = {"env_steps": step, "episodes": episodes, "eval/table": table,
                 "eval/base_success": summ["base"]["rate"], "eval/steered_success": summ["steered"]["rate"],
                 "eval/base_ci_low": lo_b, "eval/base_ci_high": hi_b,
                 "eval/steered_ci_low": lo_s, "eval/steered_ci_high": hi_s,
                 "eval/sign_test_p": summ["sign_test_p"]}
            d.update({"eval/" + k: v for k, v in summ["flips"].items()})
            self._log(d, step)
        except Exception as exc:
            self._warn("eval table", exc)

    def finish(self, summary_path: Optional[str] = None, critic_path: Optional[str] = None) -> None:
        """Upload the summary and final critic as artifacts (once), then close the run. Never raises."""
        if self.wandb is None:
            return
        try:
            if self.active:
                for name, kind, path in (("qc-summary", "summary", summary_path),
                                         ("qc-critic", "model", critic_path)):
                    if path and os.path.exists(path):
                        art = self.wandb.Artifact(name, type=kind)
                        art.add_file(path)
                        self.run.log_artifact(art)
        except Exception as exc:
            self._warn("artifact upload", exc)
        try:
            self.wandb.finish()
        except Exception as exc:
            print("  [wandb] warning: finish failed (%s)" % exc, flush=True)
        self.run = None


def add_wandb_args(ap) -> None:
    ap.add_argument("--wandb_project", default="smolvla-qc-bon")
    ap.add_argument("--wandb_run_name", default=None)
    ap.add_argument("--wandb_mode", default="auto", choices=("auto", "online", "offline", "disabled"))
