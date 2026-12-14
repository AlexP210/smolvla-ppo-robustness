"""Wait for QC, calibrate OGPO, then dispatch the seed-ordered matrix."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time

from experiment_results import MATRIX, load, metrics, refresh, replace, rows, run_paths, validate_eval

from run_ogpo import ACTOR_FLAGS as PRODUCTION_ACTOR_FLAGS, EVAL_EPISODES, TRAIN_EPISODES, fast_train_flags, resolve_base_policy

REPO = Path(__file__).resolve().parents[1]
GPUS = (0,)
NUM_ENVS = 4
PILOT_MIN_MIB = 11_500
CUDA_BUDGET_MIB = 9_000
PILOTS = ((4, 16), (8, 32), (16, 32), (32, 16))
ACTOR_FLAGS = ("--actor_every", "4", *PRODUCTION_ACTOR_FLAGS)
POLL = 30
STAGGER = 100
OOM = re.compile(r"out of memory|CUBLAS_STATUS_ALLOC_FAILED|offscreen framebuffer is not complete", re.I)
UNSTABLE = re.compile(r"FAIL FloatingPointError:|OGPO success collapsed", re.I)


class GateFailure(RuntimeError):
    """A failed experiment gate requires intervention."""


@dataclass(frozen=True)
class Launch:
    code: int
    peak_mib: int
    log: Path


def dump(path, obj):
    replace(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def output_valid(path, task, seed, kind, *, episodes=100, legacy=False):
    try:
        return validate_eval(path, task, seed, kind, episodes, legacy=legacy)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def training_complete(path, task, seed, *, reason="max_episodes", episodes=800, post_warm=0, config=None):
    try:
        info = load(path / "summary.json")
        checkpoint = load(path / "train_state.json")
        names = ("critic.pt", "actor.pt", "buffer.pt")
        fields = ("actor_batch", "group") if config and config.get("fast_profiles") else ("actor_batch", "group", "num_envs")
        settings_match = config is None or all(info["args"][field] == config[field] for field in fields)
        return (settings_match and info["stop_reason"] == reason and info["args"]["task_id"] == task
                and info["args"]["seed"] == seed and info["episodes"] >= episodes
                and info.get("post_warm_episodes", 0) >= post_warm
                and all(checkpoint[key] == info[key] for key in ("episodes", "actor_steps", "env_steps"))
                and info["actor_steps"] > 0 and all((path / name).stat().st_size > 0 for name in names))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def gpu_memory(gpu):
    try:
        data = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                                        "--format=csv,noheader,nounits", "-i", str(gpu)], text=True,
                                       stderr=subprocess.DEVNULL, timeout=10)
        free, total = (int(value) for value in data.strip().split(","))
        return free, total
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def fast_profile(gpu, active_count, free_mib, evaluating):
    """Select a measured worker size with room for EGL and other processes."""
    if active_count >= (2 if gpu == 1 else 1):
        return None
    if evaluating:
        return {"eval_min_mib": 8500} if free_mib >= 8500 else None
    if active_count == 0 and gpu == 1 and free_mib >= 19500:
        return {"worker_envs": 16, "worker_microbatch": 8, "train_min_mib": 19500, "budget_mib": 12500}
    if active_count == 0 and gpu == 5 and free_mib >= 18000:
        return {"worker_envs": 16, "worker_microbatch": 4, "train_min_mib": 18000, "budget_mib": 10500}
    if free_mib >= 12000:
        return {"worker_envs": 4, "worker_microbatch": 4, "train_min_mib": 12000, "budget_mib": 9000}
    return None


def gpu_list(raw):
    try:
        values = tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU list must contain only nonnegative indices") from exc
    if not values or len(set(values)) != len(values) or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("GPU list must contain distinct nonnegative indices")
    return values


def matrix_jobs(path):
    result = []
    for line in path.read_text().splitlines():
        words = line.partition("#")[0].split()
        if not words:
            continue
        if len(words) != 3 or words[0] != "ogpo":
            raise ValueError(f"invalid OGPO job: {line!r}")
        result.append(tuple(int(word) for word in words[1:]))
    if result != MATRIX:
        raise ValueError("OGPO matrix must use seed order, and task order 2, 5, 0 within each seed")
    return result


def pilot_result(path, launch, batch, group):
    _, records = metrics(path) if (path / "metrics.jsonl").exists() else ([], [])
    updated = [row for row in records if row.get("t_actor_s") and row.get("actor_steps", 0) >= 5]
    result = {"actor_batch": batch, "group": group, "num_envs": NUM_ENVS, "eligible": False, "exit_code": launch.code,
              "logged_update_windows": len(updated), "device_peak_mib": launch.peak_mib, "log": str(launch.log)}
    for key in ("ratio_mean", "clip_frac", "adv_zero_frac", "td_loss", "pg_loss", "bc_loss"):
        values = [row[key] for row in updated if key in row and math.isfinite(row[key])]
        if values:
            result[f"{key}_range"] = [min(values), max(values)]
    if not updated:
        return result
    try:
        speed = statistics.median(row["env_steps_per_s"] for row in updated)
        warm = [row for row in records if row["env_steps"] <= 1500]
        warm_speed = statistics.median(row["env_steps_per_s"] for row in warm) if warm else speed
        # The task-2 QC seeds span roughly 220k–255k steps. Use 240k for the pilot projection.
        hours = (20_000 / warm_speed + 220_000 / speed) / 3600
        peak = max(launch.peak_mib, math.ceil(max(row["gpu_reserved_gb"] for row in updated) * 1024))
        result.update(eligible=launch.code == 0 and len(updated) >= 2 and peak < 20_480,
                      estimated_hours=hours, peak_mib=peak, env_steps_per_s=speed)
        result.update({key: statistics.median(row[key] for row in updated)
                       for key in ("t_actor_s", "t_critic_s", "t_sample_s")})
    except (KeyError, ZeroDivisionError, ValueError) as exc:
        result.update(eligible=False, reason=str(exc))
    return result


def choose_pilot(results):
    feasible = [row for row in results if row["eligible"]]
    if not feasible:
        raise GateFailure("no pilot completed within the memory limits with enough update measurements")
    within_target = [row for row in feasible if row.get("estimated_hours", 0) <= 7.2]
    if within_target:
        return max(within_target, key=lambda row: (row["actor_batch"] * row["group"], row["group"]))
    return min(feasible, key=lambda row: row["estimated_hours"])


def smoke_stats(path, first_actor_step=0):
    _, records = metrics(path)
    updated = [row for row in records if row["actor_steps"] > first_actor_step and "ratio_mean" in row]
    if not updated:
        raise GateFailure("smoke has no logged actor updates")
    fields = ("td_loss", "pg_loss", "bc_loss", "ratio_mean", "clip_frac", "adv_zero_frac", "adv_abs",
              "actor_grad_norm", "gpu_peak_gb", "gpu_reserved_gb")
    bounds = {}
    for key in fields:
        values = [r[key] for r in updated]
        if not all(math.isfinite(v) for v in values):
            raise GateFailure(f"smoke has a non-finite {key}")
        bounds[key] = [min(values), max(values)]
    for key in ("clip_frac", "adv_zero_frac"):
        if not 0 <= bounds[key][0] <= bounds[key][1] <= 1:
            raise GateFailure(f"smoke has an invalid {key}")
    if not 0.95 <= bounds["ratio_mean"][0] <= bounds["ratio_mean"][1] <= 1.05:
        raise GateFailure("smoke mean probability ratio left [0.95, 1.05]")
    if bounds["clip_frac"][0] >= 0.99 or bounds["adv_zero_frac"][0] >= 1:
        raise GateFailure("smoke clipped nearly every ratio or yielded no nonzero conservative advantages")
    if bounds["actor_grad_norm"][1] <= 0 or bounds["bc_loss"][1] <= 0:
        raise GateFailure("smoke lacks actor or success-buffer learning")
    if not any(row["critic_steps"] > 0 for row in updated):
        raise GateFailure("smoke lacks critic updates")
    if bounds["gpu_reserved_gb"][1] >= 20:
        raise GateFailure("smoke reached the 20 GiB torch memory limit")
    return bounds


def weight_delta(before, after):
    # Import at the CPU checkpoint check so dispatch setup can be tested without loading tensors.
    import torch

    def values(path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        return state["actor_steps"], state["expert"]

    a_steps, a = values(before)
    b_steps, b = values(after)
    if b_steps <= a_steps:
        raise GateFailure("restored actor counter did not advance")
    changes = {}
    for label in ("live", "ema"):
        differences = [float((x - y).abs().max()) for x, y in zip(a[label], b[label], strict=True)]
        changes[label] = max(differences)
        if not all(map(math.isfinite, differences)) or changes[label] <= 0:
            raise GateFailure(f"restored {label} weights did not change finitely")
    return changes


class Queue:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.state = self.root / "queue"
        self.state.mkdir(parents=True, exist_ok=True)
        self.log = self.state / "queue.log"
        self.lease = None
        self.stop = threading.Event()

    def say(self, message):
        line = f"{time.strftime('%F %T %Z')} {message}"
        with self.log.open("a") as out:
            out.write(line + "\n")
        print(line, flush=True)

    @contextmanager
    def exclusive(self):
        with (self.state / "runner.lock").open("a") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise GateFailure("another OGPO runner or one of its GPU children holds the queue lock") from exc
            self.lease = lease.fileno()
            yield

    def freest(self, minimum):
        while True:
            free = [(memory[0], -rank, gpu) for rank, gpu in enumerate(self.args.gpus)
                    if (memory := gpu_memory(gpu)) is not None and memory[0] >= minimum]
            if free:
                return max(free)[2]
            self.say(f"waiting for {minimum} MiB free on eligible GPUs {self.args.gpus}")
            time.sleep(POLL)

    def launch(self, gpu, minimum, command, log, hours, run_id, *, budget_mib=None):
        if gpu not in self.args.gpus:
            raise GateFailure(f"GPU {gpu} is outside the allowed set")
        verify = gpu_memory(gpu)
        if verify is None or verify[0] < minimum:
            return None
        mapping = subprocess.check_output([str(REPO / "scripts/egl_for_gpu.sh"), str(gpu)], text=True).split()
        visible, egl = mapping
        if visible.split(",")[0] != str(gpu) or egl not in visible.split(","):
            raise GateFailure(f"invalid CUDA/EGL mapping for GPU {gpu}: {mapping}")
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=visible, MUJOCO_EGL_DEVICE_ID=egl, WANDB_RUN_ID=run_id, WANDB_RESUME="allow")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "1"
        verify = gpu_memory(gpu)
        if verify is None or verify[0] < minimum:
            return None
        initial_free = verify[0]
        if command[2].endswith(("/train_ogpo.py", "/ogpo_eval.py")):
            env["OGPO_SDPA"] = "1"
            env["OGPO_CUDA_BUDGET_MIB"] = str(budget_mib if budget_mib is not None else min(CUDA_BUDGET_MIB, minimum - 2500))
        log.parent.mkdir(parents=True, exist_ok=True)
        self.say(f"launch gpu={gpu} EGL={egl} free={initial_free} MiB log={log}")
        peak = 0
        with log.open("a") as out:
            out.write(shlex.join(command) + "\n")
            out.flush()
            proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=() if self.lease is None else (self.lease,))
            end = time.monotonic() + hours * 3600
            try:
                while proc.poll() is None:
                    if self.stop.is_set():
                        return Launch(125, peak, log)
                    if time.monotonic() >= end:
                        self.say(f"deadline reached for pid {proc.pid} ({log})")
                        return Launch(124, peak, log)
                    memory = gpu_memory(gpu)
                    if memory is not None:
                        peak = max(peak, initial_free - memory[0])
                        if "OGPO_CUDA_BUDGET_MIB" in env and memory[0] < 768:
                            self.say(f"GPU {gpu} memory pressure: releasing our worker {proc.pid}")
                            out.write("Recoverable memory pressure: own worker stopped to avoid out of memory.\n")
                            out.flush()
                            return Launch(75, peak, log)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                return Launch(proc.returncode, peak, log)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()

    def run_id(self, kind, name):
        namespace = hashlib.sha256(str(self.root).encode()).hexdigest()[:8]
        return f"{kind}_{name}_{namespace}"

    def train(self, gpu, minimum, path, task, seed, batch, group, flags, hours, *, disabled=False, budget_mib=None):
        path.mkdir(parents=True, exist_ok=True)
        log = self.next_attempt(path, "train", suffix=".log")
        command = [sys.executable, "-u", str(REPO / "src/train_ogpo.py"), "--task_id", str(task), "--seed", str(seed),
                   "--base_policy", str(self.args.base_policy), "--output_dir", str(path), "--num_envs", str(NUM_ENVS), "--actor_microbatch", "4",
                   "--actor_batch", str(batch), "--group", str(group), "--resume", "--abort_on_collapse", *ACTOR_FLAGS,
                   "--wandb_project", "smolvla-ogpo", "--wandb_run_name", path.name,
                   "--wandb_mode", "disabled" if disabled else self.args.wandb_mode, *flags]
        return self.launch(gpu, minimum, command, log, hours, self.run_id("ogpo_train", path.name), budget_mib=budget_mib)

    @staticmethod
    def next_attempt(path, phase, *, suffix=""):
        attempt = 1
        while (name := path / f"{phase}_{attempt:02d}{suffix}").exists():
            attempt += 1
        return name

    def eval(self, gpu, minimum, raw, target, task, seed, kind, envs, *, episodes=EVAL_EPISODES, disabled=False, budget_mib=None):
        attempt = self.next_attempt(target.with_name(target.name + "_attempts"), "eval")
        log = attempt / "process.log"
        critic = target / "critic_ep801.pt" if target.name == "final_eval_ep801" else raw / "critic.pt"
        if not critic.exists():
            raise GateFailure(f"missing evaluation critic: {critic}")
        script = "qc_eval.py" if kind == "qc" else "ogpo_eval.py"
        command = [sys.executable, "-u", str(REPO / "src" / script), "--base_policy", str(self.args.base_policy),
                   "--critic", str(critic), "--output_dir", str(attempt), "--task_id", str(task), "--seed", str(seed),
                   "--episodes", str(episodes), "--num_envs", str(envs),
                   "--wandb_project", "smolvla-qc-bon" if kind == "qc" else "smolvla-ogpo",
                   "--wandb_run_name", target.name, "--wandb_mode", "disabled" if disabled else self.args.wandb_mode]
        if kind == "ogpo":
            command += ["--actor", str(raw / "actor.pt")]
        result = self.launch(gpu, minimum, command, log, 3, self.run_id(f"{kind}_eval", target.name), budget_mib=budget_mib)
        if result is None or result.code != 0:
            return result, None
        validated = output_valid(attempt, task, seed, kind, episodes=episodes)
        if validated is not None:
            if target.exists() or target.is_symlink():
                # QC's legacy or failed output stays intact. Publish the recovered pair beside it.
                target = target.with_name(target.name + "_recovered")
                if target.exists() or target.is_symlink():
                    target.rename(target.with_name(f"{target.name}.invalid_{time.time_ns()}"))
            target.symlink_to(attempt.relative_to(target.parent), target_is_directory=True)
        return result, validated

    def qc_gate(self):
        root = self.args.qc_root
        q = root / "queue"
        while True:
            count = refresh("qc", root, self.args.qc_doc, self.args.qc_figures)
            queue_log = q / "queue.log"
            log = queue_log.read_text() if queue_log.is_file() else ""
            last_queue = log.rsplit("queue start:", 1)[-1]
            locks = list((q / "locks").glob("job_*"))
            if "queue empty, all done" in last_queue and not locks:
                break
            self.say(f"QC gate {count}/9 validated, {len(locks)} active QC locks")
            time.sleep(POLL)
        for task, seed in MATRIX:
            raw, evaluation = run_paths(root, task, seed, "qc")
            legacy = (task, seed) == (2, 0)
            fallback = evaluation.with_name(evaluation.name + "_recovered")
            if (output_valid(evaluation, task, seed, "qc", legacy=legacy)
                    or output_valid(fallback, task, seed, "qc")):
                continue
            if not legacy:
                checkpoint = load(raw / "train_state.json")
                if checkpoint["episodes"] < 800:
                    raise GateFailure(f"QC {task}/{seed} finished below 800 training episodes")
            attempts = 0
            while attempts < 6:
                gpu = self.freest(5200)
                ran, valid = self.eval(gpu, 5200, raw, evaluation, task, seed, "qc", 3)
                if ran is None:
                    continue
                if valid:
                    self.say(f"validated recovered QC evaluation for task {task} seed {seed}")
                    break
                attempts += 1
                self.say(f"QC recovery attempt {attempts} failed for task {task} seed {seed}; {ran.log}")
                time.sleep(POLL)
            else:
                raise GateFailure(f"QC evaluation recovery failed for task {task} seed {seed}")
            refresh("qc", root, self.args.qc_doc, self.args.qc_figures)
        if refresh("qc", root, self.args.qc_doc, self.args.qc_figures) != 9:
            raise GateFailure("QC results still fail validation")
        self.say("QC queue drained and all nine evaluation pairs verified")

    def get_calibration(self):
        calibration = self.state / "calibration.json"
        if calibration.exists():
            saved = load(calibration)
            if saved["base_policy"] != str(self.args.base_policy.resolve()):
                raise GateFailure("the base policy differs from the calibrated checkpoint")
            return saved
        tuning = self.root / "tuning"
        candidates = []
        gpu = None
        for batch, group in PILOTS:
            directory = tuning / f"b{batch}_g{group}_shared"
            record = directory / "pilot.json"
            if record.exists():
                saved = load(record)
                if saved.get("unstable"):
                    raise GateFailure(f"numerical instability in pilot {saved['log']}")
                candidates.append(saved)
                continue
            flags = [
                "--max_hours", "0.20", "--max_env_steps", "4000", "--start_training_steps", "1500",
                "--min_buffer", "200", "--log_every", "20",
            ]
            launch = None
            while launch is None:
                gpu = self.freest(PILOT_MIN_MIB)
                launch = self.train(gpu, PILOT_MIN_MIB, directory, 2, 0, batch, group, flags, 0.25, disabled=True)
                if launch is None:
                    time.sleep(POLL)
            log = launch.log.read_text(errors="replace")
            result = pilot_result(directory, launch, batch, group)
            result["unstable"] = bool(UNSTABLE.search(log))
            dump(record, result)
            candidates.append(result)
            self.say(f"task-2 throughput B={batch}, G={group}: {result}")
            if result["unstable"]:
                raise GateFailure(f"numerical instability in pilot {launch.log}")
            if (result["eligible"] and result["estimated_hours"] > 7.2
                    and result.get("adv_zero_frac_range", [1])[0] < 1
                    and result.get("ratio_mean_range", [0, 2])[0] >= 0.95
                    and result["ratio_mean_range"][1] <= 1.05):
                self.say("pilot passed stability and is already above the time target; deferring larger batches")
                break
        chosen = dict(choose_pilot(candidates))
        # CUDA reserved memory excludes the simulator workers and driver. Keep at least a 2 GiB margin.
        chosen["train_min_mib"] = max(PILOT_MIN_MIB, chosen["peak_mib"] + 1536)
        chosen["eval_min_mib"] = 7_500
        chosen["gpu"] = gpu
        chosen["pilots"] = candidates
        chosen["actor_flags"] = list(ACTOR_FLAGS)
        chosen["base_policy"] = str(self.args.base_policy.resolve())
        dump(calibration, chosen)
        self.say(f"pilot selection B={chosen['actor_batch']} G={chosen['group']} projected {chosen['estimated_hours']:.2f} h")
        return chosen

    def smoke_gate(self, config):
        marker = self.state / "smoke_pass.json"
        if marker.exists():
            return
        path = self.root / "tuning" / "smoke_t2_s0"
        if any(UNSTABLE.search(log.read_text(errors="replace")) for log in path.glob("train_*.log")):
            raise GateFailure(f"previous smoke attempt was numerically unstable: {path}")
        minimum = config["train_min_mib"]
        gpu = config["gpu"]
        batch, group = config["actor_batch"], config["group"]

        def train_to(episodes):
            attempts = 0
            while True:
                gpu = self.freest(minimum)
                result = self.train(gpu, minimum, path, 2, 0, batch, group,
                                    ["--post_warm_episodes", str(episodes), "--log_every", "5",
                                     "--ckpt_every_min", "5"], max(2, config["estimated_hours"] * 0.35), disabled=True)
                if result is not None:
                    if result.code == 0:
                        return result
                    attempts += 1
                    if attempts >= 3 or not OOM.search(result.log.read_text(errors="replace")):
                        raise GateFailure(f"smoke training failed rc={result.code}: {result.log}")
                    self.say(f"smoke memory recovery attempt {attempts}: {result.log}")
                time.sleep(POLL)

        snapshot = path / "before_restore"
        saved = snapshot / "summary.json"
        if not saved.is_file():
            if not training_complete(path, 2, 0, reason="post_warm_episodes", episodes=60, post_warm=60, config=config):
                launch = train_to(60)
                if launch.peak_mib >= 20_480:
                    raise GateFailure(f"smoke reached 20 GiB on GPU {gpu}")
            if not training_complete(path, 2, 0, reason="post_warm_episodes", episodes=60, post_warm=60, config=config):
                raise GateFailure("smoke failed to save the 60-episode checkpoint")
            snapshot.mkdir(parents=True, exist_ok=True)
            for name in ("actor.pt", "critic.pt", "train_state.json", "summary.json"):
                dest = snapshot / name
                if not dest.exists():
                    os.link((path / name).resolve(strict=True), dest)
        before = load(saved)
        if not training_complete(path, 2, 0, reason="post_warm_episodes", episodes=62, post_warm=62, config=config):
            restored = train_to(62)
            if restored.peak_mib >= 20_480 or "[resume] critic, actor and " not in restored.log.read_text(errors="replace"):
                raise GateFailure(f"smoke failed its checkpoint restoration or memory check: {restored.log}")
        after = load(path / "summary.json")
        if after["post_warm_episodes"] != 62 or after["actor_steps"] <= before["actor_steps"]:
            raise GateFailure("smoke did not progress past restoration")
        diagnostics = smoke_stats(path)
        updated = weight_delta(snapshot / "actor.pt", path / "actor.pt")
        target = path.with_name(path.name + "_eval")
        valid = output_valid(target, 2, 0, "ogpo", episodes=6)
        attempts = 0
        while not valid and attempts < 2:
            gpu = self.freest(config["eval_min_mib"])
            result, valid = self.eval(gpu, config["eval_min_mib"], path, target, 2, 0, "ogpo", 3,
                                      episodes=6, disabled=True)
            if result is not None:
                attempts += 1
            if not valid:
                time.sleep(POLL)
        if not valid:
            raise GateFailure("smoke did not validate all three evaluation arms")
        dump(marker, {"warm_episodes": before["warm_episodes"], "warm_successes": before["warm_successes"],
                      "smoke_steered_episodes": before["post_warm_episodes"], "restored_actor_steps": after["actor_steps"],
                      "actor_steps_before": before["actor_steps"], "weight_updates": updated, "metrics": diagnostics,
                      "eval_episodes_per_arm": 6, "eval_seconds": valid["seconds"]})
        self.say("smoke verified actor and critic updates, checkpoint restoration and all three eval arms")

    def job(self, gpu, task, seed, config):
        path, target = run_paths(self.root, task, seed, "ogpo")
        prefix = f"task={task} seed={seed} gpu={gpu}"
        if not training_complete(path, task, seed, config=config):
            attempts = list(path.glob("train_*.log"))
            if any(UNSTABLE.search(log.read_text(errors="replace")) for log in attempts):
                raise GateFailure(f"{prefix} a prior training attempt was numerically unstable or collapsed")
            if len(attempts) >= (7 if config.get("finish_last_fast") else 3):
                raise GateFailure(f"{prefix} training has exhausted its retry limit")
            flags = ["--max_episodes", str(TRAIN_EPISODES)]
            if config.get("fast_profiles"):
                flags += fast_train_flags(config["worker_envs"], config["worker_microbatch"])
            result = self.train(gpu, config["train_min_mib"], path, task, seed, config["actor_batch"],
                                config["group"], flags, max(14, config.get("estimated_hours", 7.2) * 2.5),
                                budget_mib=config.get("budget_mib"))
            if result is None:
                return False
            if result.code or not training_complete(path, task, seed, config=config):
                log = result.log.read_text(errors="replace")
                if UNSTABLE.search(log):
                    raise GateFailure(f"{prefix} numerically unstable or collapsed: {result.log}")
                if not OOM.search(log) and result.code != 124:
                    raise GateFailure(f"{prefix} training failed rc={result.code}: {result.log}")
                self.say(f"{prefix} recoverable training failure rc={result.code}: {result.log}")
                return False
            self.say(f"{prefix} training checkpoint verified")
        if output_valid(target, task, seed, "ogpo") or output_valid(
                target.with_name(target.name + "_recovered"), task, seed, "ogpo"):
            return True
        attempt_count = len(list(target.with_name(target.name + "_attempts").glob("eval_*")))
        if attempt_count >= 6:
            raise GateFailure(f"{prefix} evaluation has exhausted six attempts; training checkpoint preserved")
        if config.get("finish_last_fast"):
            # Recheck all cards after releasing the learner's allocation.
            gpu, eval_envs, eval_min, eval_budget = self.final_eval_card(attempt_count)
            result, valid = self.eval(gpu, eval_min, path, target, task, seed, "ogpo", eval_envs,
                                      budget_mib=eval_budget)
        else:
            result, valid = self.eval(gpu, config["eval_min_mib"], path, target, task, seed, "ogpo", 3)
        if not valid:
            self.say(f"{prefix} evaluation pending retry; training checkpoint preserved")
        return bool(valid)

    def final_eval_card(self, attempt_count):
        profiles = ((16, 21000, 10500), (12, 17000, 9500), (8, 13000, 7800), (3, 8500, 6000))
        while True:
            options = []
            for gpu in self.args.gpus:
                memory = gpu_memory(gpu)
                if memory is None:
                    continue
                for envs, minimum, budget in profiles[min(attempt_count, len(profiles) - 1):]:
                    if memory[0] >= minimum:
                        options.append((envs, memory[0], gpu, minimum, budget))
                        break
            if options:
                envs, _, gpu, minimum, budget = max(options)
                return gpu, envs, minimum, budget
            self.say("waiting for enough GPU memory for the final paired evaluation")
            time.sleep(POLL)

    def status(self, jobs, active, config):
        records = []
        for task, seed in jobs:
            path, _ = run_paths(self.root, task, seed, "ogpo")
            key = (task, seed)
            marker = self.state / "done" / f"ogpo_{task}_{seed}"
            stage = "complete" if marker.exists() else "pending"
            gpu = active.get(key)
            if gpu is not None:
                stage = "evaluating" if training_complete(path, task, seed, config=config) else "training"
            entry = {"task": task, "seed": seed, "stage": stage, "gpu": gpu}
            if (path / "metrics.jsonl").exists():
                ep, train = metrics(path, live=True)
                entry.update(episodes=len(ep), warmup_episodes=sum(r["env_steps"] <= 20000 for r in ep),
                             warmup_successes=sum(r["success"] for r in ep if r["env_steps"] <= 20000))
                if len(ep) > 20 and train and stage == "training":
                    speed = statistics.median(r["env_steps_per_s"] for r in train[-10:])
                    if speed > 0:
                        steps_per_ep = (ep[-1]["env_steps"] - ep[-21]["env_steps"]) / 20
                        entry["estimated_training_hours_left"] = round(steps_per_ep * (800 - len(ep)) / speed / 3600, 2)
            records.append(entry)
        dump(self.state / "status.json", records)

    def matrix(self, jobs, config):
        done = self.state / "done"
        done.mkdir(exist_ok=True)
        completed = set()
        for task, seed in jobs:
            marker = done / f"ogpo_{task}_{seed}"
            if not marker.is_file():
                continue
            path, target = run_paths(self.root, task, seed, "ogpo")
            if (training_complete(path, task, seed, config=config)
                    and (output_valid(target, task, seed, "ogpo") or output_valid(
                        target.with_name(target.name + "_recovered"), task, seed, "ogpo"))):
                completed.add((task, seed))
            else:
                archived = done / f"{marker.name}.invalid.{time.time_ns()}"
                marker.replace(archived)
                self.say(f"revalidating stale completion marker {archived}")
        active = {}
        last_launch = -math.inf
        failure = None
        fast = config.get("fast_profiles", False)
        max_workers = len(self.args.gpus) + int(fast and 1 in self.args.gpus)
        with ThreadPoolExecutor(max_workers=max_workers) as workers:
            while True:
                for key, (gpu, future) in tuple(active.items()):
                    if not future.done():
                        continue
                    del active[key]
                    task, seed = key
                    try:
                        if future.result():
                            replace(done / f"ogpo_{task}_{seed}", "validated training and evaluation\n")
                            completed.add(key)
                            self.say(f"task={task} seed={seed} complete")
                            refresh("ogpo", self.root, self.args.doc, self.args.figures, qc_root=self.args.qc_root)
                    except Exception as exc:
                        if failure is None:
                            failure = exc
                            self.stop.set()
                            self.say(f"dispatch stopped: {exc}")
                pending = [key for key in jobs if key not in completed and key not in active]
                if not active and (not pending or failure):
                    break
                if pending and failure is None and time.monotonic() - last_launch >= STAGGER:
                    occupied = [gpu for gpu, _ in active.values()]
                    task, seed = pending[0]
                    raw, _ = run_paths(self.root, task, seed, "ogpo")
                    evaluating = training_complete(raw, task, seed, config=config)
                    minimum = config["eval_min_mib"] if evaluating else config["train_min_mib"]
                    cards = self.args.gpus
                    if config.get("finish_last_fast"):
                        free_by_card = {gpu: (gpu_memory(gpu) or (0, 0))[0] for gpu in cards}
                        cards = sorted(cards, key=free_by_card.get, reverse=True)
                    elif fast:
                        order = (2, 5, 1) if evaluating else (1, 5, 2)
                        # Give each card its first worker before adding a second worker on GPU 1.
                        cards = sorted(cards, key=lambda gpu: (occupied.count(gpu), order.index(gpu) if gpu in order else 3))
                    for gpu in cards:
                        if occupied.count(gpu) >= (2 if fast and gpu == 1 else 1):
                            continue
                        memory = gpu_memory(gpu)
                        if memory is None:
                            continue
                        profile = fast_profile(gpu, occupied.count(gpu), memory[0], evaluating) if fast else (
                            {} if memory[0] >= minimum else None)
                        if profile is not None and fast and config.get("finish_last_fast") and not evaluating:
                            # Keep the measured full-size worker when it fits. Step down after a failed accelerated attempt.
                            attempts = len(list(raw.glob("train_*.log")))
                            if attempts <= 3 and memory[0] >= 22000:
                                profile = {"worker_envs": 16, "worker_microbatch": 8,
                                           "train_min_mib": 22000, "budget_mib": 12500}
                            elif attempts <= 4 and memory[0] >= 16000:
                                profile = {"worker_envs": 8, "worker_microbatch": 4,
                                           "train_min_mib": 16000, "budget_mib": 9500}
                            elif memory[0] >= 13500:
                                profile = {"worker_envs": 4, "worker_microbatch": 4,
                                           "train_min_mib": 13500, "budget_mib": 8500}
                            else:
                                profile = None
                        if profile is not None:
                            active[task, seed] = (gpu, workers.submit(self.job, gpu, task, seed, {**config, **profile}))
                            last_launch = time.monotonic()
                            break
                self.status(jobs, {key: gpu for key, (gpu, _) in active.items()}, config)
                time.sleep(POLL)
        self.status(jobs, {}, config)
        if failure:
            raise failure
        if refresh("ogpo", self.root, self.args.doc, self.args.figures, qc_root=self.args.qc_root) != len(jobs):
            raise GateFailure("not all completed OGPO evaluations could be verified for the final report")
        self.say("all nine OGPO jobs completed and validated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("gpus", type=gpu_list, nargs="?", default=GPUS)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("OGPO_RUNS", "runs/ogpo_ca")))
    parser.add_argument("--qc-root", type=Path, default=os.environ.get("QC_RUNS"))
    parser.add_argument("--base-policy", type=Path)
    parser.add_argument("--qc-doc", type=Path, default=None)
    parser.add_argument("--doc", type=Path, default=None)
    parser.add_argument("--qc-figures", type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--finish-last-fast", action="store_true", help="accelerate the last unfinished run and its evaluation")
    parser.add_argument("--fast-profiles", action="store_true", help="use the measured fast training profiles")
    parser.add_argument("--wandb-mode", choices=("auto", "online", "offline", "disabled"), default="auto")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    args.doc = args.doc or args.root / "results.md"
    args.doc.touch(exist_ok=True)
    if args.qc_root is not None:
        args.qc_root = args.qc_root.resolve()
        args.qc_doc = args.qc_doc or args.root / "qc_results.md"
        args.qc_doc.touch(exist_ok=True)
        args.qc_figures = (args.qc_figures or args.qc_root / "figures").resolve()
    args.figures = (args.figures or args.root / "figures").resolve()
    jobs = matrix_jobs(args.jobs)
    args.base_policy = resolve_base_policy(args.base_policy)
    queue = Queue(args)
    with queue.exclusive():
        queue.say(f"OGPO pipeline started with eligible GPUs={args.gpus}")
        try:
            if args.qc_root is not None:
                queue.qc_gate()
            config = queue.get_calibration()
            refresh("ogpo", queue.root, args.doc, args.figures, qc_root=args.qc_root)
            queue.smoke_gate(config)
            refresh("ogpo", queue.root, args.doc, args.figures, qc_root=args.qc_root)
            if args.finish_last_fast and sum((queue.state / "done" / f"ogpo_{task}_{seed}").is_file()
                                             for task, seed in jobs) < len(jobs) - 1:
                raise GateFailure("the final fast profile requires at least eight completed matrix jobs")
            queue.matrix(jobs, {**config, "fast_profiles": args.fast_profiles or args.finish_last_fast,
                                "finish_last_fast": args.finish_last_fast})
        except Exception as exc:
            queue.say(f"pipeline stopped: {exc}")
            raise


if __name__ == "__main__":
    main()
