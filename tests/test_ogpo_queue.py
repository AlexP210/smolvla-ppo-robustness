"""CPU tests for the gated queue, paired results and checkpoint publication."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import ogpo_queue as queue_module
from experiment_results import available_eval, validate_eval
from ogpo_agent import ExpertEMA, OgpoCritic
from ogpo_queue import GateFailure, Launch, Queue, choose_pilot, gpu_list, matrix_jobs
from plot_qc_results import after_warmup, training_success_curve
from qc_eval import summarize
from train_ogpo import STEERING_METRICS, collapsed, save_checkpoint


def assert_raises(error_type, action):
    try:
        action()
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__}")


def make_eval(directory, kind, *, legacy=False):
    directory.mkdir(parents=True)
    base = [{"episode_id": i, "mode": "base", "succ_step": 2 if i % 2 else -1, "success": bool(i % 2)}
            for i in range(100)]
    steered = [dict(r, mode="steered", success=True, succ_step=10) for r in base]
    if not legacy:
        for row in base + steered:
            row["init_state"] = row["episode_id"] % 50
    summary = summarize(base, steered)
    records = base + steered
    if kind == "ogpo":
        finetuned = [dict(r, mode="finetuned", success=i > 10, succ_step=11 if i > 10 else -1)
                     for i, r in enumerate(base)]
        summary["finetuned_vs_base"] = {k: v for k, v in summarize(base, finetuned).items() if k != "per_init_state"}
        records += finetuned
    summary["args"] = {"task_id": 2, "seed": 0, "episodes": 100, "suite": "libero_10", "episode_length": 520,
                       "chunk_h": 10, "denoise_steps": 10, "n_candidates": 16 if kind == "qc" else 8}
    (directory / "eval_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (directory / "summary.json").write_text(json.dumps(summary))
    return records


def test_paired_records_and_recovery(tmp_path):
    original = tmp_path / "legacy"
    make_eval(original, "qc", legacy=True)
    assert validate_eval(original, 2, 0, "qc", legacy=True)["flips"]["fail_to_success"] == 50
    assert_raises(KeyError, lambda: validate_eval(original, 2, 0, "qc"))

    original = tmp_path / "ogpo"
    records = make_eval(original, "ogpo")
    assert validate_eval(original, 2, 0, "ogpo")["finetuned_vs_base"]["steered"]["successes"] == 89
    records[100]["init_state"] = 49
    (original / "eval_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    assert_raises(ValueError, lambda: validate_eval(original, 2, 0, "ogpo"))
    recovered = tmp_path / "ogpo_recovered"
    records = make_eval(recovered, "ogpo")
    assert available_eval(original, 2, 0, "ogpo")[0] == recovered
    with (recovered / "eval_records.jsonl").open("a") as fh:
        fh.write(json.dumps(records[0]) + "\n")
    assert_raises(ValueError, lambda: available_eval(original, 2, 0, "ogpo"))


def test_qc_and_ogpo_warmup_filters():
    eps = [{"episode": i, "env_steps": i * 200, "steered": i > 101} for i in range(99, 104)]
    tr = [{"episodes": row["episode"], "env_steps": row["env_steps"], "steering": row["steered"],
           "td_loss": 1} for row in eps]
    episodes, training = after_warmup(eps, tr, "qc")
    assert [r["episode"] for r in episodes] == [102, 103]
    assert [r["episodes"] for r in training] == [102, 103]
    eps[3]["fully_steered"] = False
    assert [r["episode"] for r in after_warmup(eps, tr, "ogpo")[0]] == [103]


def test_training_success_curve_starts_at_first_complete_steered_window():
    episodes = [{"episode": i, "env_steps": i * 1000, "steered": i >= 102, "success": i <= 102}
                for i in range(1, 153)]
    steered, _ = after_warmup(episodes, [], "qc")
    steps, rates = training_success_curve(steered[:49])
    assert len(steps) == len(rates) == 0
    steps, rates = training_success_curve(steered)
    assert steps.tolist() == [151, 152]
    assert rates.tolist() == [1 / 50, 0]


def test_selection_pilot_tie_and_gpu_allowlist():
    assert gpu_list("5,1,2") == (5, 1, 2)
    assert gpu_list("5,3,0,4") == (5, 3, 0, 4)
    assert_raises(argparse.ArgumentTypeError, lambda: gpu_list("5,-1"))
    assert_raises(argparse.ArgumentTypeError, lambda: gpu_list("1,1"))
    assert matrix_jobs(ROOT / "scripts" / "ogpo_matrix.jobs") == queue_module.MATRIX
    assert choose_pilot([{"actor_batch": 32, "group": 16, "eligible": True},
                         {"actor_batch": 16, "group": 32, "eligible": True}])["group"] == 32
    assert_raises(GateFailure, lambda: choose_pilot([{"eligible": False}]))
    critic = OgpoCritic(2, 2, 1, k=2, hidden=4, layers=1)
    _, diagnostics = critic.select_bon(torch.zeros(1, 2), torch.zeros(1, 2), torch.rand(1, 8, 1, 7))
    assert set(diagnostics) == set(STEERING_METRICS)
    assert collapsed([0] * 30, 12, 20)
    assert not collapsed([1] * 4 + [0] * 26, 12, 20)


def test_failed_checkpoint_preserves_previous_generation(tmp_path):
    class Writable:
        def save(self, path):
            Path(path).write_bytes(b"checkpoint")

    class Unwritable:
        def save(self, path):
            raise OSError("simulated write failure")

    params = [torch.nn.Parameter(torch.ones(1))]
    ema = ExpertEMA(params, 0.005)
    opt = torch.optim.AdamW(params)
    save_checkpoint(tmp_path, Writable(), Writable(), ema, opt, {"actor_steps": 1})
    previous = (tmp_path / "checkpoint").resolve()
    assert_raises(OSError, lambda: save_checkpoint(tmp_path, Writable(), Unwritable(), ema, opt, {"actor_steps": 2}))
    assert (tmp_path / "checkpoint").resolve() == previous
    assert json.loads((tmp_path / "train_state.json").read_text())["actor_steps"] == 1
    assert (previous / "actor.pt").is_file()
    save_checkpoint(tmp_path, Writable(), Writable(), ema, opt, {"actor_steps": 2})
    # Once a newer generation is published, the old one and the half-written one are removed.
    assert not previous.exists()
    assert list((tmp_path / "checkpoints").iterdir()) == [(tmp_path / "checkpoint").resolve()]
    assert json.loads((tmp_path / "train_state.json").read_text())["actor_steps"] == 2


def make_queue(tmp_path):
    return Queue(argparse.Namespace(root=tmp_path, gpus=(5, 1, 2), doc=tmp_path / "report.md",
                                    figures=tmp_path / "figures", qc_root=tmp_path / "qc"))


def test_retry_eval_without_rerunning_training(tmp_path, monkeypatch):
    queue = make_queue(tmp_path)
    config = {"train_min_mib": 18000, "eval_min_mib": 10000, "actor_batch": 8, "group": 32, "num_envs": 8}
    training, evaluation = queue_module.run_paths(queue.root, 2, 0, "ogpo")
    config_fields = {key: config[key] for key in ("actor_batch", "group", "num_envs")}
    checkpoint = {"env_steps": 100_000, "episodes": 800, "actor_steps": 321}
    queue_module.dump(training / "train_state.json", checkpoint)
    queue_module.dump(training / "summary.json", {**checkpoint, "stop_reason": "max_episodes",
                                                    "args": {"task_id": 2, "seed": 0, **config_fields}})
    for name in ("critic.pt", "actor.pt", "buffer.pt"):
        (training / name).write_bytes(b"test")
    monkeypatch.setattr(queue, "train", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("validated training must not rerun for an eval error")))
    attempts = iter([(Launch(1, 0, training / "eval.log"), None), (Launch(0, 0, training / "eval.log"), {"valid": True})])
    monkeypatch.setattr(queue, "eval", lambda *args, **kwargs: next(attempts))
    assert not queue.job(5, 2, 0, config)
    assert not evaluation.exists()
    assert queue.job(5, 2, 0, config)


def test_dispatch_one_job_per_eligible_card_and_only_completed_moves_to_done(tmp_path, monkeypatch):
    queue = make_queue(tmp_path)
    jobs = [(2, 0), (5, 0), (0, 0)]
    config = {"train_min_mib": 18000, "eval_min_mib": 10000}
    monkeypatch.setattr(queue_module, "POLL", 0.005)
    monkeypatch.setattr(queue_module, "STAGGER", 0)
    monkeypatch.setattr(queue_module, "refresh", lambda *args, **kwargs: len(jobs))
    monkeypatch.setattr(queue_module, "gpu_memory", lambda gpu: (20000 if gpu in (5, 2) else 100, 24500))
    running = set()
    history = []
    lock = threading.Lock()

    def run(gpu, task, seed, settings):
        with lock:
            assert gpu not in running
            running.add(gpu)
            history.append((gpu, task, seed))
        time.sleep(0.025)
        with lock:
            running.remove(gpu)
        return True

    monkeypatch.setattr(queue, "job", run)
    queue.matrix(jobs, config)
    assert [entry[1:] for entry in history] == jobs
    assert {entry[0] for entry in history} == {5, 2}
    assert {p.name for p in (queue.state / "done").iterdir()} == {"ogpo_2_0", "ogpo_5_0", "ogpo_0_0"}


def test_fast_profiles_require_headroom_and_limit_duplicate_workers():
    assert queue_module.fast_profile(1, 0, 32000, False)["worker_envs"] == 16
    assert queue_module.fast_profile(1, 1, 15900, False)["worker_envs"] == 4
    assert queue_module.fast_profile(1, 1, 11999, False) is None
    assert queue_module.fast_profile(1, 2, 32000, False) is None
    assert queue_module.fast_profile(2, 1, 32000, False) is None
    assert queue_module.fast_profile(5, 0, 18000, False)["worker_envs"] == 16
    assert queue_module.fast_profile(5, 0, 12000, False)["worker_envs"] == 4
    assert queue_module.fast_profile(2, 0, 9000, True) == {"eval_min_mib": 8500}


def test_dispatch_stops_when_training_failure_is_terminal(tmp_path, monkeypatch):
    queue = make_queue(tmp_path)
    monkeypatch.setattr(queue_module, "POLL", 0.001)
    monkeypatch.setattr(queue_module, "gpu_memory", lambda gpu: (20000, 24500))

    def run(*args):
        raise GateFailure("actor diverged")

    monkeypatch.setattr(queue, "job", run)
    assert_raises(GateFailure, lambda: queue.matrix([(2, 0), (5, 0)], {"train_min_mib": 18000}))
    assert queue.stop.is_set()
    assert not list((queue.state / "done").iterdir())
