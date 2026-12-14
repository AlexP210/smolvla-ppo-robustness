"""CPU tests for the per-episode OGPO training perturbations and their launch flags."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import perturbation_spec as ps
from ogpo_perturb import BANDS, NAMES, EpisodePerturber, Schedule, perturb_raw, reset_params, summary
from run_ogpo import command_args, parse_args as run_parse_args
from train_ogpo import parse_args as train_parse_args

TRAIN_REQUIRED = ["--task_id", "2", "--num_envs", "4", "--base_policy", "/m", "--output_dir", "/o"]


def _raw(n=4, h=8, w=8):
    rng = np.random.default_rng(0)
    return {"pixels": {"image": rng.integers(60, 200, (n, h, w, 3), dtype=np.uint8),
                       "image2": rng.integers(60, 200, (n, h, w, 3), dtype=np.uint8)},
            "agent_pos": np.zeros((n, 8), dtype=np.float64)}


def _draws(prob, band, n, seed=0):
    perturber = EpisodePerturber(prob, band, seed)
    return [perturber.draw() for _ in range(n)]


def test_probability_zero_never_perturbs_and_one_always_does():
    assert all(d is None for d in _draws(0.0, "seen3", 300))
    assert all(d is not None for d in _draws(1.0, "seen3", 300))
    rate = np.mean([d is not None for d in _draws(0.3, "seen2", 3000)])
    assert abs(rate - 0.3) < 0.04


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_draws_cover_the_three_perturbations_up_to_the_band():
    for band in sorted(BANDS):
        _check_band(band)


def _check_band(band):
    draws = _draws(1.0, band, 600)
    assert {d["name"] for d in draws} == set(NAMES)
    assert {d["severity"] for d in draws} == set(range(1, BANDS[band] + 1))
    for d in draws:
        main = ps.main_param(d["name"])
        low, high = ps.band(d["name"], main, "seen", d["severity"])
        assert low - 1e-12 <= abs(d["params"][main]) <= high + 1e-12
        assert d["params"]["active"] and d["params"]["split"] == "seen"
        if d["name"] == "brightness":
            assert d["params"]["delta"] < 0, "brightness must always darken"


def test_bad_probability_or_band_is_refused():
    for prob, band in ((-0.1, "seen1"), (1.5, "seen1"), (0.5, "unseen1"), (0.5, "seen4")):
        assert _raises(ValueError, EpisodePerturber, prob, band, 0), (prob, band)


def test_saved_state_continues_the_same_sequence():
    a = EpisodePerturber(0.6, "seen3", 7)
    for _ in range(11):
        a.draw()
    state = json.loads(json.dumps(a.state()))
    b = EpisodePerturber(0.6, "seen3", 7, state)
    assert [a.draw() for _ in range(25)] == [b.draw() for _ in range(25)]
    other = EpisodePerturber(0.6, "seen3", 8)
    same = EpisodePerturber(0.6, "seen3", 7)
    assert [other.draw() for _ in range(25)] != [same.draw() for _ in range(25)], "the seed must matter"


def test_image_draws_change_their_rows_only_and_leave_the_input_alone():
    raw = _raw()
    before = {k: v.copy() for k, v in raw["pixels"].items()}
    perturber = EpisodePerturber(1.0, "seen3", 0)
    by_name = {}
    while len(by_name) < 3:
        d = perturber.draw()
        by_name.setdefault(d["name"], d)
    perts = [by_name["brightness"], by_name["color_shift"], by_name["joint_damping"], None]
    out = perturb_raw(raw, perts)
    for key in ("image", "image2"):
        np.testing.assert_array_equal(raw["pixels"][key], before[key])
        assert out["pixels"][key].dtype == np.uint8
        assert out["pixels"][key][0].mean() < before[key][0].mean() - 5, "brightness row was not darkened"
        assert not np.array_equal(out["pixels"][key][1], before[key][1]), "color_shift row unchanged"
        np.testing.assert_array_equal(out["pixels"][key][2], before[key][2])  # damping acts at reset
        np.testing.assert_array_equal(out["pixels"][key][3], before[key][3])  # nominal
    assert out["agent_pos"] is raw["agent_pos"]
    assert perturb_raw(raw, [None, by_name["joint_damping"], None, None]) is raw


def test_only_damping_reaches_the_reset_hook():
    perturber = EpisodePerturber(1.0, "seen2", 3)
    for _ in range(60):
        d = perturber.draw()
        params = reset_params(d)
        assert (params is not None) == (d["name"] == "joint_damping")
    assert reset_params(None) is None
    assert summary(None) == {"perturbation": None}


def test_schedule_moves_next_draws_into_ended_environments():
    schedule = Schedule(EpisodePerturber(1.0, "seen3", 0), 4)
    first = list(schedule.current)
    schedule.arm_next()
    armed = list(schedule.next)
    assert schedule.advance([]) is False
    assert schedule.advance([1, 3]) is True
    assert schedule.current == [first[0], armed[1], first[2], armed[3]]
    assert schedule.next[0] == armed[0] and schedule.next[2] == armed[2]
    assert schedule.next[1] != armed[1] and schedule.next[3] != armed[3]
    assert schedule.worker_params("next") == [reset_params(d) for d in schedule.next]


def test_launch_flags_reach_the_trainer_and_name_the_run():
    plain = command_args(run_parse_args(["train", "--task_id", "2"]), "/model")
    assert plain[plain.index("--perturb_prob") + 1] == "0.0"
    assert plain[plain.index("--wandb_run_name") + 1] == "t2_s0"
    args = run_parse_args(["train", "--task_id", "2", "--seed", "1", "--perturb_prob", "0.5",
                           "--perturb_band", "seen2"])
    flags = command_args(args, "/model")
    assert flags[flags.index("--perturb_prob") + 1] == "0.5"
    assert flags[flags.index("--perturb_band") + 1] == "seen2"
    assert flags[flags.index("--wandb_run_name") + 1] == "t2_s1_p0.5_seen2"
    assert flags[flags.index("--output_dir") + 1].endswith("t2_s1_p0.5_seen2")
    trainer = train_parse_args(flags[flags.index("--suite"):] + ["--num_envs", "4", "--base_policy", "/m",
                                                                 "--output_dir", "/o", "--task_id", "2"])
    assert trainer.perturb_prob == 0.5 and trainer.perturb_band == "seen2"
    assert _raises(SystemExit, run_parse_args, ["train", "--task_id", "2", "--perturb_prob", "1.5"])
    assert _raises(SystemExit, train_parse_args, TRAIN_REQUIRED + ["--perturb_band", "unseen1"])
    defaults = train_parse_args(TRAIN_REQUIRED)
    assert defaults.perturb_prob == 0.0 and defaults.perturb_band == "seen1"
