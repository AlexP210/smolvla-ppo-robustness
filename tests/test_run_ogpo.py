import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_ogpo import command_args, parse_args


def test_production_train_profile():
    for envs, every in [(4, 4), (8, 2), (16, 1)]:
        args = parse_args(["train", "--task_id", "2", "--num_envs", str(envs), "--resume"])
        flags = command_args(args, "/model")
        assert "--resume" in flags
        assert "--batch_actor_timesteps" in flags
        for key, value in {"actor_every": every, "critic_updates": envs, "actor_batch": 4,
                           "group": 16, "max_episodes": 800, "ppo_lr": "2.25e-6",
                           "actor_end_lr": "1e-6", "actor_tau": "0.025"}.items():
            assert flags[flags.index(f"--{key}") + 1] == str(value)


def test_eval_pins_checkpoint_generation(tmp_path):
    generation = tmp_path / "checkpoints" / "one"
    generation.mkdir(parents=True)
    (tmp_path / "checkpoint").symlink_to(generation, target_is_directory=True)
    args = parse_args(["eval", "--task_id", "0", "--checkpoint_dir", str(tmp_path)])
    flags = command_args(args, "/model")
    for key, value in {"actor": generation / "actor.pt", "critic": generation / "critic.pt",
                       "num_envs": 3, "episodes": 100}.items():
        assert flags[flags.index(f"--{key}") + 1] == str(value)
