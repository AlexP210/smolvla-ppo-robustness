"""Train or evaluate the production OGPO+CA configuration on LIBERO."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
BASE_REPO = "HuggingFaceVLA/smolvla_libero"
BASE_REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
ACTOR_FLAGS = ("--ppo_lr", "2.25e-6", "--actor_end_lr", "1e-6", "--actor_tau", "0.025")
ACTOR_BATCH = 4
GROUP = 16
TRAIN_EPISODES = 800
EVAL_EPISODES = 100


def fast_train_flags(envs, microbatch):
    return ["--batch_actor_timesteps", "--num_envs", str(envs),
            "--actor_microbatch", str(microbatch), "--actor_every", str(16 // envs),
            "--critic_updates", str(envs), "--ckpt_every_min", "10"]


def resolve_base_policy(path):
    if path is not None:
        return str(Path(path).expanduser().resolve(strict=True))
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=BASE_REPO, revision=BASE_REVISION)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, default_envs in (("train", 4), ("eval", 3)):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--task_id", type=int, required=True)
        command.add_argument("--suite", default="libero_10")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--num_envs", type=int, default=default_envs,
                             **({"choices": (4, 8, 16)} if name == "train" else {}))
        command.add_argument("--output_dir", type=Path)
        command.add_argument("--base_policy", type=Path, help="local SmolVLA snapshot directory")
        command.add_argument("--wandb_mode", choices=("disabled", "offline", "online"), default="disabled")
        if name == "train":
            command.add_argument("--actor_microbatch", type=int, choices=(4, 8), default=4)
            command.add_argument("--max_episodes", type=int, default=TRAIN_EPISODES)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--perturb_prob", type=float, default=0.0,
                                 help="probability that a training episode is perturbed")
            command.add_argument("--perturb_band", choices=("seen1", "seen2", "seen3"), default="seen1",
                                 help="highest seen severity of a perturbed episode")
        else:
            command.add_argument("--episodes", type=int, default=EVAL_EPISODES)
            command.add_argument("--checkpoint_dir", type=Path, required=True)
            sys.path.insert(0, str(REPO / "src"))
            from eval_perturbation import add_cli_args as add_perturbation_args
            add_perturbation_args(command)
    args = parser.parse_args(argv)
    if args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if (args.max_episodes if args.command == "train" else args.episodes) < 1:
        parser.error("episode count must be positive")
    if args.command == "train" and not 0.0 <= args.perturb_prob <= 1.0:
        parser.error("--perturb_prob must be in [0, 1]")
    if args.command == "eval":
        from eval_perturbation import from_cli_args
        args.perturbation_condition = from_cli_args(args, parser.error)
    return args


def command_args(args, base):
    run_name = f"t{args.task_id}_s{args.seed}"
    if args.command == "train" and args.perturb_prob > 0:
        run_name += f"_p{args.perturb_prob:g}_{args.perturb_band}"
    if args.command == "eval":
        run_name += "_eval"
        if args.perturbation_condition is not None:
            run_name += "_" + args.perturbation_condition.label
    output = args.output_dir or Path("runs") / "ogpo_ca" / args.suite / run_name
    common = ["--base_policy", base, "--suite", args.suite, "--task_id", str(args.task_id),
              "--seed", str(args.seed), "--output_dir", str(output), "--wandb_mode", args.wandb_mode,
              "--wandb_project", "smolvla-ogpo", "--wandb_run_name", run_name]
    if args.command == "train":
        return common + ["--max_episodes", str(args.max_episodes), "--actor_batch", str(ACTOR_BATCH),
                         "--group", str(GROUP), "--abort_on_collapse", *ACTOR_FLAGS,
                         *fast_train_flags(args.num_envs, args.actor_microbatch),
                         "--perturb_prob", str(args.perturb_prob), "--perturb_band", args.perturb_band,
                         *(["--resume"] if args.resume else [])]
    generation = args.checkpoint_dir / "checkpoint"
    checkpoint = generation.resolve() if generation.is_symlink() else args.checkpoint_dir
    perturb = []
    cond = args.perturbation_condition
    if cond is not None:
        perturb = ["--perturbation", cond.name, "--perturb_%s" % cond.mode, str(cond.level),
                   "--perturb_split", cond.split, "--perturbation_seed", str(cond.seed)]
    return common + ["--num_envs", str(args.num_envs), "--episodes", str(args.episodes),
                     "--actor", str(checkpoint / "actor.pt"), "--critic", str(checkpoint / "critic.pt"), *perturb]


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["OGPO_SDPA"] = "1"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    flags = command_args(args, resolve_base_policy(args.base_policy))
    if args.command == "eval":
        for name in ("--actor", "--critic"):
            path = Path(flags[flags.index(name) + 1])
            if not path.is_file():
                raise SystemExit(f"Missing checkpoint file: {path}")
    sys.path.insert(0, str(REPO / "src"))
    if args.command == "train":
        from train_ogpo import main as run
    else:
        from ogpo_eval import main as run
    return run(flags)


if __name__ == "__main__":
    raise SystemExit(main())
