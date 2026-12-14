"""Plot training after warm-up and final paired evaluation.

Usage: python scripts/plot_qc_results.py RUN_DIR FINAL_EVAL_DIR OUT_DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE, STEER, FINE = "#f47230", "#257de0", "#2d936c"
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
QC_WARMUP_EPISODES = 100
OGPO_WARMUP_STEPS = 20_000
SUCCESS_WINDOW = 50


def style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=SUB, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=SUB, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=SUB, labelsize=8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def rolling(values, window):
    return np.array([values[max(0, i - window + 1):i + 1].mean() for i in range(len(values))])


def training_success_curve(episodes):
    """Return complete success windows at the environment step of their last episode."""
    start = SUCCESS_WINDOW - 1
    success = np.array([row["success"] for row in episodes])
    steps = np.array([row["env_steps"] for row in episodes]) / 1000
    return steps[start:], rolling(success, SUCCESS_WINDOW)[start:]


def after_warmup(episodes, training, kind):
    if kind == "qc":
        episodes = [row for row in episodes if row["episode"] > QC_WARMUP_EPISODES and row.get("steered", True)]
        training = [row for row in training if row["episodes"] > QC_WARMUP_EPISODES and row.get("steering", True)]
    else:
        episodes = [row for row in episodes if row["env_steps"] > OGPO_WARMUP_STEPS
                    and row.get("fully_steered", row.get("steered", True))]
        training = [row for row in training if row["env_steps"] > OGPO_WARMUP_STEPS and row.get("steering", True)]
    return episodes, [row for row in training if row.get("td_loss") is not None]


def plot(episodes, training, summary, destination, kind, task, seed):
    episodes, training = after_warmup(episodes, training, kind)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), facecolor="white")
    xlab = "Environment steps (thousands)"

    ax = axes[0, 0]
    steps, success = training_success_curve(episodes)
    ax.plot(steps, success, color=STEER, lw=2)
    ax.set_ylim(0, 1.02)
    style(ax, "Training success, trailing 50 episodes", "Success rate / return", xlab)

    ax = axes[0, 1]
    steps = np.array([row["env_steps"] for row in training]) / 1000
    ax.plot(steps, rolling(np.array([row["q_mean"] for row in training]), 10), color=STEER, lw=2)
    style(ax, "Critic mean Q", "Predicted discounted return", xlab)

    ax = axes[1, 0]
    td = np.array([row["td_loss"] for row in training])
    ax.plot(steps, np.exp(rolling(np.log(np.maximum(td, 1e-9)), 10)), color=STEER, lw=2)
    if len(td):
        ax.set_yscale("log")
    style(ax, "Critic TD loss", "TD loss (log scale)", xlab)

    ax = axes[1, 1]
    arms = [("Base policy", summary["base"], BASE), ("Critic-steered", summary["steered"], STEER)]
    if kind == "ogpo":
        arms.insert(1, ("EMA ODE", summary["finetuned_vs_base"]["steered"], FINE))
    n = summary["n_episodes"]
    for i, (_, arm, color) in enumerate(arms):
        rate, (lo, hi) = arm["rate"], arm["wilson95"]
        ax.bar(i, rate, width=0.5, color=color)
        ax.errorbar(i, rate, yerr=[[rate - lo], [hi - rate]], color=INK, capsize=5, lw=1.5)
        ax.text(i, hi + 0.02, f'{arm["successes"]}/{n}', ha="center", fontsize=10, color=INK)
    ax.set_xticks(list(range(len(arms))))
    ax.set_xticklabels([name for name, _, _ in arms])
    ax.set_ylim(0, 1.12)
    style(ax, f"Final evaluation, {n} paired episodes (95% Wilson interval)", "Success rate")

    method = "QC best-of-N" if kind == "qc" else "OGPO+CA"
    fig.suptitle(f"{method} on LIBERO-10 task {task}, seed {seed}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    tmp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("final_eval", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cap = 801 if args.run.name == "full_gpu2_utd4" and args.final_eval.name == "final_eval_ep801" else None
    with (args.run / "metrics.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    episodes = {r["episode"]: r for r in rows if r["type"] == "episode" and (cap is None or r["episode"] <= cap)}
    training = {r["decisions"]: r for r in rows if r["type"] == "train"}
    if cap is not None:
        last_step = episodes[cap]["env_steps"]
        training = {k: r for k, r in training.items() if r["env_steps"] <= last_step}
    summary = json.loads((args.final_eval / "summary.json").read_text())
    plot([episodes[i] for i in sorted(episodes)], [training[i] for i in sorted(training)], summary,
         args.output / "qc_training.png", "qc", summary["args"]["task_id"], summary["args"]["seed"])


if __name__ == "__main__":
    main()
