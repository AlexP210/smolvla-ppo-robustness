"""Plot a QC best-of-N training run: training success (= return), critic Q, TD loss, and the final paired eval.

usage: python scripts/plot_qc_results.py RUN_DIR FINAL_EVAL_DIR OUT_DIR
RUN_DIR holds metrics.jsonl; FINAL_EVAL_DIR holds summary.json from qc_eval.py.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BASE, STEER = "#f47230", "#257de0"      # orange = base policy, blue = critic-steered
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
WARMUP_EPISODES = 100                    # the first 100 training episodes act as the base policy
WINDOW, FIRST = 50, 20                   # rolling window; skip the first 20 episodes (window too short)


def style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=SUB, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=SUB, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=SUB, labelsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(run, final, out):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    ep = [r for r in rows if r["type"] == "episode"]
    tr = [r for r in rows if r["type"] == "train" and r.get("td_loss") is not None]
    fin = json.load(open(os.path.join(final, "summary.json")))
    k = 1000.0
    xlab = "environment steps (thousands)"

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), facecolor="white")

    # A: training success. The reward is the sparse success flag, so the return per episode is that same 0/1.
    ax = axs[0, 0]
    succ = np.array([float(r["success"]) for r in ep]); stp = np.array([r["env_steps"] for r in ep]) / k
    roll = np.array([succ[max(0, i - WINDOW + 1):i + 1].mean() for i in range(len(succ))])
    ax.plot(stp[FIRST:WARMUP_EPISODES], roll[FIRST:WARMUP_EPISODES], color=BASE, lw=2, label="warm-up (base policy)")
    ax.plot(stp[WARMUP_EPISODES - 1:], roll[WARMUP_EPISODES - 1:], color=STEER, lw=2,
            label="steering on (10% random candidate)")
    ax.axvline(stp[WARMUP_EPISODES - 1], color=GRID, lw=1)
    ax.set_ylim(0.3, 1.02); ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "Training success = return (mean of last %d episodes)" % WINDOW, "success rate / return (0 or 1)", xlab)

    # B: critic mean Q = predicted discounted return
    ax = axs[0, 1]
    tx = np.array([r["env_steps"] for r in tr]) / k
    q = np.array([r["q_mean"] for r in tr])
    ax.plot(tx, np.array([q[max(0, i - 9):i + 1].mean() for i in range(len(q))]), color=STEER, lw=2)
    style(ax, "Critic mean Q, predicted discounted return (smoothed)", "Q", xlab)

    # C: TD loss
    ax = axs[1, 0]
    tl = np.array([r["td_loss"] for r in tr])
    ax.plot(tx, np.exp(np.array([np.log(np.maximum(tl[max(0, i - 9):i + 1], 1e-9)).mean() for i in range(len(tl))])),
            color=STEER, lw=2)
    ax.set_yscale("log")
    style(ax, "Critic TD loss (smoothed)", "TD loss (log scale)", xlab)

    # D: final paired eval, two bars
    ax = axs[1, 1]
    for i, (name, col) in enumerate((("base", BASE), ("steered", STEER))):
        s, n = fin[name]["successes"], fin["n_episodes"]
        lo, hi = wilson(s, n)
        ax.bar(i, s / n, width=0.5, color=col)
        ax.errorbar(i, s / n, yerr=[[s / n - lo], [hi - s / n]], color=INK, capsize=5, lw=1.5)
        ax.text(i, hi + 0.02, "%d/100" % s, ha="center", fontsize=10, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Base policy", "Critic-steered"]); ax.set_ylim(0, 1.12)
    fl = fin["flips"]
    ax.set_xlabel("fail→success %d, success→fail %d, sign test p=%.0e" %
                  (fl["fail_to_success"], fl["success_to_fail"], fin["sign_test_p"]), color=SUB, fontsize=9)
    style(ax, "Final eval, 100 paired episodes (95% Wilson interval)", "success rate")

    fig.suptitle("QC best-of-N on LIBERO-10 task 2, all 50 initial states, UTD 4, 3 envs (seed 0)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "qc_training.png"), dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
