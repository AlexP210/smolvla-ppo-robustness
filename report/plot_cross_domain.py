"""Rebuild cross-domain figures: python report/plot_cross_domain.py.

Each entry in BATCHES is a mean over the task IDs in its key.
Pass --standalone-panels to also export the individual heatmap and average panel.
"""
import argparse
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle

from plot_rq1 import COLORS, plt, save


DOMAINS = ("Brightness", "Colour shift", "Joint damping")
TRAINING = (*DOMAINS, "All domains")
# Rows: training settings above. Columns: evaluation types in DOMAINS.
# All domains = perturbation-aware OGPO, p=0.5, maximum training level L=2.
BATCHES = {
    (0, 2, 5): [[78.0, 46.7, 55.3], [64.0, 48.0, 56.0],
                [66.0, 36.0, 72.0], [72.7, 47.7, 64.0]],
}
# The final Mean column is supplied independently of the rounded domain cells.
REPORTED_MEANS = [60.0, 56.0, 58.0, 61.4]
INK = "#232B35"
TEAL = COLORS["OGPO"]


def task_mean(batches):
    seen = set()
    matrices, counts = [], []
    for tasks, values in batches.items():
        if not tasks or len(set(tasks)) != len(tasks) or seen.intersection(tasks):
            raise ValueError(f"Empty or overlapping task coverage: {tasks}")
        values = np.asarray(values, dtype=float)
        if (values.shape != (len(TRAINING), len(DOMAINS)) or
                not np.isfinite(values).all() or ((values < 0) | (values > 100)).any()):
            raise ValueError(f"Tasks {tasks} require complete 4 × 3 rates in [0, 100].")
        matrices.append(values)
        counts.append(len(tasks))
        seen.update(tasks)
    if not counts:
        raise ValueError("No task results provided.")
    return np.average(matrices, axis=0, weights=counts), sorted(seen)


def heatmap(ax, values):
    cmap = LinearSegmentedColormap.from_list("paper_blues", ["#F5F8FC", "#B6CEE7", "#365F91"])
    mesh = ax.pcolormesh(values, cmap=cmap, norm=Normalize(0, 100), edgecolors="white", lw=1)
    ax.set_ylim(len(TRAINING), 0)
    ax.set_xticks(np.arange(len(DOMAINS)) + .5, DOMAINS)
    ax.set_yticks(np.arange(len(TRAINING)) + .5, TRAINING)
    ax.set(xlabel="Evaluation domain", ylabel="Training domain")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for (i, j), val in np.ndenumerate(values):
        rgb = np.array(to_rgb(cmap(mesh.norm(val))))
        luminance = np.dot(np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4),
                           [.2126, .7152, .0722])
        ax.text(j+.5, i+.5, f"{val:.1f}%",
                ha="center", va="center", color="white" if luminance < .18 else "#101820")
        if i == j:
            ax.add_patch(Rectangle((j+.018, i+.023), .964, .954, fill=False, lw=1.2,
                                   edgecolor="#32465A"))
    ax.axhline(3, lw=1.3, color=INK)
    cb = ax.figure.colorbar(mesh, ax=ax, location="bottom", shrink=.75, aspect=40,
                            ticks=[0, 25, 50, 75, 100], pad=.035)
    cb.set_label("Success rate (%)", fontsize=10)
    cb.ax.tick_params(labelsize=9, length=2)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)


def bar_axes(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#E4E7EB", lw=.8)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#A3ABB4")
    ax.tick_params(length=0, pad=5)


def averages(ax, means):
    bar_axes(ax, "x")
    bars = ax.barh(TRAINING, means, height=.59, color=[COLORS["PPO"]]*3 + [TEAL])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mean success rate (%)")
    ax.axvline(means[-1], color="#495765", lw=1, ls=(0, (4, 3)), zorder=3)
    # Keep labels inside the bars so they cannot collide with the reference.
    for bar, val in zip(bars, means):
        ax.annotate(f"{val:.1f}%", (val, bar.get_y()+bar.get_height()/2),
                    xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                    color="white" if bar is bars[-1] else "#101820")


def transfer(ax, values):
    singles = values[:len(DOMAINS)]
    inside = singles.diagonal()
    outside = singles[~np.eye(len(DOMAINS), dtype=bool)].reshape(len(DOMAINS), -1).mean(axis=1)
    bar_axes(ax, "y")
    x = np.arange(len(DOMAINS))
    for offset, series, label, color in [
        (-.18, inside, "In-domain", COLORS["QC"]),
        (.18, outside, "Unseen types (two-domain mean)", COLORS["GRPO"]),
    ]:
        bars = ax.bar(x+offset, series, .34, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=11)
    ax.set_xticks(x, DOMAINS)
    ax.set(xlabel="Training domain", ylabel="Success rate (%)", ylim=(0, 100))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=10)
    return inside, outside


def main(standalone_panels=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    values, tasks = task_mean(BATCHES)
    coverage = "LIBERO-10 · Tasks " + ", ".join(map(str, tasks[:-1])) + f", and {tasks[-1]}"
    fig, panels = plt.subplots(1, 2, figsize=(11.4, 4.1), layout="constrained")
    heatmap(panels[0], values)
    averages(panels[1], REPORTED_MEANS)
    panels[0].set_title("(a) Cross-domain generalization", fontsize=13)
    panels[1].set_title("(b) Average across evaluation domains", fontsize=13)
    fig.supxlabel(coverage, fontsize=10, color="#485260")
    save(fig, "cross_domain_combined")

    exports = [(transfer, "in_vs_unseen", (6.3, 3.8), values)]
    if standalone_panels:
        exports.extend([(heatmap, "heatmap", (5.8, 4.1), values),
                        (averages, "average", (5.5, 3.6), REPORTED_MEANS)])
    for draw, name, size, data in exports:
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        result = draw(ax, data)
        fig.supxlabel(coverage, fontsize=10, color="#485260")
        save(fig, f"cross_domain_{name}")
        if draw is transfer:
            print("Single-domain training (in-domain %, unseen-type mean %):",
                  list(zip(DOMAINS, *result)))
    print(coverage, "\nMean across evaluation domains (%):",
          dict(zip(TRAINING, REPORTED_MEANS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone-panels", action="store_true")
    main(parser.parse_args().standalone_panels)
