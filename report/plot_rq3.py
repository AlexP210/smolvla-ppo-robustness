"""Rebuild the Seen 3 RQ3 figures: python report/plot_rq3.py.

Requires the same Python environment as plot_rq1.py (plus NumPy).
Rates are averaged equally over tasks, then equally over perturbations.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from plot_rq1 import ALIASES, COLORS, TASKS, plt, save, style_axis

HERE = Path(__file__).resolve().parent
BASE, REF = "Pretrained", "Nominal OGPO"
TRAINING_LEVELS = {s: f"Levels ≤ {s}" for s in (2, 3)}
GRID = {(p, s): f"DR p={p}, {levels}" for s, levels in TRAINING_LEVELS.items() for p in (0.1, 0.5)}
PALETTE = {BASE: COLORS[BASE], REF: COLORS["OGPO"],
           GRID[0.1, 2]: COLORS["PPO"], GRID[0.5, 2]: COLORS["QC"],
           GRID[0.1, 3]: COLORS["GRPO"], GRID[0.5, 3]: "#70558F"}
LABELS = {k: (BASE if v == BASE else REF) for k, v in ALIASES.items() if v in (BASE, "OGPO")}
LABELS.update({f"ogpo_prob{p}_bands{s}": name for (p, s), name in GRID.items()})
FIELDS = {"decrease_brightness": "Brightness", "colour_shift": "Colour Shift",
          "joint_damping": "Joint Damping"}
RATE = re.compile(r"(\d*\.?\d+)(?:\s*\([+-]\d*\.?\d+\))?")


def rate(value):
    """Return percent SR; optional parenthetical changes are not observations."""
    if pd.isna(value):
        return np.nan
    match = RATE.fullmatch(str(value).strip().replace("−", "-"))
    if not match or not 0 <= float(match[1]) <= 1:
        raise ValueError(f"Expected a success fraction with optional signed delta: {value!r}")
    return 100 * float(match[1])


def load():
    books = [p for p in HERE.iterdir() if p.suffix.lower() in {".xls", ".xlsx"}
             and not p.name.startswith("~$")]
    if len(books) != 1:
        raise ValueError(f"Expected exactly one Excel workbook: {books}")
    df = pd.read_excel(books[0], sheet_name="Initial Screening")
    df.columns = df.columns.str.strip().str.lower()
    df["method"] = df.model.str.strip().str.lower().map(LABELS)
    df["severity"] = df["perturbation severity"].str.strip().str.lower()
    df["task"] = pd.to_numeric(df.task, errors="coerce")
    rows = df.loc[df.method.notna() & df.task.isin(TASKS)].copy()
    for field in ["nominal", *FIELDS]:
        rows[field] = rows[field].map(rate)
    print(f"Source: {books[0].name} / Initial Screening")
    return rows.rename(columns=FIELDS)


def block(rows, fields, methods):
    index = pd.MultiIndex.from_product([methods, TASKS], names=["method", "task"])
    return rows.set_index(index.names)[fields].reindex(index)


def show(label, data):
    print(f"\n{label}\n{data.to_string(na_rep='N/A', float_format='%.1f')}")


def task_means(data):
    return data.groupby(level="method", sort=False).agg(lambda s: s.mean(skipna=False))


def comparison(ax, scores, delta):
    style_axis(ax, "Success Rate (%)")
    centers = np.arange(len(scores.columns), dtype=float)
    centers[-1] += 0.10
    step = 0.146
    for i, (method, color) in enumerate(PALETTE.items()):
        xs = centers + (i - 2.5) * step
        heights = scores.loc[method]
        ax.bar(xs, heights, step * 0.95, label=method, color=color)
        for x, condition, h in zip(xs, scores.columns, heights):
            ref = scores.at[REF, condition]
            anchor = ref if 0 < ref - h < 6 else h
            ax.annotate(f"{h:.1f}", (x, anchor), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11.5)
            if method in GRID.values():
                gain = delta.at[method, condition]
                ax.text(x, min(h, ref)/2, signed(gain), ha="center", va="center",
                        fontsize=10.5, color="#16703B" if gain > 0 else "#485260",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for x, ref in zip(centers, scores.loc[REF]):
        ax.hlines(ref, x-0.45, x+0.45, colors="#444D5A", linewidth=1.1,
                  linestyles=(0, (4, 3)), alpha=0.82, zorder=2.5)
    ax.axvline(np.mean(centers[-2:]), color="#C4CAD1", lw=1)
    ax.set_xticks(centers, scores.columns)
    ax.set_xlim(-0.49, centers[-1]+0.49)


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def sensitivity(ax, scores, delta):
    methods = [[GRID[p, s] for s in (2, 3)] for p in (0.1, 0.5)]
    changes = np.array([[delta.at[m, "Average"] for m in row] for row in methods])
    span = np.max(np.abs(changes)) or 1
    # Vector quadrilaterals keep even the heatmap editable in the PDF.
    mesh = ax.pcolormesh(changes, cmap="RdBu", norm=Normalize(-span, span),
                         edgecolors="white", linewidth=1)
    ax.set_ylim(2, 0)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], list(TRAINING_LEVELS.values()))
    ax.set_yticks([0.5, 1.5], ["p=0.1", "p=0.5"])
    ax.set_xlabel("Training severity")
    ax.set_ylabel("Perturbation probability")
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    for (i, j), change in np.ndenumerate(changes):
        sr = scores.at[methods[i][j], "Average"]
        r, g, b, _ = mesh.cmap(mesh.norm(change))
        ink = "white" if .2126*r + .7152*g + .0722*b < .50 else "#232B35"
        ax.text(j+.5, i+.5, f"{sr:.1f}%\n{signed(change)} pp", ha="center",
                va="center", color=ink, fontsize=15, linespacing=1.4)
        if np.isclose(change, changes.max(), atol=1e-10, rtol=0):
            ax.add_patch(Rectangle((j+.018, i+.018), .964, .964, fill=False,
                                   edgecolor="#171A20", lw=1.6))
    cb = ax.figure.colorbar(mesh, ax=ax, location="bottom", shrink=.85, aspect=32, pad=.07)
    cb.set_label("Change vs Nominal OGPO (pp)", fontsize=12)
    cb.ax.tick_params(labelsize=11, length=3)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)


def legend(ax):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.025), ncol=3, frameon=False,
              columnspacing=1.4, handlelength=1.15, fontsize=12)


def optional_results(rows):
    dr = list(GRID.values())
    # Nominal observations may be repeated across severity rows; never average
    # conflicting measurements or count repeated nominal values as extra tasks.
    nominal = rows[["method", "task", "nominal"]].dropna().drop_duplicates()
    nominal = block(nominal, ["nominal"], list(PALETTE))
    unseen = pd.concat({
        f"Unseen {s}": block(rows[rows.severity.eq(f"unseen {s}")], list(FIELDS.values()), dr)
        for s in (1, 2, 3)
    }, names=["evaluation"])
    for label, data in [("Nominal trade-offs", nominal), ("Unseen 1–3 generalization", unseen)]:
        missing = data[data.isna().any(axis=1)]
        if len(missing):
            print(f"\n{label}: unavailable; {int(data.isna().sum().sum())} missing evaluations.")
            if data.isna().all().all():
                print("All requested configurations, tasks, and conditions in this evaluation are missing.")
            else:
                for idx, row in missing.iterrows():
                    print(idx, "missing:", ", ".join(row.index[row.isna()]))
            continue
        if label == "Nominal trade-offs":
            summary = task_means(data).T
            stem = "rq3_nominal_tradeoffs"
        else:
            summary = data.mean(axis=1).groupby(level=["evaluation", "method"], sort=False).mean().unstack()
            stem = "rq3_unseen_generalization"
        show(label + " (%)", summary)
        ax = summary.plot.bar(color=[PALETTE[m] for m in summary], rot=0, figsize=(12, 5))
        style_axis(ax, "Success Rate (%)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3, frameon=False)
        save(ax.figure, stem)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 16,
                         "pdf.fonttype": 42, "text.color": "#232B35", "axes.labelcolor": "#232B35",
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    rows = load()
    tasks = block(rows[rows.severity.eq("seen 3")], list(FIELDS.values()), list(PALETTE))
    show("Extracted Seen 3 success rates (%)", tasks)
    optional_results(rows)
    if tasks.isna().any().any():
        raise ValueError("Incomplete Seen 3 task coverage (N/A above); no subset comparisons generated.")
    scores = task_means(tasks)
    scores["Average"] = scores.mean(axis=1, skipna=False)
    delta = scores.sub(scores.loc[REF])
    show("Task-mean success rates (%)", scores)
    show("Changes from Nominal OGPO (pp)", delta)
    print("Seen 3 is outside training severity for the Seen 2 configurations, not a designated Unseen test.")
    fig, ax = plt.subplots(figsize=(13, 5.4), layout="constrained")
    comparison(ax, scores, delta)
    legend(ax)
    save(fig, "rq3_robustness_comparison")
    fig, ax = plt.subplots(figsize=(5.7, 5.7), layout="constrained")
    sensitivity(ax, scores, delta)
    save(fig, "rq3_dr_sensitivity")
    fig, (left, right) = plt.subplots(1, 2, figsize=(18.5, 5.8), width_ratios=[3, 1],
                                      layout="constrained")
    comparison(left, scores, delta)
    legend(left)
    sensitivity(right, scores, delta)
    save(fig, "rq3_combined")


if __name__ == "__main__":
    main()
