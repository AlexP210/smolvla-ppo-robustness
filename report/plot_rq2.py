"""Rebuild combined and individual RQ2 figures: python report/plot_rq2.py

Requires matplotlib, pandas, and openpyxl (xlrd for .xls).
Retention is a ratio of task-mean SRs, not an average of task-wise ratios.
"""
from math import ceil
from pathlib import Path

from plot_rq1 import ALIASES, COLORS, TASKS, plt, save, style_axis
from matplotlib.patches import Patch
import pandas as pd


HERE = Path(__file__).resolve().parent
METHODS = {"Pretrained": "Pretrained", "OGPO": "Nominal OGPO"}
CONDITIONS = {"nominal": "Nominal", "decrease_brightness": "Brightness",
              "colour_shift": "Colour Shift", "joint_damping": "Joint Damping"}
PERTURBED = list(CONDITIONS.values())[1:]
AVG = "Perturbed Avg."
CAPTION = ("(a) Absolute robustness: task success rates under nominal and perturbed conditions "
           "at Seen 3. Dashed lines indicate pretrained performance, and annotations denote "
           "improvements in percentage points. (b) Relative robustness: performance retention "
           "under perturbations relative to each policy’s nominal success rate.")


def load_tasks():
    books = sorted(p for p in HERE.iterdir() if p.suffix.lower() in {".xls", ".xlsx"}
                   and not p.name.startswith("~$"))
    if len(books) != 1:
        raise ValueError(f"Expected one results workbook in {HERE}; found {books}")
    df = pd.read_excel(books[0], sheet_name="Initial Screening")
    df.columns = df.columns.str.strip().str.lower()
    # Exact RQ1 aliases exclude all perturbation-trained OGPO checkpoints.
    df["method"] = df["model"].str.strip().str.lower().map(ALIASES)
    df["task"] = pd.to_numeric(df["task"], errors="coerce")
    seen3 = df["perturbation severity"].str.strip().str.lower().eq("seen 3")
    rows = df.loc[seen3 & df.method.isin(METHODS) & df.task.isin(TASKS)].copy()
    keys = ["method", "task"]
    if rows.duplicated(keys + (["seed"] if "seed" in rows else [])).any():
        raise ValueError("Duplicate method/task evaluation without distinct seed IDs.")
    values = rows.set_index(keys)[list(CONDITIONS)].apply(pd.to_numeric, errors="raise")
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("Expected success rates as fractions in [0, 1].")
    full_index = pd.MultiIndex.from_product([list(METHODS), TASKS], names=keys)
    print(f"{books[0].name} / Initial Screening / Seen 3; tasks {TASKS}")
    return (100 * values.groupby(level=keys).mean()).reindex(full_index).rename(columns=CONDITIONS)


def summarize(tasks):
    # Each input block is reindexed to exactly the requested tasks.
    scores = tasks.groupby(level="method", sort=False).agg(lambda s: s.mean(skipna=False))
    scores[AVG] = scores[PERTURBED].mean(axis=1, skipna=False)
    gains = scores.sub(scores.loc["Pretrained"], axis="columns")
    nominal = scores["Nominal"]
    perturbed = scores[PERTURBED + [AVG]]
    for method in nominal.index[nominal.isna() | nominal.eq(0)]:
        reason = "missing" if pd.isna(nominal[method]) else "zero"
        print(f"Retention undefined for {method}: {reason} nominal SR.")
    retention = perturbed.div(nominal.where(nominal.gt(0)), axis="index") * 100
    degradation = perturbed.rsub(nominal, axis="index")
    for title, frame in [("Extracted task SR (%)", tasks), ("Absolute SR (%)", scores),
                         ("Change vs pretrained (pp)", gains),
                         ("Retention (100 × perturbed task-mean SR / own nominal task-mean SR)", retention),
                         ("Degradation (own nominal − perturbed SR, pp)", degradation)]:
        print(f"\n{title}\n{frame.to_string(na_rep='N/A', float_format=str)}")
    print("\nMissing evaluations (tasks absent from each three-task mean):")
    missing = []
    for method, block in tasks.groupby(level="method", sort=False):
        for condition in block:
            ids = block[condition].index.get_level_values("task")[block[condition].isna()]
            if len(ids):
                missing.append((method, condition, ", ".join(map(str, ids))))
    print(pd.DataFrame(missing, columns=["Method", "Condition", "Missing tasks"])
          .to_string(index=False) if missing else "None")
    return scores, gains, retention


def draw_panel(ax, frame, gains=None, compact=False):
    retention = gains is None
    style_axis(ax, "Performance Retention (%)" if retention else "Success Rate (%)")
    if retention:
        peak = max([100, *frame.stack().tolist()])
        ax.set_ylim(0, 10 * ceil(peak * 0.11))
        ax.axhline(100, color="#89939F", lw=1, ls=":", zorder=1)
    # Center only observed bars; never draw placeholders for missing scores.
    step = 0.35 if compact else 0.31
    centers = [i + (0.06 if i == len(frame.columns)-1 else 0) for i in range(len(frame.columns))]
    for center, condition in zip(centers, frame):
        available = frame[condition].dropna()
        baseline = frame.loc["Pretrained", condition]
        for i, (method, height) in enumerate(available.items()):
            x = center + step * (i - (len(available)-1)/2)
            ax.bar(x, height, width=step * 0.97, color=COLORS[method])
            # Move the label clear of a reference line only if it would cross the text.
            anchor = height
            for level in ([baseline, 100] if retention else [baseline]):
                if 0 <= level - anchor < 0.06 * ax.get_ylim()[1]:
                    anchor = level
            ax.annotate(f"{height:.1f}", (x, anchor), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, annotation_clip=False)
            if not retention and method != "Pretrained" and pd.notna(baseline):
                gain = gains.loc[method, condition]
                # Center in the larger section of the bar, clear of the reference line.
                split = min(height, baseline)
                y = split / 2 if split >= height - split else (split + height) / 2
                ax.text(x, y, f"{gain:+.1f}".replace("-", "−"), ha="center", va="center",
                        fontsize=10.5, color="#16703B" if gain > 0 else "#485260",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
        if pd.notna(baseline):
            half = step * len(available)/2 + 0.02
            ax.hlines(baseline, center-half, center+half, colors="#444D5A",
                      linewidth=1.1, linestyles=(0, (4, 3)), alpha=0.82, zorder=2.5)
    if not retention:
        ax.axvline((centers[0]+centers[1])/2, color="#C4CAD1", lw=1)
    ax.axvline((centers[-1]+centers[-2])/2, color="#C4CAD1", lw=1)
    labels = ["Average" if retention and col == AVG else col for col in frame]
    ax.set_xticks(centers, [label.replace(" ", "\n") if compact else label for label in labels])
    ax.set_xlim(centers[0]-0.5, centers[-1]+0.5)


def plot(frame, gains=None):
    retention = gains is None
    fig, ax = plt.subplots(figsize=(9.5 if retention else 11.75, 5.9))
    draw_panel(ax, frame, gains)
    methods = frame.index[frame.notna().any(axis=1)]
    if len(methods):
        ax.legend(handles=[Patch(facecolor=COLORS[m], label=METHODS[m]) for m in methods],
                  loc="lower center", bbox_to_anchor=(0.5, 1.12 if retention else 1.03), ncol=len(methods),
                  frameon=False, handlelength=1.15, columnspacing=1.6)
    if retention:
        note = "Retention = perturbed / nominal three-task mean SR × 100   ·   100% = no degradation"
        ax.text(0.5, 1.075, note,
                transform=ax.transAxes, ha="center", va="bottom", fontsize=12, color="#485260")
    save(fig, "rq2_robustness_retention" if retention else "rq2_robustness_comparison")


def plot_combined(scores, gains, retention):
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 5.4), width_ratios=[5, 4],
                                      layout="constrained")
    draw_panel(left, scores, gains, compact=True)
    draw_panel(right, retention, compact=True)
    left.set_title("(a) Absolute Robustness", fontsize=16, pad=12)
    right.set_title("(b) Relative Robustness", fontsize=16, pad=12)
    fig.legend(handles=[Patch(facecolor=COLORS[m], label=name) for m, name in METHODS.items()],
               loc="outside upper center", ncol=2, frameon=False, handlelength=1.15,
               columnspacing=1.6)
    save(fig, "rq2_combined")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 16,
                         "pdf.fonttype": 42, "text.color": "#232B35", "axes.labelcolor": "#232B35",
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    scores, gains, retention = summarize(load_tasks())
    plot_combined(scores, gains, retention)
    print(f"\nCaption: {CAPTION}")
    plot(scores, gains)
    plot(retention)
