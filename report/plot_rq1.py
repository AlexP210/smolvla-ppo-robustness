"""Rebuild the RQ1 task comparison: python report/plot_rq1.py

Pass --also-average to regenerate the separate average-only figure as well.

Requires matplotlib, pandas, and openpyxl (xlrd for legacy .xls).
"""
import argparse
from pathlib import Path
from figure_paths import figure_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
TASKS = [0, 2, 5]
COLORS = dict(Pretrained="#9CA3AF", PPO="#6495C6", GRPO="#A78BCA",
              QC="#365F91", OGPO="#168F83")
ALIASES = {"base vla": "Pretrained", "nomial ogpo": "OGPO",
           **{f"nominal {m.lower()}": m for m in COLORS if m != "Pretrained"}}


def load_results():
    books = sorted(p for p in HERE.iterdir() if p.suffix.lower() in {".xls", ".xlsx"}
                   and not p.name.startswith("~$"))
    if len(books) != 1:
        raise ValueError(f"Expected one results workbook in {HERE}; found {books}")
    df = pd.read_excel(books[0], sheet_name="Initial Screening")
    df.columns = df.columns.str.strip().str.lower()
    df["method"] = df["model"].str.strip().str.lower().map(ALIASES)
    df["task"] = pd.to_numeric(df["task"], errors="coerce")
    rows = df.loc[df.method.notna() & df.task.isin(TASKS)].copy()
    rows["nominal"] = pd.to_numeric(rows["nominal"], errors="raise")
    if not rows.nominal.dropna().between(0, 1).all():
        raise ValueError("Expected nominal success rates as fractions in [0, 1].")
    keys = ["method", "task"]
    if "seed" in rows:
        keys.append("seed")
    if rows.duplicated(keys).any():
        raise ValueError(f"Ambiguous duplicate nominal evaluations for {keys}.")
    rows["percent"] = 100 * rows.nominal
    by_task = rows.groupby(["method", "task"]).percent
    scores = by_task.mean().unstack().reindex(index=list(COLORS), columns=TASKS)
    if scores.isna().any().any():
        raise ValueError(f"Missing nominal method/task result(s):\n{scores}")
    print(f"{books[0].name} / Initial Screening / nominal")
    if "seed" in rows:
        print("Observed seed counts and sample SD (pp):\n", by_task.agg(["count", "std"]))
    else:
        print("No individual seed results; no error bars.")
    scores["Average"] = scores.mean(axis=1, skipna=False)
    gains = scores.sub(scores.loc["Pretrained"], axis="columns")
    headers = {t: f"Task {t}" for t in TASKS}
    print("\nSuccess rate (%)\n", scores.rename(columns=headers).to_string(float_format="%.2f"))
    print("\nChange from pretrained (percentage points)\n",
          gains.drop(index="Pretrained").rename(columns=headers).to_string(float_format="%+.2f"))
    return scores, gains


def style_axis(ax, ylabel):
    ax.set_ylim(0, 100)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_color("#A3ABB4")
    ax.tick_params(length=0, pad=7)


def save(fig, stem):
    for extension in ("pdf", "png"):
        fig.savefig(figure_path(f"{stem}.{extension}"), dpi=300, bbox_inches="tight",
                    pad_inches=0.12, facecolor="white")
    plt.close(fig)


def plot(scores, gains, also_average=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "axes.labelsize": 16, "pdf.fonttype": 42,
                         "text.color": "#232B35", "axes.labelcolor": "#232B35",
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(15, 5.9))
    centers = [0, 1, 2, 3.13]
    baseline = scores.loc["Pretrained"]
    for i, (method, color) in enumerate(COLORS.items()):
        x = [c + (i - 2) * 0.175 for c in centers]
        bars = ax.bar(x, scores.loc[method], width=0.162, color=color, label=method)
        for bar, group in zip(bars, scores.columns):
            height = bar.get_height()
            # Keep both labels clear of the reference even for small declines.
            anchor = (bar.get_x() + bar.get_width()/2, max(height, baseline[group]))
            ax.annotate(f"{height:.1f}", anchor, xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, annotation_clip=False)
            if method != "Pretrained":
                gain = gains.loc[method, group]
                delta = f"{gain:+.1f}".replace("-", "−")
                ax.annotate(delta, anchor, xytext=(0, 17), textcoords="offset points",
                            ha="center", va="bottom", fontsize=10.5,
                            color="#16703B" if gain > 0 else "#485260",
                            annotation_clip=False)
    for center, level in zip(centers, baseline):
        ax.hlines(level, center - 0.45, center + 0.45, colors="#444D5A",
                  linewidth=1.1, linestyles=(0, (4, 3)), alpha=0.82, zorder=2.5)
    ax.axvline((centers[-2] + centers[-1]) / 2, color="#C4CAD1", lw=1)
    ax.set_xticks(centers, [*(f"Task {t}" for t in TASKS), "Average"])
    ax.margins(x=0.018)
    style_axis(ax, "Success Rate (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=5,
              frameon=False, handlelength=1.15, columnspacing=1.6)
    ax.text(0.5, 1.045, "Signed values: change from pretrained (percentage points)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=12, color="#485260")
    save(fig, "rq1_nominal_task_comparison")

    if not also_average:
        return
    fig, ax = plt.subplots(figsize=(7.7, 4.3))
    style_axis(ax, "Average Success Rate (%)")
    ax.axhline(scores.loc["Pretrained", "Average"], linestyle=(0, (4, 3)),
               color="#67717C", lw=1.2, zorder=1)
    bars = ax.bar(list(COLORS), scores.Average, width=0.69, color=list(COLORS.values()),
                  zorder=2)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=14)
    for bar, (method, gain) in zip(bars, gains["Average"].items()):
        if method != "Pretrained":
            ax.annotate(f"{gain:+.1f} pp", (bar.get_x() + bar.get_width()/2,
                                           bar.get_height()), xytext=(0, -6),
                        textcoords="offset points", va="top", ha="center",
                        fontsize=12, color="white" if method in {"QC", "OGPO"} else "#192531")
    save(fig, "rq1_nominal_average")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--also-average", action="store_true")
    plot(*load_results(), also_average=parser.parse_args().also_average)
