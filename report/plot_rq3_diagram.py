"""Generate the RQ3 training diagram as PNG, PDF, and SVG in report/figures/."""
from figure_paths import figure_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(12, 3.05))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set(xlim=(0, 1200), ylim=(0, 305))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    gray, blue, teal, ink = "#687787", "#2860c7", "#16877f", "#17212b"

    def box(x, y, w, h, edge, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                    linewidth=1.35, edgecolor=edge, facecolor=fill, zorder=3))

    def line(xs, ys):
        ax.plot(xs, ys, color=gray, lw=1.35, zorder=1, solid_capstyle="round")

    def arrow(x1, y, x2):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=12,
                                     color=gray, lw=1.35, shrinkA=0, shrinkB=3, zorder=2))

    def text(x, y, s, size=15, weight="bold", color=ink):
        ax.text(x, y, s, ha="center", va="center", fontsize=size, fontweight=weight,
                color=color, zorder=4)

    # Connectors stay entirely outside boxes.
    line([207, 250, 250], [152, 152, 245])
    line([250, 250], [152, 88])
    arrow(250, 245, 322)
    arrow(250, 88, 322)
    line([756, 807, 807], [245, 245, 152])
    line([756, 807, 807], [88, 88, 152])
    arrow(807, 152, 864)

    box(16, 111, 191, 82, gray, "#f2f3f5")
    box(322, 211, 434, 68, gray, "#f2f3f5")
    box(322, 18, 434, 140, blue, "#eff4fd")
    box(864, 111, 320, 82, teal, "#e6f4f1")
    text(111.5, 164, "Training", 16, "bold")
    text(111.5, 139, "episode", 16)
    text(539, 245, "Nominal environment", 17, "bold")
    text(539, 135, "Perturbed environment", 17, "bold", blue)
    ax.plot([340, 738], [116, 116], color="#c3d3ef", lw=1, zorder=4)
    text(539, 90, "Type: Brightness / Colour / Damping", 13.5)
    text(539, 53, "Level: Up to 2 or 3", 14)
    text(1024, 152, "OGPO training", 18, "bold", teal)
    text(284, 265, "1 − p", 14)
    text(284, 106, "p", 14)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(figure_path(f"rq3_diagram.{ext}"), dpi=400, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
