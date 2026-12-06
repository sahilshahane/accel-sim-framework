"""Generate a slide diagram: why the GPU is split into 2 partitions.

Monolithic crossbar: every SM connects to every memory partition -> N x M links.
Two partitions: each half has its own (N/2) x (M/2) crossbar + one inter-partition link.

Output: explanations/diagrams/architecture/gpu_partition_interconnect.svg
(SVG only, for slides).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_partition_diagram.py
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

N_SM = 8  # SMs drawn
N_MP = 8  # memory partitions drawn

SM_COL = "#4C78A8"
MP_COL = "#E45756"
P0_COL = "#4C78A8"
P1_COL = "#F58518"
LINK_COL = "#555555"


def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=color,
            ec="black",
            lw=0.8,
            zorder=3,
        )
    )
    ax.text(x, y, text, ha="center", va="center", color="white", fontsize=fs, fontweight="bold", zorder=4)


def xs(n, left, right):
    step = (right - left) / (n - 1)
    return [left + i * step for i in range(n)]


def draw_monolithic(ax):
    ax.set_title("Monolithic crossbar", fontsize=15, fontweight="bold")
    sm_x = xs(N_SM, 0.5, 9.5)
    mp_x = xs(N_MP, 0.5, 9.5)
    y_sm, y_mp = 8.0, 1.0
    for a in sm_x:
        for b in mp_x:
            ax.plot([a, b], [y_sm - 0.4, y_mp + 0.4], color=LINK_COL, lw=0.7, alpha=0.6, zorder=1)
    for i, x in enumerate(sm_x):
        box(ax, x, y_sm, 0.95, 0.8, f"SM{i}", SM_COL)
    for i, x in enumerate(mp_x):
        box(ax, x, y_mp, 0.95, 0.8, f"MP{i}", MP_COL)
    ax.text(5, -0.6, f"{N_SM} × {N_MP} = {N_SM * N_MP} links",
            ha="center", fontsize=13, fontweight="bold")
    ax.text(5, -1.4, "links = N × M  →  O(N²)\nevery wire spans the whole die",
            ha="center", va="top", fontsize=11, color="#333333")


def draw_partitioned(ax):
    ax.set_title("2 partitions (A100-style)", fontsize=15, fontweight="bold")
    y_sm, y_mp = 8.0, 1.0
    halves = [(0.2, 4.5, P0_COL, "Partition 0", 0), (5.5, 9.8, P1_COL, "Partition 1", N_SM // 2)]
    for left, right, col, name, off in halves:
        ax.add_patch(
            FancyBboxPatch(
                (left - 0.2, 0.2), right - left + 0.4, 8.8,
                boxstyle="round,pad=0.05,rounding_size=0.3",
                fc=col, alpha=0.08, ec=col, lw=1.5, ls="--", zorder=0,
            )
        )
        ax.text((left + right) / 2, 9.3, name, ha="center", fontsize=11, color=col, fontweight="bold")
        sm_x = xs(N_SM // 2, left + 0.3, right - 0.3)
        mp_x = xs(N_MP // 2, left + 0.3, right - 0.3)
        for a in sm_x:
            for b in mp_x:
                ax.plot([a, b], [y_sm - 0.4, y_mp + 0.4], color=col, lw=0.9, alpha=0.7, zorder=1)
        for i, x in enumerate(sm_x):
            box(ax, x, y_sm, 0.95, 0.8, f"SM{off + i}", SM_COL)
        for i, x in enumerate(mp_x):
            box(ax, x, y_mp, 0.95, 0.8, f"MP{off + i}", MP_COL)
    # inter-partition link
    ax.annotate("", xy=(5.6, 4.5), xytext=(4.4, 4.5),
                arrowprops=dict(arrowstyle="<->", lw=3, color="black"), zorder=5)
    ax.text(5.0, 5.0, "inter-partition\nlink", ha="center", va="bottom", fontsize=9,
            fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.9), zorder=6)
    half = (N_SM // 2) * (N_MP // 2)
    ax.text(5, -0.6, f"2 × ({N_SM // 2} × {N_MP // 2}) = {2 * half} links + 1 bridge",
            ha="center", fontsize=13, fontweight="bold")
    ax.text(5, -1.4, "links = 2 × (N/2)(M/2) = N·M / 2\neach wire spans only half the die",
            ha="center", va="top", fontsize=11, color="#333333")


def draw_growth(ax):
    ax.set_title("Crossbar links vs. GPU size", fontsize=15, fontweight="bold")
    n = list(range(8, 129, 4))  # SMs; memory partitions assumed to scale with SMs (M = N)
    mono = [k * k for k in n]
    part = [2 * (k // 2) * (k // 2) for k in n]
    ax.plot(n, mono, color=MP_COL, lw=2.5, label="Monolithic: N²")
    ax.plot(n, part, color=P0_COL, lw=2.5, label="2 partitions: 2·(N/2)²")
    ax.fill_between(n, part, mono, color="#999999", alpha=0.15, label="links saved")
    ax.set_xlabel("N = # SMs (memory partitions scale with N)", fontsize=11)
    ax.set_ylabel("# crossbar links (crosspoints)", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def main():
    fig = plt.figure(figsize=(18, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.15)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    for ax in (ax1, ax2):
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-3.0, 9.8)
        ax.axis("off")
    draw_monolithic(ax1)
    draw_partitioned(ax2)
    draw_growth(ax3)
    fig.suptitle("Why split the GPU into 2 partitions?  Interconnect cost grows as O(N²)",
                 fontsize=18, fontweight="bold", y=1.0)
    out = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "architecture"))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "gpu_partition_interconnect.svg")
    fig.savefig(path, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
