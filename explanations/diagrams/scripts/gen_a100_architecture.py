#!/usr/bin/env python3
"""The simulated A100 split into two GPU partitions: inside an SM, the local
interconnect, memory partitions (L2 bank + memory controller), the coherent
NoC between the partitions, and the two access paths:
  A  local access: SM -> local interconnect -> a memory partition of the same
     GPU partition;
  B  remote access: the request reaches its own partition's L2 first (every SM
     request goes to its own partition's L2), then crosses the coherent NoC to
     the line's home memory partition in the other GPU partition.

Counts follow configs/tested-cfgs/SM80_A100_AFM/gpgpusim.config:
  -gpgpu_n_clusters 98, -gpgpu_n_cores_per_cluster 1  -> 49 SMs per partition
  -gpgpu_n_mem 40, -gpgpu_n_sub_partition_per_mchannel 2
      -> 20 memory partitions per GPU partition, 2 L2 slices each
  -gpgpu_cache:dl2 S:256:128:16 -> 512 KB per slice, 40 MB in total
  -gpgpu_unified_l1d_size 192 -> 192 KB L1D / shared memory per SM
  -inter_chiplet_queue_latency 94 -> 94 cycles across the NoC
Layout after Fig. 1 of Yoon et al., "Boosting LLC Bandwidth Utilization in
GPUs through Adaptive Fine-Grained Data Migration" (DATE 2026).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_a100_architecture.py
writes explanations/diagrams/architecture/a100_partition_architecture.svg.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "path"  # text as shapes: same on every machine

INK = "#14213D"
EDGE = "#333333"
PART_FILL = "#F2F2F2"
SM_FILL = "#DCDCDC"
BOX_FILL = "#FFFFFF"
MEM_FILL = "#D6ECF8"
MEM_EDGE = "#5B9BD5"
NOC_FILL = "#FFC000"
LOCAL_RED = "#E0201B"
REMOTE_BLUE = "#1F6FC5"


def box(ax, x, y, w, h, fill, edge=EDGE, lw=1.4, r=0.6, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw,
                                linestyle=ls, zorder=z))


def text(ax, x, y, s, size=11, weight="normal", style="normal", color=INK,
         z=6, ha="center"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, fontweight=weight,
            fontstyle=style, color=color, zorder=z)


def darrow(ax, x, y0, y1, z=3):
    """Short double-headed connector."""
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="<|-|>",
                                 mutation_scale=9, linewidth=1.8,
                                 color="#111111", zorder=z))


def path(ax, pts, color, z=7):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=3, zorder=z,
            solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=16, linewidth=3, color=color,
                                 zorder=z))


def badge(ax, x, y, letter):
    ax.add_patch(plt.Circle((x, y), 1.05, color="#111111", zorder=9))
    text(ax, x, y, letter, size=10, weight="bold", color="white", z=10)


# Vertical layout (y): DRAM, NoC, then each GPU partition: memory
# partitions, local interconnect, SMs. Gaps leave room for the connectors.
DRAM = (1.0, 5.0)
NOC = (8.0, 12.0)
PART = (15.0, 58.0)
MEM = (16.0, 33.0)
XBAR = (36.5, 39.3)
SM = (42.5, 53.5)
L2_BOX = (MEM[1] - 9.2, MEM[1] - 6.2)   # L2 bank box inside a partition
MC_BOX = (MEM[1] - 13.2, MEM[1] - 10.2)  # memory controller box


def memory_partition(ax, x, w, label=True):
    y0, y1 = MEM
    box(ax, x, y0, w, y1 - y0, MEM_FILL, edge=MEM_EDGE, lw=1.4, r=0.8)
    if not label:
        text(ax, x + w / 2, (y0 + y1) / 2, "Mem.\nPart.", size=10,
             style="italic")
        return
    text(ax, x + w / 2, y1 - 2.6, "Memory\nPartition", size=11,
         style="italic")
    box(ax, x + 1.2, L2_BOX[0], w - 2.4, 3.0, BOX_FILL, r=0.3, z=3)
    text(ax, x + w / 2, sum(L2_BOX) / 2, "L2 Bank", size=10)
    box(ax, x + 1.2, MC_BOX[0], w - 2.4, 3.0, BOX_FILL, r=0.3, z=3)
    text(ax, x + w / 2, sum(MC_BOX) / 2, "Mem. Ctrl.", size=10)


def main():
    fig, ax = plt.subplots(figsize=(13, 7.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    # Coherent NoC: below both partitions, every memory partition reaches it.
    box(ax, 1.5, NOC[0], 97, NOC[1] - NOC[0], NOC_FILL, lw=1.4, r=0.8, z=4)
    text(ax, 26.0, sum(NOC) / 2,
         "Coherent NoC (inter-partition link, 94 cycles)", size=12,
         weight="bold", style="italic", z=5)

    # ---------------- GPU partition 0 (detailed)
    box(ax, 1.5, PART[0], 64.0, PART[1] - PART[0], PART_FILL, lw=1.6, r=1.2,
        z=1)
    text(ax, 33.5, PART[1] - 2.0,
         "GPU Partition 0  ·  49 SMs  ·  20 memory partitions", size=13,
         weight="bold", style="italic")
    # SM stack: two shadows and the front SM.
    sy, sh = SM[0], SM[1] - SM[0]
    for d in (1.0, 0.5):
        box(ax, 3.5 + d, sy + d, 59.0, sh, SM_FILL, r=0.6, z=2)
    box(ax, 3.5, sy, 59.0, sh, SM_FILL, r=0.6, z=2)
    text(ax, 59.0, sy + sh - 1.8, "SM", size=11, style="italic")
    box(ax, 5.0, sy + 6.0, 11.5, 3.6, BOX_FILL, r=0.3, z=3)
    text(ax, 10.75, sy + 7.8, "SIMD Cores", size=10)
    box(ax, 5.0, sy + 1.4, 11.5, 3.6, BOX_FILL, r=0.3, z=3)
    text(ax, 10.75, sy + 3.2, "LSU", size=10)
    ax.add_patch(Polygon([(17.5, sy + 9.6), (17.5, sy + 1.4), (24.0, sy + 3.6),
                          (24.0, sy + 7.4)], closed=True, facecolor=BOX_FILL,
                         edgecolor=EDGE, linewidth=1.4, zorder=3))
    text(ax, 20.6, sy + 5.5, "Coal.", size=10, style="italic")
    box(ax, 26.0, sy + 1.4, 12.5, 8.2, BOX_FILL, r=0.3, z=3)
    text(ax, 32.25, sy + 5.5, "Register\nFile", size=10)
    box(ax, 40.5, sy + 1.4, 14.5, 8.2, BOX_FILL, r=0.3, z=3)
    text(ax, 47.75, sy + 5.5, "L1D / Shared\nMem. (192 KB)", size=10)

    # Local interconnect (crossbar) of partition 0.
    box(ax, 3.5, XBAR[0], 59.0, XBAR[1] - XBAR[0], BOX_FILL, r=0.3, z=3)
    text(ax, 24.0, sum(XBAR) / 2, "Local Interconnect (crossbar)", size=10)
    darrow(ax, 24.0, XBAR[1], SM[0])

    # Memory partitions of partition 0: two shown, "...", one more.
    mp = [(3.5, 15.5), (21.0, 15.5), (47.0, 15.5)]
    for x, w in mp:
        memory_partition(ax, x, w)
        darrow(ax, x + w / 2 - 4.0, MEM[1], XBAR[0])
        darrow(ax, x + w / 2 - 4.0, NOC[1], MEM[0])
    text(ax, 42.0, sum(MEM) / 2, "• • •", size=13, weight="bold")

    # ---------------- GPU partition 1 (compact)
    box(ax, 68.5, PART[0], 30.0, PART[1] - PART[0], PART_FILL, lw=1.6, r=1.2,
        z=1)
    text(ax, 83.5, PART[1] - 2.0, "GPU Partition 1  ·  49 SMs", size=13,
         weight="bold", style="italic")
    for x in (70.0, 77.5, 91.0):
        box(ax, x, SM[0] + 1.0, 6.0, 7.5, SM_FILL, r=0.5, z=2)
        text(ax, x + 3.0, SM[0] + 4.75, "SM", size=10, style="italic")
        darrow(ax, x + 3.0, XBAR[1], SM[0] + 1.0)
    text(ax, 87.25, SM[0] + 4.75, "• • •", size=13, weight="bold")
    box(ax, 70.0, XBAR[0], 27.0, XBAR[1] - XBAR[0], BOX_FILL, r=0.3, z=3)
    text(ax, 83.5, sum(XBAR) / 2, "Local Interconnect", size=10)
    memory_partition(ax, 70.0, 15.0)
    darrow(ax, 81.0, MEM[1], XBAR[0])
    darrow(ax, 81.0, NOC[1], MEM[0])
    text(ax, 88.0, sum(MEM) / 2, "• •", size=13, weight="bold")
    memory_partition(ax, 91.0, 6.0, label=False)
    darrow(ax, 94.0, MEM[1], XBAR[0])
    darrow(ax, 94.0, NOC[1], MEM[0])

    # DRAM under each memory partition.
    for x, w in mp + [(70.0, 15.0), (91.0, 6.0)]:
        box(ax, x, DRAM[0], w, DRAM[1] - DRAM[0], BOX_FILL, r=0.4, z=3)
        text(ax, x + w / 2, sum(DRAM) / 2, "HBM2" if w > 8 else "HBM",
             size=10)
        darrow(ax, x + w / 2, DRAM[1], NOC[0])

    # Access paths, both starting at the L1D.
    # A (local): L1D -> local interconnect -> L2 bank in partition 0.
    path(ax, [(45.0, SM[0] + 1.4), (45.0, sum(XBAR) / 2),
              (50.5, sum(XBAR) / 2), (50.5, L2_BOX[1])], LOCAL_RED)
    badge(ax, 43.0, (XBAR[1] + SM[0]) / 2, "A")
    # B (remote): L1D -> own partition's L2 (miss) -> NoC -> the line's home
    # L2 bank in partition 1.
    path(ax, [(52.0, SM[0] + 1.4), (52.0, XBAR[1] - 0.7),
              (59.5, XBAR[1] - 0.7), (59.5, sum(NOC) / 2),
              (72.5, sum(NOC) / 2), (72.5, L2_BOX[0])], REMOTE_BLUE)
    badge(ax, 66.0, sum(NOC) / 2, "B")

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, "..", "architecture"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "a100_partition_architecture.svg")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
