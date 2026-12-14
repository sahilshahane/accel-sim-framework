#!/usr/bin/env python3
"""GPU basics, three diagrams for the background slides:

  1. gpu_kernel.svg   a CUDA __global__ function is compiled (nvcc -> PTX ->
     SASS) and launched as a kernel: a grid of thread blocks, each block made
     of warps of 32 threads.
  2. gpu_block_to_sm.svg   the block scheduler hands thread blocks to SMs
     round-robin over all 98 SMs (gpgpu_sim::issue_block2core, gpu-sim.cc),
     so blocks land in both GPU partitions; inside an SM, 4 warp schedulers
     issue from ready warps.
  3. gpu_sm_memory.svg   how SMs reach memory: LSU -> coalescer -> private
     L1D -> interconnect -> shared L2 slices -> HBM2.

Numbers follow configs/tested-cfgs/SM80_A100_AFM/gpgpusim.config:
  -gpgpu_n_clusters 98, -gpgpu_n_cores_per_cluster 1  -> 98 SMs, 49 per partition
  -gpgpu_shader_core_pipeline 2048:32 -> 2048 threads (64 warps of 32) per SM
  -gpgpu_shader_cta 32, -gpgpu_shader_registers 65536
  -gpgpu_num_sched_per_core 4 -> 4 warp schedulers per SM
  -gpgpu_unified_l1d_size 192 -> 192 KB L1D + shared memory per SM
  -gpgpu_cache:dl1 ...,L:T:m:N:L -> L1D write-through, no write-allocate
  -gpgpu_cache:dl2 S:256:128:16,L:B:... -> 512 KB per slice, write-back
  -gpgpu_n_mem 40, -gpgpu_n_sub_partition_per_mchannel 2 -> 80 L2 slices, 40 MB
CUDA concepts after the CUDA C++ Programming Guide (Kernels, Thread
Hierarchy, SIMT Architecture).

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_gpu_basics.py [--png DIR]
writes explanations/diagrams/gpu_basics/*.svg (and PNG previews into DIR).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "path"  # text as shapes: same on every machine

INK = "#14213D"
BODY = "#4A5568"
MUTED = "#5B6472"
LINE = "#B8B4A8"
PAPER = "#F7F6F2"
TONE = "#ECEAE3"
WHITE = "#FFFFFF"
TEAL = "#00806A"
TEAL_L = "#D3EFE8"
SOFT = "#C3CEDF"
BLUE = "#1F6FC5"
BLUE_L = "#D6E6F8"
ORANGE = "#C2410C"
ORANGE_L = "#FBE3D6"
MONO = ["Liberation Mono", "DejaVu Sans Mono"]

W, H = 160, 75  # drawing units; figure is 16 x 7.5 inches


def new_fig():
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill=WHITE, edge=INK, lw=1.5, r=1.0, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw,
                                linestyle=ls, zorder=z))


def text(ax, x, y, s, size=13, weight="normal", color=INK, ha="center",
         va="center", z=6, family=None, style="normal", rotation=0):
    kw = {"family": family} if family else {}
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, fontweight=weight,
            color=color, zorder=z, fontstyle=style, rotation=rotation, **kw)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=2.0, z=4, style="-|>", ms=16,
          ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=ms, color=color, linewidth=lw,
                                 linestyle=ls, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def zoom(ax, a, b, c, d, color=LINE, z=1):
    """Two thin lines from the small thing (a, b) to the big one (c, d)."""
    for (x0, y0), (x1, y1) in ((a, c), (b, d)):
        ax.plot([x0, x1], [y0, y1], color=color, lw=1.2, ls=(0, (4, 3)),
                zorder=z)


# 1. Function -> kernel -> grid -> blocks -> warps -> threads ---------------

def gen_kernel(path):
    fig, ax = new_fig()

    # CUDA source
    box(ax, 2, 33, 54, 38, fill=WHITE, edge=LINE)
    text(ax, 5, 67.5, "CUDA C++ source", size=13, weight="bold", ha="left",
         color=MUTED)
    code = [
        ("__global__", " void add(float *a, float *b, int n) {"),
        ("", "  int i = blockIdx.x * blockDim.x"),
        ("", "        + threadIdx.x;"),
        ("", "  if (i < n) a[i] += b[i];"),
        ("", "}"),
        ("", ""),
        ("", "// on the CPU"),
        ("", "add<<<4096, 256>>>(a, b, n);"),
    ]
    for k, (kw, rest) in enumerate(code):
        y = 62.5 - k * 3.6
        col = MUTED if rest.startswith("//") else INK
        if kw:
            text(ax, 5, y, kw, size=12.5, ha="left", color=TEAL,
                 weight="bold", family=MONO)
            text(ax, 5 + 10.4, y, rest, size=12.5, ha="left", color=col,
                 family=MONO)
        else:
            text(ax, 5, y, rest, size=12.5, ha="left", color=col,
                 family=MONO)

    # compile chain
    y = 22
    stages = [("CUDA C++", 2), ("PTX", 22), ("SASS", 42)]
    for name, x in stages:
        box(ax, x, y - 4, 14, 8, fill=TONE, edge=INK)
        text(ax, x + 7, y, name, size=14, weight="bold")
    arrow(ax, 16, y, 22, y)
    arrow(ax, 36, y, 42, y)
    text(ax, 19, y + 6, "nvcc", size=12, color=MUTED, family=MONO)
    text(ax, 39, y + 6, "ptxas", size=12, color=MUTED, family=MONO)
    text(ax, 29, y - 8.5, "SASS: the GPU's machine code\n(what our traces record)",
         size=12, color=MUTED)
    arrow(ax, 9, 33, 9, 26.2, color=MUTED, lw=1.5, ms=12)

    # launch arrow
    arrow(ax, 56, 50, 66, 50, lw=2.5, ms=20)
    text(ax, 61, 54, "launch", size=13, weight="bold")

    # grid of blocks
    gx, gy, gw, gh = 66, 31, 40, 40
    box(ax, gx, gy, gw, gh, fill=TONE, edge=INK, lw=2)
    text(ax, gx + gw / 2, gy + gh - 3.2, "Kernel = grid", size=15,
         weight="bold")
    text(ax, gx + gw / 2, gy + gh - 7.0, "4096 thread blocks", size=12.5,
         color=BODY)
    cols, rows, s, gap = 6, 5, 4.6, 1.3
    x0 = gx + (gw - (cols * s + (cols - 1) * gap)) / 2
    y0 = gy + 3
    for r in range(rows):
        for c in range(cols):
            bx, by = x0 + c * (s + gap), y0 + (rows - 1 - r) * (s + gap)
            hot = (r == 0 and c == cols - 1)
            last = (r == rows - 1 and c == cols - 1)
            box(ax, bx, by, s, s, fill=BLUE if hot else SOFT,
                edge=BLUE if hot else SOFT, lw=1, r=0.5, z=3)
            if last:
                text(ax, bx + s / 2, by + s / 2, "…", size=12, z=7)
    hb = (x0 + (cols - 1) * (s + gap), y0 + (rows - 1) * (s + gap))

    # one block -> warps
    bx, by, bw, bh = 113, 37, 22, 34
    box(ax, bx, by, bw, bh, fill=BLUE_L, edge=BLUE, lw=2)
    zoom(ax, (hb[0] + s, hb[1] + s), (hb[0] + s, hb[1]), (bx, by + bh),
         (bx, by), z=5)
    text(ax, bx + bw / 2, by + bh - 3.2, "Thread block", size=15,
         weight="bold")
    text(ax, bx + bw / 2, by + bh - 6.8, "256 threads = 8 warps", size=12,
         color=BODY)
    for k in range(8):
        wy = by + 2 + k * 2.75
        hot = (k == 0)
        box(ax, bx + 2, wy, bw - 4, 2.1, fill=TEAL if hot else WHITE,
            edge=TEAL, lw=1, r=0.4, z=3)
    text(ax, 147, 54, "runs on\none SM", size=13, color=BLUE,
         weight="bold")

    # one warp -> 32 threads
    wx, wy, ww, wh = 66, 4, 92, 17
    box(ax, wx, wy, ww, wh, fill=TEAL_L, edge=TEAL, lw=2)
    hw_y = by + 2
    zoom(ax, (bx + 2, hw_y), (bx + bw - 2, hw_y), (bx - 4, wy + wh),
         (wx + ww, wy + wh), color=TEAL)
    text(ax, wx + 2, wy + wh - 3.3, "Warp = 32 threads", size=15,
         weight="bold", ha="left")
    text(ax, wx + ww - 2, wy + wh - 3.3,
         "one instruction, 32 threads in lockstep (SIMT)", size=12.5,
         color=BODY, ha="right")
    tw = (ww - 4) / 32
    for t in range(32):
        tx = wx + 2 + t * tw
        box(ax, tx + 0.25, wy + 2.2, tw - 0.5, 6.5, fill=WHITE, edge=TEAL,
            lw=1, r=0.3, z=3)
        if t in (0, 1, 2, 31):
            text(ax, tx + tw / 2, wy + 5.45, str(t), size=9.5, color=TEAL)
    text(ax, wx + ww / 2, wy + 10.6,
         "thread i adds a[i] += b[i]: same code, its own index", size=12,
         color=MUTED)

    fig.savefig(path, transparent=False, facecolor=WHITE)
    return fig


# 2. Thread blocks -> SMs ---------------------------------------------------

def gen_block_to_sm(path):
    fig, ax = new_fig()

    # waiting blocks
    text(ax, 2, 71, "Grid: thread blocks waiting", size=14, weight="bold",
         ha="left")
    s, gap = 5.2, 1.0
    labels = [str(i) for i in range(14)] + ["…"]
    for i, lab in enumerate(labels):
        x = 2 + i * (s + gap)
        p0 = i < 49 and lab != "…"
        box(ax, x, 61, s, s, fill=SOFT, edge=SOFT, lw=1, r=0.5)
        text(ax, x + s / 2, 61 + s / 2, lab, size=11.5, weight="bold")
    text(ax, 2 + 15 * (s + gap), 61 + s / 2, "4095", size=11.5,
         weight="bold", ha="left")

    # block scheduler
    box(ax, 2, 49, 100, 7, fill=INK, edge=INK)
    text(ax, 52, 52.5,
         "Block scheduler: next block → next SM with room (round-robin)",
         size=14, weight="bold", color=WHITE)
    arrow(ax, 52, 61, 52, 56)

    # two partitions of SMs
    parts = [(2, "GPU partition 0", [0, 1, 48]),
             (54, "GPU partition 1", [49, 50, 97])]
    for px, name, sms in parts:
        box(ax, px, 4, 48, 40, fill=PAPER, edge=LINE, lw=1.5, ls="--")
        text(ax, px + 24, 40.5, name + "  (49 SMs)", size=13.5,
             weight="bold")
        text(ax, px + 29.5, 22, "…", size=20, weight="bold")
        for k, sm in enumerate(sms):
            sx = px + (2, 13, 36)[k]
            big = (sm == 97)
            box(ax, sx, 7, 9.8, 29, fill=WHITE, edge=INK, lw=2.6 if big else 1.5)
            text(ax, sx + 4.9, 33, f"SM {sm}", size=12.5, weight="bold")
            # blocks resident on this SM: round-robin over 98 SMs
            for j, blk in enumerate((sm, sm + 98, sm + 196)):
                by = 25.5 - j * 6.5
                box(ax, sx + 1.4, by, 7, 5, fill=BLUE if j == 0 else BLUE_L,
                    edge=BLUE, lw=1, r=0.5, z=3)
                text(ax, sx + 4.9, by + 2.5, str(blk), size=11,
                     weight="bold", color=WHITE if j == 0 else INK)
            text(ax, sx + 4.9, 9.6, "…", size=13)
    for x in (26, 78):
        arrow(ax, x, 49, x, 44.2)
    text(ax, 52, 1.6,
         "blocks 0–48 → partition 0, blocks 49–97 → partition 1, block 98 → SM 0 again …",
         size=12, color=MUTED)

    # inside one SM
    ix, iy, iw, ih = 108, 4, 50, 67
    box(ax, ix, iy, iw, ih, fill=TONE, edge=INK, lw=2)
    zoom(ax, (54 + 36 + 9.8, 36), (54 + 36 + 9.8, 7), (ix, iy + ih), (ix, iy))
    text(ax, ix + iw / 2, iy + ih - 3.5, "Inside one SM", size=15,
         weight="bold")
    text(ax, ix + iw / 2, iy + ih - 7.5,
         "e.g. SM 97: up to 32 blocks, 64 warps, 64K registers", size=12,
         color=BODY)

    # resident warps
    text(ax, ix + 3, 55.5, "resident warps", size=12, color=MUTED, ha="left")
    for k in range(16):
        wx = ix + 3 + (k % 8) * 5.6
        wy = 49.8 - (k // 8) * 3.4
        ready = k in (0, 3, 6, 9, 12, 15)
        box(ax, wx, wy, 4.8, 2.6, fill=TEAL if ready else WHITE,
            edge=TEAL, lw=1, r=0.4, z=3)
    box(ax, ix + 3, 40.2, 2.6, 2.0, fill=TEAL, edge=TEAL, lw=1, r=0.3)
    text(ax, ix + 6.5, 41.2, "ready", size=11, ha="left", color=BODY)
    box(ax, ix + 17, 40.2, 2.6, 2.0, fill=WHITE, edge=TEAL, lw=1, r=0.3)
    text(ax, ix + 20.5, 41.2, "waiting on memory", size=11, ha="left",
         color=BODY)

    # warp schedulers
    for k in range(4):
        sx = ix + 3 + k * 11.2
        box(ax, sx, 26, 9.6, 8, fill=INK, edge=INK)
        text(ax, sx + 4.8, 30.9, "warp", size=11, color=WHITE)
        text(ax, sx + 4.8, 28.4, "sched.", size=11, color=WHITE)
        arrow(ax, sx + 4.8, 26, sx + 4.8, 22.2, lw=1.6, ms=12)
    text(ax, ix + iw / 2, 36.6, "4 schedulers: each issues one ready warp per cycle",
         size=11.5, color=INK, weight="bold")

    # execution units
    units = ["INT/FP32", "FP64", "SFU", "Tensor", "LD/ST"]
    uw = (iw - 6 - 4 * 1.2) / 5
    for k, u in enumerate(units):
        ux = ix + 3 + k * (uw + 1.2)
        box(ax, ux, 14.5, uw, 7.5, fill=WHITE, edge=INK, lw=1.2)
        text(ax, ux + uw / 2, 18.25, u, size=10.5, weight="bold")
    text(ax, ix + iw / 2, 11.8, "execution units", size=12, color=MUTED)
    text(ax, ix + iw / 2, 6.8,
         "a warp waiting on memory\nis skipped: others run meanwhile",
         size=12, color=TEAL, weight="bold")

    fig.savefig(path, transparent=False, facecolor=WHITE)
    return fig


# 3. SMs, L1, interconnect, L2, DRAM ---------------------------------------

def gen_sm_memory(path):
    fig, ax = new_fig()

    # SMs: one expanded, the others as a stack
    sx, sy, sw, sh = 2, 14, 50, 57
    box(ax, sx, sy, sw, sh, fill=TONE, edge=INK, lw=2)
    text(ax, sx + sw / 2, sy + sh - 3.5, "SM 0", size=15, weight="bold")
    # pipeline inside
    inner = [
        ("Warp schedulers + cores", WHITE, INK, 57.5),
        ("LD/ST unit: 32 addresses", WHITE, INK, 47.5),
        ("Coalescer → 32 B sectors", WHITE, INK, 37.5),
    ]
    for name, fill, edge, y in inner:
        box(ax, sx + 4, y, sw - 8, 7, fill=fill, edge=edge, lw=1.4)
        text(ax, sx + sw / 2, y + 3.5, name, size=13, weight="bold")
    for y in (57.5, 47.5, 37.5):
        arrow(ax, sx + sw / 2, y, sx + sw / 2, y - 3, lw=1.6, ms=12)
    box(ax, sx + 4, 17, sw - 8, 17.5, fill=ORANGE_L, edge=ORANGE, lw=2)
    text(ax, sx + sw / 2, 30.3, "L1D + shared memory", size=14,
         weight="bold")
    text(ax, sx + sw / 2, 26.6, "192 KB, private to this SM", size=12.5,
         color=BODY)
    text(ax, sx + sw / 2, 21.0,
         "write-through · not kept coherent\nwith other SMs' L1s",
         size=11.5, color=ORANGE)

    ix, iw = 62, 12  # interconnect column

    # the other SMs, each with its own L1D
    for k, lab in enumerate(("SM 1", "SM 2", None, "SM 97")):
        ox = sx + k * 10.5
        if lab is None:
            text(ax, ox + 4, 6.5, "…", size=16, weight="bold")
            continue
        box(ax, ox, 2.5, 9, 8, fill=TONE, edge=INK, lw=1.2)
        text(ax, ox + 4.5, 6.5, lab, size=11, weight="bold")
    arrow(ax, sx + 41, 6.5, ix, 6.5, color=MUTED, lw=1.6, style="<|-|>",
          ms=12)
    text(ax, sx + 50.5, 9.6, "own L1D each", size=11, color=MUTED)

    # interconnect
    box(ax, ix, 2, iw, 69, fill=INK, edge=INK)
    text(ax, ix + iw / 2, 36.5, "INTERCONNECT  (crossbar)", size=15,
         weight="bold", color=WHITE, rotation=90)
    arrow(ax, sx + sw - 4, 27, ix, 27, color=ORANGE, lw=2.4, ms=18)
    text(ax, 57, 30, "L1 miss", size=12, color=ORANGE, weight="bold")
    arrow(ax, ix, 21, sx + sw - 4, 21, color=TEAL, lw=2.4, ms=18)
    text(ax, 57, 18, "data", size=12, color=TEAL, weight="bold")

    # L2 slices + memory controllers + HBM2
    lx = 84
    text(ax, lx + 37, 71.5, "Shared by all 98 SMs", size=14,
         weight="bold", color=TEAL)
    text(ax, lx + 37, 67.6,
         "80 L2 slices = 40 MB, write-back; each address has one home slice",
         size=11.5, color=BODY)
    for k, sl in enumerate((0, 1, 2, 79)):
        y = (53, 39, 25, 5)[k]
        box(ax, lx, y, 24, 10, fill=TEAL_L, edge=TEAL, lw=1.8)
        text(ax, lx + 12, y + 6.4, f"L2 slice {sl}", size=13,
             weight="bold")
        text(ax, lx + 12, y + 2.9, "512 KB", size=11.5, color=BODY)
        arrow(ax, ix + iw, y + 5, lx, y + 5, lw=1.8, ms=14)
        box(ax, lx + 30, y, 14, 10, fill=WHITE, edge=INK, lw=1.4)
        text(ax, lx + 37, y + 6.4, "mem.", size=11.5, weight="bold")
        text(ax, lx + 37, y + 3.4, "ctrl", size=11.5, weight="bold")
        arrow(ax, lx + 24, y + 5, lx + 30, y + 5, lw=1.6, ms=12)
        arrow(ax, lx + 44, y + 5, lx + 52, y + 5, lw=1.6, ms=12)
    text(ax, lx + 12, 19.5, "⋮", size=20, weight="bold")
    text(ax, lx + 48, 59.2, "L2 miss", size=11, color=MUTED, weight="bold")
    box(ax, lx + 52, 5, 22, 58, fill=SOFT, edge=INK, lw=1.8)
    text(ax, lx + 63, 36, "HBM2", size=16, weight="bold")
    text(ax, lx + 63, 31.5, "DRAM", size=12.5, color=BODY)

    fig.savefig(path, transparent=False, facecolor=WHITE)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", help="also write PNG previews into this folder")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "gpu_basics")
    os.makedirs(out, exist_ok=True)
    for name, gen in (("gpu_kernel", gen_kernel),
                      ("gpu_block_to_sm", gen_block_to_sm),
                      ("gpu_sm_memory", gen_sm_memory)):
        svg = os.path.normpath(os.path.join(out, name + ".svg"))
        fig = gen(svg)
        if args.png:
            fig.savefig(os.path.join(args.png, name + ".png"), dpi=100,
                        facecolor=WHITE)
        plt.close(fig)
        print("wrote", svg)


if __name__ == "__main__":
    main()
