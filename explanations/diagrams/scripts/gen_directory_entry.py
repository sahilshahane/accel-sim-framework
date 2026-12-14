#!/usr/bin/env python3
"""What replication adds to AFM's migration directory entry, and the states of
the new Replica field. Fields and transitions follow
gpu-simulator/gpgpu-sim/src/gpgpu-sim/migration_directory.h (entry_t) and
l2cache.cc:
  count_forward_for_replica()  fwd_reads / window_start; NONE -> PENDING once
                               fwd_reads reaches -l2_replication_threshold
                               within -l2_replication_window, unless in
                               cooldown or a fill is still in flight
  on_replica_fill_reply()      PENDING -> PRESENT when the owner's reply fills
                               home's L2; PENDING -> NONE if no fill made it
                               (owner NACK, no clean way)
  drop_replica(), on_l2_line_evicted(), directory conflict
                               PRESENT -> NONE (owner or home write, eviction
                               from home's L2, directory entry evicted);
                               PENDING -> NONE on a write before the fill
Every drop or cancel sets replica_cooldown_until = now + cooldown.

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_directory_entry.py
writes explanations/diagrams/replication/directory_entry.svg.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "path"  # text as shapes: same on every machine

INK = "#14213D"
MUTED = "#4A5568"
AFM_FILL = "#E6E6E6"
NEW_FILL = "#BFEDE2"
NEW_EDGE = "#00806A"
STATE_FILL = {"NONE": "#FFFFFF", "PENDING": "#F8CBAD", "PRESENT": "#B4F0BE"}
ARROW = "#14213D"
DROP = "#C2410C"


def cell(ax, x, y, w, h, label, fill, edge="#333333", size=12, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                facecolor=fill, edgecolor=edge, linewidth=1.4,
                                zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=size, fontweight="bold" if bold else "normal",
            color=INK, zorder=3)


def note(ax, x, y, s, size=10, color=MUTED, ha="center", style="normal"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
            fontstyle=style, zorder=4, linespacing=1.25)


def arrow(ax, p0, p1, rad, color=ARROW, lw=2.0):
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>", mutation_scale=16,
                                 linewidth=lw, color=color, zorder=3,
                                 shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # ---- the entry, before and after
    afm = [("Tag", 7.0), ("Owner", 7.0), ("Valid", 6.0), ("LRU", 6.0)]
    new = [("Fwd. reads", 11.5), ("Window start", 13.0), ("Replica", 10.5),
           ("Fills in flight", 13.0), ("Cooldown until", 13.5)]
    x0, h = 12.0, 5.5
    note(ax, x0 - 1.0, 57.0, "AFM entry", size=12, color=INK, ha="right")
    x = x0
    for name, w in afm:
        cell(ax, x, 54.25, w, h, name, AFM_FILL)
        x += w
    note(ax, x0 - 1.0, 45.0, "With\nreplication", size=12, color=INK,
         ha="right")
    x = x0
    for name, w in afm:
        cell(ax, x, 42.25, w, h, name, AFM_FILL)
        x += w
    afm_end = x
    purpose = ["home reads sent\nto the owner",
               "start of the\n10K-cycle window",
               "NONE, PENDING\nor PRESENT",
               "replica fills\nnot yet back",
               "no new replica\nbefore this"]
    for (name, w), why in zip(new, purpose):
        cell(ax, x, 42.25, w, h, name, NEW_FILL, edge=NEW_EDGE)
        note(ax, x + w / 2, 37.6, why, size=9)
        x += w
    note(ax, (x0 + afm_end) / 2, 37.6, "unchanged", size=9.5,
         style="italic")
    # bracket over the added fields
    ax.plot([afm_end, afm_end, x, x], [48.6, 49.4, 49.4, 48.6],
            color=NEW_EDGE, linewidth=1.6, zorder=3)
    note(ax, (afm_end + x) / 2, 51.0, "added for replication", size=11,
         color=NEW_EDGE)
    note(ax, 50.0, 32.4,
         "Simulator bookkeeping as well: a hit count (statistics) and an "
         "entry id, so a fill for an entry\nthat was dropped never lands "
         "in a newer one.", size=9.5, style="italic")

    # ---- the Replica field's states
    note(ax, 50.0, 27.0, "States of the Replica field", size=13, color=INK)
    bw, bh, by = 16.0, 6.0, 11.0
    pos = {"NONE": 9.0, "PENDING": 42.0, "PRESENT": 75.0}
    for name, x in pos.items():
        ax.add_patch(FancyBboxPatch((x, by), bw, bh,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=STATE_FILL[name],
                                    edgecolor=INK, linewidth=1.8, zorder=2))
        note(ax, x + bw / 2, by + bh / 2, name, size=13, color=INK)
    top, low = by + bh, by
    nx, px, rx = pos["NONE"], pos["PENDING"], pos["PRESENT"]
    # NONE -> PENDING
    arrow(ax, (nx + bw - 2, top), (px + 2, top), rad=-0.35)
    note(ax, (nx + bw + px) / 2, top + 7.0,
         "N-th forwarded read in the window\n(not in cooldown, no fill in "
         "flight)", size=9.5, color=INK)
    # PENDING -> PRESENT
    arrow(ax, (px + bw - 2, top), (rx + 2, top), rad=-0.35)
    note(ax, (px + bw + rx) / 2, top + 7.0,
         "the owner's reply also fills\nhome's L2 (clean)", size=9.5,
         color=INK)
    # PENDING -> NONE (cancel)
    arrow(ax, (px, by + bh / 2), (nx + bw, by + bh / 2), rad=0.0,
          color=DROP)
    note(ax, (nx + bw + px) / 2, by + bh / 2 - 2.6,
         "write before the fill,\nor owner NACK", size=9.5, color=DROP)
    # PRESENT -> NONE (drop)
    arrow(ax, (rx + bw / 2, low), (nx + bw / 2, low), rad=-0.18, color=DROP)
    note(ax, 50.0, 2.0,
         "write by owner or home, eviction from home's L2, or directory "
         "conflict: drop", size=9.5, color=DROP)
    note(ax, 99.0, 25.0, "Every drop or cancel starts\nthe 100K-cycle cooldown",
         size=9.5, color=DROP, ha="right", style="italic")

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, "..", "replication"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "directory_entry.svg")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
