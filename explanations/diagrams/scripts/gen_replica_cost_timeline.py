#!/usr/bin/env python3
"""Why a written line makes its replica cost more than it saves: a timeline
of one replicated line under invalidate-on-write (on top of SM80_A100_AFM).

Two lanes, home (partition 0) and owner (partition 1), with the coherence NoC
between them; time runs left to right (not to scale):
  1  the replica is filled; the fill rides on the owner's reply
  2  home reads hit it locally: the only saving
  3  a store reaches the owner, which holds it and sends a drop to home
     (park_replica_write, new_replica_update in l2cache.cc)
  4  home drops the replica, starts the cooldown and acks; the ack releases
     the held stores (apply_replica_update, apply_replica_ack)
  5  during the 100K-cycle cooldown home reads cross the NoC again
Numbers in the labels: FDTD-2D at threshold 6
(Benchmark/afm_experiments/runs/thr6/fdtd2d/out.log): 17,104 replica hits
for 12,550 replicas = 1.36 reads per replica; 50,118 stores held for 12,550
drops (all by owner writes, l2_replica_drops_owner_write) = about 4 per drop.

Usage (repo root, .venv active):
  python explanations/diagrams/scripts/gen_replica_cost_timeline.py
writes explanations/diagrams/replication/replica_cost_timeline.svg.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

INK, MUTED, GRID = "#14213D", "#5B6472", "#D9D6CC"
SAVE, COST = "#008A17", "#C2410C"
NOC_FILL, LANE_FILL = "#FFF4CC", "#F8FAFC"

READS_PER_REPLICA = 17104 / 12550   # FDTD-2D, threshold 6
STORES_PER_DROP = 50118 / 12550


def arrow(ax, a, b, color, style="-", lw=2.2, label=None, lpos=0.5,
          loff=(0, 0), fs=12, ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw, linestyle=style,
                                 shrinkA=0, shrinkB=0, zorder=4))
    if label:
        x = a[0] + (b[0] - a[0]) * lpos + loff[0]
        y = a[1] + (b[1] - a[1]) * lpos + loff[1]
        ax.text(x, y, label, color=color, fontsize=fs, ha=ha, va="center",
                fontweight="bold", zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    ax.set_xlim(-1.6, 20.2)
    ax.set_ylim(-0.6, 7.6)
    ax.axis("off")

    HOME_Y, OWN_Y = 5.4, 1.2          # lane centres
    LANE_H = 1.5
    # lanes and the NoC band between them
    for y, name in ((HOME_Y, "Home\n(partition 0)"),
                    (OWN_Y, "Owner\n(partition 1)")):
        ax.add_patch(Rectangle((0, y - LANE_H / 2), 20, LANE_H,
                               facecolor=LANE_FILL, edgecolor=GRID, lw=1.2,
                               zorder=1))
        ax.text(-0.25, y, name, ha="right", va="center", fontsize=13,
                color=INK, fontweight="bold")
    ax.add_patch(Rectangle((0, 2.35), 20, 1.9, facecolor=NOC_FILL,
                           edgecolor="none", zorder=0))
    ax.text(-0.25, 3.3, "NoC", ha="right", va="center", fontsize=13,
            color=MUTED, fontweight="bold")
    arrow(ax, (0, -0.35), (20, -0.35), MUTED, lw=1.2)
    ax.text(20, -0.05, "time (not to scale)", ha="right", va="bottom",
            fontsize=10.5, color=MUTED)

    # 1 fill (rides on the owner's reply) -> replica present at home
    t_fill, t_store, t_drop, t_ack = 0.8, 7.0, 8.6, 10.2
    arrow(ax, (t_fill, OWN_Y + LANE_H / 2), (t_fill, HOME_Y - LANE_H / 2),
          SAVE, label="fill rides on\nthe owner's reply", lpos=0.5,
          loff=(0.25, 0), fs=11, ha="left")
    ax.add_patch(Rectangle((t_fill, HOME_Y - 0.32), t_drop - t_fill, 0.64,
                           facecolor="#B4F0BE", edgecolor=SAVE, lw=1.5,
                           zorder=3))
    ax.text((t_fill + t_drop) / 2 + 0.6, HOME_Y + 0.55,
            "replica present", ha="center", va="bottom", fontsize=12,
            color=SAVE, fontweight="bold")
    # 2 local hits: the saving
    for x in (3.4, 4.9):
        ax.plot([x, x], [HOME_Y - 0.32, HOME_Y + 0.32], color=SAVE, lw=3,
                zorder=4)
    ax.text(4.6, HOME_Y - 0.5, f"{READS_PER_REPLICA:.2f} local reads "
            "on average", ha="center", va="top", fontsize=11.5, color=SAVE)

    # 3 store at the owner: held until the ack
    ax.plot([t_store], [OWN_Y], marker="v", ms=13, color=INK, zorder=5)
    ax.text(t_store - 0.35, OWN_Y, "store", ha="right", va="center",
            fontsize=12, color=INK, fontweight="bold")
    ax.add_patch(Rectangle((t_store, OWN_Y - 0.28), t_ack - t_store, 0.56,
                           facecolor="#FBD3C0", edgecolor=COST, lw=1.5,
                           zorder=3))
    ax.text((t_store + t_ack) / 2, OWN_Y - 0.45,
            f"stores held (~{STORES_PER_DROP:.0f} per drop)", ha="center",
            va="top", fontsize=11.5, color=COST, fontweight="bold")
    arrow(ax, (t_store, OWN_Y + 0.3), (t_drop, HOME_Y - 0.32), COST,
          label="drop", lpos=0.5, loff=(-0.3, 0), fs=12, ha="right")
    # 4 home drops the replica, acks
    ax.plot([t_drop], [HOME_Y], marker="X", ms=15, color=COST, zorder=6)
    arrow(ax, (t_drop, HOME_Y - 0.32), (t_ack, OWN_Y + 0.3), COST,
          label="ack", lpos=0.5, loff=(0.3, 0), fs=12, ha="left")

    # 5 cooldown: reads cross the NoC again
    ax.add_patch(Rectangle((t_drop, HOME_Y - 0.32), 20 - t_drop, 0.64,
                           facecolor="#EDEDED", edgecolor="#9C9C9C", lw=1.2,
                           hatch="///", zorder=2))
    ax.text(15.0, HOME_Y + 0.55, "cooldown, 100K cycles: no replica",
            ha="center", va="bottom", fontsize=12, color=MUTED,
            fontweight="bold")
    for x in (11.6, 17.9):
        arrow(ax, (x, HOME_Y - 0.32), (x + 0.5, OWN_Y + 0.3), COST,
              style="--", lw=1.6)
        arrow(ax, (x + 0.9, OWN_Y + 0.3), (x + 1.4, HOME_Y - 0.32), COST,
              style="--", lw=1.6)
    ax.text(15.35, 3.3, "home reads cross\nthe NoC again", ha="center",
            va="center", fontsize=12, color=COST, fontweight="bold",
            linespacing=1.3)

    # step numbers
    for x, y, n in ((t_fill, 7.05, "1"), (4.15, 7.05, "2"), (t_store, 7.05,
                    "3"), (t_ack - 0.8, 7.05, "4"), (15.0, 7.05, "5")):
        ax.text(x, y, n, ha="center", va="center", fontsize=12,
                color="white", fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.3", fc=INK, ec="none"))

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.normpath(os.path.join(here, "..", "replication"))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "replica_cost_timeline.svg")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
