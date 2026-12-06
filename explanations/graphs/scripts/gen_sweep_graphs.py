#!/usr/bin/env python3
"""Replication threshold sensitivity: speedup over AFM vs threshold.

Usage: gen_sweep_graphs.py <exp_root> <out_dir>
  <exp_root>/runs/<config>/<bench>/out.log for config in afm and the
  threshold configs below (see <exp_root>/CONFIGS.md). Every config is
  invalidate-on-write, cooldown 100K, window 10K.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# Threshold -> config name. Threshold 4 is the default (config "repl").
THRESHOLDS = [(2, "thr2"), (4, "repl"), (6, "thr6"), (8, "thr8"), (16, "thr16")]
# Benchmark colours (not blue/orange/aqua: those mean thresholds 4/8/6).
BENCH = [("gemm", "GEMM", "#6a4ce2"), ("2mm", "2MM", "#008a17")]
COUNTERS = ["l2_replica_hits", "l2_migration_owner_nacks"]


def final(log):
    vals, cyc, done = {}, None, False
    with open(log) as f:
        for line in f:
            for k in COUNTERS:
                if line.startswith(k + ".sum = "):
                    vals[k] = int(line.split("=")[1])
            if line.startswith("gpu_tot_sim_cycle"):
                cyc = int(line.split("=")[1])
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done and cyc, f"incomplete run: {log}"
    return vals, cyc


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(exp_root, out):
    runs = os.path.join(exp_root, "runs")
    os.makedirs(os.path.join(out, "3_sensitivity"), exist_ok=True)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    rows = []
    for b, _, _ in BENCH:
        _, ac = final(os.path.join(runs, "afm", b, "out.log"))
        for t, cfg in THRESHOLDS:
            v, c = final(os.path.join(runs, cfg, b, "out.log"))
            rows.append(dict(bench=b, threshold=t, config=cfg, cycles=c,
                             speedup=ac / c, **v))
    with open(os.path.join(out, "data", "threshold_sweep.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    xs = [t for t, _ in THRESHOLDS]
    panels = [("speedup", "Speedup over AFM", lambda v: v),
              ("l2_replica_hits", "Reads served by replica (K)",
               lambda v: v / 1000),
              ("l2_migration_owner_nacks", "Owner NACKs (K)",
               lambda v: v / 1000)]
    for ax, (key, ylabel, f) in zip(axes, panels):
        for b, lab, col in BENCH:
            ys = [f(r[key]) for r in rows if r["bench"] == b]
            ax.plot(xs, ys, color=col, linewidth=2, marker="o",
                    markersize=7, markeredgecolor="white", label=lab)
        if key == "speedup":
            ax.axhline(1, color=TEXT2, linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlim(1.6, 20)
        ax.set_xlabel("Replication threshold (forwarded reads)",
                      color=TEXT2)
        ax.set_title(ylabel, loc="left", color=TEXT1, fontsize=11)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, ncol=2, loc="upper right",
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Threshold trades replica hits against owner NACKs "
                 "(default 4)", x=0.01,
                 ha="left", color=TEXT1, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "3_sensitivity", "threshold_sweep.svg"),
                bbox_inches="tight")
    plt.close(fig)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
