#!/usr/bin/env python3
"""Motivation graphs: under AFM, the home partition keeps reading lines that
migrated away, so each such read crosses the inter-partition NoC.

Usage: gen_motivation_graphs.py <exp_root> <out_dir>
Reads the AFM baseline runs (stock SM80_A100_AFM, replication off) of both
suites: <exp_root>/runs/afm/<bench>/out.log (PolyBench/GPU) and
<exp_root>/runs_rodinia/afm/<bench>/out.log (Rodinia). Counters come from
gpgpu_sim::print_l2_migration_stats() and print_l2_line_counter_stats(),
printed once per kernel (cumulative).
"""
import csv
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

KEYS = [
    "l2_migrations",
    "l2_migration_home_forwards",
    "l2_migration_owner_hits",
    "l2_migration_owner_nacks",
    "l2_line_counter_local_reads",
    "l2_line_counter_remote_reads",
]


def parse(log):
    """Return (list of per-kernel cumulative dicts, final cycle count)."""
    blocks, cur, cycles = [], {}, 0
    pat = re.compile(r"^(%s)\.sum = (\d+)" % "|".join(KEYS))
    with open(log) as f:
        for line in f:
            # Each kernel's stats dump starts with kernel_name; the line
            # counter stats print before the migration stats header.
            if line.startswith("kernel_name ="):
                if cur:
                    blocks.append(cur)
                cur = {}
            m = pat.match(line)
            if m:
                cur[m.group(1)] = int(m.group(2))
            if line.startswith("gpu_tot_sim_cycle"):
                cycles = int(line.split("=")[1])
    if cur:
        blocks.append(cur)
    for k in blocks:
        assert set(KEYS) <= set(k), f"incomplete stats block in {log}"
    return blocks, cycles


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# PolyBench kernels that use both partitions (see CONFIGS.md).
POLYBENCH = ["2mm", "3mm", "gemm", "syrk", "syr2k", "2DConvolution",
             "3DConvolution", "fdtd2d"]
LABEL = {"2mm": "2MM", "3mm": "3MM", "gemm": "GEMM", "syrk": "SYRK",
         "syr2k": "SYR2K", "2DConvolution": "2DConv",
         "3DConvolution": "3DConv", "fdtd2d": "FDTD-2D"}
TAG = {"PolyBench": "PB", "Rodinia": "Rod"}
# Not blue/orange: those mean threshold 4/8 in the other charts.
MIGRATED, REMOTE = GRAY, "#ec4647"


def save(fig, out, fname):
    os.makedirs(os.path.join(out, "1_motivation"), exist_ok=True)
    fig.savefig(os.path.join(out, "1_motivation", f"{fname}.svg"),
                bbox_inches="tight")
    plt.close(fig)


def main(exp_root, out):
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    roots = {"PolyBench": os.path.join(exp_root, "runs", "afm"),
             "Rodinia": os.path.join(exp_root, "runs_rodinia", "afm")}
    benches = {"PolyBench": POLYBENCH,
               "Rodinia": sorted(os.listdir(roots["Rodinia"]))}
    data, rows = {}, []
    for s, root in roots.items():
        for b in benches[s]:
            blocks, cycles = parse(os.path.join(root, b, "out.log"))
            assert blocks, f"no migration stats for {s} {b}"
            name = f"{LABEL.get(b, b)} ({TAG[s]})"
            data[name] = blocks
            last = blocks[-1]
            mig = last["l2_migrations"]
            fwd = last["l2_migration_home_forwards"]
            rows.append(dict(suite=s, bench=LABEL.get(b, b),
                             label=name, kernels=len(blocks), cycles=cycles,
                             migrations=mig, home_forwards=fwd,
                             owner_hits=last["l2_migration_owner_hits"],
                             owner_nacks=last["l2_migration_owner_nacks"],
                             local_reads=last["l2_line_counter_local_reads"],
                             remote_reads=last["l2_line_counter_remote_reads"],
                             fwd_per_line=(fwd / mig) if mig else 0.0))
    with open(os.path.join(out, "data", "motivation_stats.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 1. Lines migrated vs home reads forwarded to the owner (log scale),
    #    both suites, ordered by forwarded reads.
    rows.sort(key=lambda r: -r["home_forwards"])
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(12, 4.4))
    wdt = 0.38
    ax.bar([i - wdt / 2 - 0.01 for i in x],
           [max(r["migrations"], 0.8) for r in rows], wdt, color=MIGRATED,
           label="Lines migrated")
    ax.bar([i + wdt / 2 + 0.01 for i in x],
           [max(r["home_forwards"], 0.8) for r in rows], wdt, color=REMOTE,
           label="Home reads sent across the NoC to the owner")
    ax.set_yscale("log")
    ax.set_ylim(0.8, max(r["home_forwards"] for r in rows) * 4)
    for i, r in enumerate(rows):
        for dx, v in ((-wdt / 2, r["migrations"]),
                      (wdt / 2, r["home_forwards"])):
            ax.text(i + dx, max(v, 0.8) * 1.15, f"{v:,}", ha="center",
                    va="bottom", fontsize=7, color=TEXT2, rotation=90)
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["label"] for r in rows], rotation=30, ha="right",
                       color=TEXT1)
    ax.set_ylabel("Count (log scale)", color=TEXT2)
    ax.set_title("After AFM migrates a line, home keeps reading it remotely",
                 loc="left", color=TEXT1, fontsize=13, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    ax.text(0.0, -0.34, "PB = PolyBench/GPU, Rod = Rodinia. AFM baseline.",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, ha="left",
            va="top")
    style(ax)
    save(fig, out, "migrations_vs_remote_reads")

    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
