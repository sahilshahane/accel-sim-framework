#!/usr/bin/env python3
"""Motivation: how much sharing is left after AFM migration, and why a
read-only replica at home is safe.

Usage: gen_motivation_sharing.py <exp_root> <out_dir>
  <exp_root>/runs/<config>/<bench>/out.log          PolyBench/GPU
  <exp_root>/runs_rodinia/<config>/<bench>/out.log  Rodinia
Uses config afm (AFM baseline) for charts 1-2 and the replication configs
in REPL_CONFIGS (thresholds 4 and 8, see <exp_root>/CONFIGS.md) for chart 3. Counters are
cumulative, so the last printed value is the run total.

1. remote_read_share: l2_migration_home_forwards / (GLOBAL_ACC_R
   TOTAL_ACCESS + l2_migration_owner_nacks) (share of all L2 reads that are
   home reads of a migrated line, sent across the NoC to the owner; a read
   the owner nacks accesses no L2, so it is added to the denominator).
2. home_reads_vs_writes: home reads vs home stores to migrated lines
   (l2_migration_home_forwards vs l2_migration_home_write_forwards), for
   benchmarks with at least 100 such accesses.
3. lines_worth_replicating: l2_replications / l2_migrations under each
   replication config, i.e. migrated lines that home re-read at least
   <threshold> times within 10K cycles (one bar per threshold).
   Benchmarks where a line can be replicated more than once (ratio > 1,
   e.g. streamcluster: replicated, dropped, replicated again) are left out
   and named in a note, since the ratio no longer counts distinct lines.
"""
import csv
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
AQUA, VIOLET, RED = "#00b894", "#6a4ce2", "#ec4647"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# Suite colours (aqua is threshold 6 in the other charts).
SUITE_COLOR = {"PolyBench": VIOLET, "Rodinia": "#e24d8b"}
# PolyBench kernels that use both partitions (see CONFIGS.md).
POLYBENCH = ["2mm", "3mm", "gemm", "syrk", "syr2k", "2DConvolution",
             "3DConvolution", "fdtd2d"]
LABEL = {"2mm": "2MM", "3mm": "3MM", "gemm": "GEMM", "syrk": "SYRK",
         "syr2k": "SYR2K", "2DConvolution": "2DConv",
         "3DConvolution": "3DConv", "fdtd2d": "FDTD-2D"}
# Replication configs for chart 3: (config, threshold, colour), matching the
# colours of the performance and memory charts.
REPL_CONFIGS = [("repl", 4, BLUE), ("thr6", 6, AQUA), ("thr8", 8, ORANGE)]
TAG = {"PolyBench": "PB", "Rodinia": "Rod"}
SUMS = ["l2_migrations", "l2_migration_home_forwards",
        "l2_migration_home_write_forwards", "l2_replications",
        "l2_migration_owner_nacks"]


def final(log):
    v, done = {}, False
    pat = re.compile(r"^(%s)\.sum = (\d+)" % "|".join(SUMS))
    acc = re.compile(r"^\s*L2_cache_stats_breakdown\[GLOBAL_ACC_R\]"
                     r"\[TOTAL_ACCESS\] = (\d+)")
    with open(log, errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                v[m.group(1)] = int(m.group(2))
                continue
            m = acc.match(line)
            if m:
                v["l2_accesses"] = int(m.group(1))
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done, f"incomplete run: {log}"
    assert set(SUMS) <= set(v) and v.get("l2_accesses"), \
        f"missing counters: {log}"
    # Every SM read once: nacked reads access no L2.
    v["reads"] = v["l2_accesses"] + v["l2_migration_owner_nacks"]
    return v


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, fname):
    os.makedirs(os.path.join(out, "1_motivation"), exist_ok=True)
    fig.savefig(os.path.join(out, "1_motivation", f"{fname}.svg"),
                bbox_inches="tight")
    plt.close(fig)


def suite_legend(ax, loc):
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SUITE_COLOR[s])
                       for s in ("PolyBench", "Rodinia")],
              labels=["PolyBench/GPU", "Rodinia"], frameon=False,
              fontsize=9, loc=loc)


def main(exp_root, out):
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    roots = {"PolyBench": os.path.join(exp_root, "runs"),
             "Rodinia": os.path.join(exp_root, "runs_rodinia")}
    benches = {"PolyBench": POLYBENCH,
               "Rodinia": sorted(os.listdir(os.path.join(roots["Rodinia"],
                                                         "afm")))}
    rows = []
    for s, root in roots.items():
        for b in benches[s]:
            a = final(os.path.join(root, "afm", b, "out.log"))
            rep = {c: final(os.path.join(root, c, b, "out.log"))
                   for c, _, _ in REPL_CONFIGS}
            frac = {f"replicated_fraction_thr{t}":
                    (rep[c]["l2_replications"] / rep[c]["l2_migrations"]
                     if rep[c]["l2_migrations"] else 0.0)
                    for c, t, _ in REPL_CONFIGS}
            rows.append(dict(
                suite=s, bench=LABEL.get(b, b), l2_reads_afm=a["reads"],
                home_read_fwd_afm=a["l2_migration_home_forwards"],
                home_write_fwd_afm=a["l2_migration_home_write_forwards"],
                remote_read_share=a["l2_migration_home_forwards"] /
                a["reads"],
                **frac))
    with open(os.path.join(out, "data", "motivation_sharing.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 1. Share of all L2 reads that are remote reads of migrated lines.
    srt = sorted(rows, key=lambda r: -r["remote_read_share"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    vals = [r["remote_read_share"] * 100 for r in srt]
    ax.bar(range(len(srt)), vals, 0.62,
           color=[SUITE_COLOR[r["suite"]] for r in srt])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, f"{v:.1f}%" if v >= 0.1 else "0%", ha="center",
                va="bottom", fontsize=8.5, color=TEXT1)
    ax.set_xticks(range(len(srt)))
    ax.set_xticklabels([r["bench"] for r in srt], rotation=30, ha="right",
                       color=TEXT1)
    ax.set_ylabel("Share of all L2 reads (%)", color=TEXT2)
    ax.set_title("Under AFM, up to 42% of all L2 reads still cross the NoC "
                 "to a migrated line", loc="left", color=TEXT1, fontsize=13)
    suite_legend(ax, "upper right")
    style(ax)
    save(fig, out, "remote_read_share")

    # 2. Home accesses to migrated lines: reads vs writes (100% stacked).
    sel = [r for r in rows
           if r["home_read_fwd_afm"] + r["home_write_fwd_afm"] >= 100]
    sel.sort(key=lambda r: -(r["home_read_fwd_afm"] /
                             (r["home_read_fwd_afm"] +
                              r["home_write_fwd_afm"])))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(sel) + 1.6))
    for i, r in enumerate(sel):
        rd, wr = r["home_read_fwd_afm"], r["home_write_fwd_afm"]
        pr = rd / (rd + wr) * 100
        ax.barh(i, pr, 0.6, color=BLUE)
        ax.barh(i, 100 - pr, 0.6, left=pr, color=RED)
        ax.text(101, i, f"{rd:,} reads / {wr:,} writes", va="center",
                fontsize=8.5, color=TEXT2)
    ax.set_yticks(range(len(sel)))
    ax.set_yticklabels([r["bench"] for r in sel], color=TEXT1)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Home partition's accesses to migrated lines (%)",
                  color=TEXT2)
    ax.set_title("Home only reads the lines it lost: a read-only replica is "
                 "safe", loc="left", color=TEXT1, fontsize=13, pad=24)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c)
                       for c in (BLUE, RED)],
              labels=["Reads", "Writes"], frameon=False, fontsize=9,
              ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0),
              borderaxespad=0.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    save(fig, out, "home_reads_vs_writes")

    # 3. Share of migrated lines that home re-reads enough to replicate,
    #    one bar per threshold.
    keys = [f"replicated_fraction_thr{t}" for _, t, _ in REPL_CONFIGS]
    cand = [r for r in rows if r["home_read_fwd_afm"] >= 1000]
    over = [r for r in cand if any(r[k] > 1 for k in keys)]
    sel = sorted([r for r in cand if r not in over],
                 key=lambda r: -r[keys[0]])
    n = len(REPL_CONFIGS)
    wdt = 0.8 / n
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (c, t, col) in enumerate(REPL_CONFIGS):
        xs = [i + (k - (n - 1) / 2) * wdt for i in range(len(sel))]
        vals = [r[keys[k]] * 100 for r in sel]
        ax.bar(xs, vals, wdt * 0.92, color=col,
               label=f"Re-read at least {t} times (threshold {t})")
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=8.5, color=TEXT1)
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels([f"{r['bench']} ({TAG[r['suite']]})" for r in sel],
                       rotation=20, ha="right", color=TEXT1)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Migrated lines (%)", color=TEXT2)
    ax.set_title("Many migrated lines stay shared: home keeps re-reading "
                 "them", loc="left", color=TEXT1, fontsize=13, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=n, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    note = ("Share of migrated lines that home re-read at least N times "
            "within 10K cycles after migration (replication threshold N). "
            "PB = PolyBench/GPU, Rod = Rodinia.")
    if over:
        note += (" Not shown: " + ", ".join(r["bench"] for r in over) +
                 " (lines replicated more than once, ratio > 100%).")
    ax.text(0.0, -0.22, textwrap.fill(note, 120), transform=ax.transAxes,
            fontsize=8.5, color=TEXT2, ha="left", va="top")
    style(ax)
    save(fig, out, "lines_worth_replicating")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
