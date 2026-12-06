#!/usr/bin/env python3
"""Coherence policy: Invalidate-on-Write vs Write-Update, same replication
settings otherwise.

Usage: gen_coherence_graphs.py <exp_root> <out_dir>
  <exp_root>/runs/<config>/<bench>/out.log          PolyBench/GPU
  <exp_root>/runs_rodinia/<config>/<bench>/out.log  Rodinia
Pairs (see <exp_root>/CONFIGS.md): threshold 4 = repl (invalidate) vs wu4
(write-update); threshold 6 = thr6 vs wu6. Every run of these configs and of
afm must be complete. Counters are cumulative: the last value is the total.

Charts (in <out_dir>/2_evaluation/coherence_policy/):
  speedup_threshold4.svg, speedup_threshold6.svg
      Speedup over AFM per benchmark, both policies. Benchmarks at 1.000
      under both are collapsed into one bar named in the note; geomeans
      include all benchmarks.
  write_cost.svg
      For benchmarks where some write had to wait for the replica at home
      (l2_replica_writes_parked > 0): writes held for a NoC round trip, and
      reads served by the replica, per policy and threshold.
"""
import csv
import math
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

BLUE, AQUA, RED, GRAY = "#257de0", "#00b894", "#ec4647", "#9c9c9c"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# threshold -> (invalidate config, write-update config, invalidate colour).
# Invalidate keeps its threshold's usual colour; write-update is red.
PAIRS = {4: ("repl", "wu4", BLUE), 6: ("thr6", "wu6", AQUA)}
POLYBENCH = ["2mm", "3mm", "gemm", "syrk", "syr2k", "2DConvolution",
             "3DConvolution", "fdtd2d"]
LABEL = {"2mm": "2MM", "3mm": "3MM", "gemm": "GEMM", "syrk": "SYRK",
         "syr2k": "SYR2K", "2DConvolution": "2DConv",
         "3DConvolution": "3DConv", "fdtd2d": "FDTD-2D"}
TAG = {"PolyBench": "PB", "Rodinia": "Rod"}
SUMS = ["l2_replications", "l2_replica_hits", "l2_replica_writes_parked",
        "l2_replica_updates"]
OUT = os.path.join("2_evaluation", "coherence_policy")


def final(log):
    v, cyc, done = {}, None, False
    pat = re.compile(r"^(%s)\.sum = (\d+)" % "|".join(SUMS))
    with open(log, errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                v[m.group(1)] = int(m.group(2))
            if line.startswith("gpu_tot_sim_cycle"):
                cyc = int(line.split("=")[1])
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done and cyc, f"incomplete run: {log}"
    return v, cyc


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, out, fname):
    os.makedirs(os.path.join(out, OUT), exist_ok=True)
    fig.savefig(os.path.join(out, OUT, f"{fname}.svg"), bbox_inches="tight")
    plt.close(fig)


def main(exp_root, out):
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    roots = {"PolyBench": os.path.join(exp_root, "runs"),
             "Rodinia": os.path.join(exp_root, "runs_rodinia")}
    keys = [("PolyBench", b) for b in POLYBENCH] + \
        [("Rodinia", b) for b in sorted(os.listdir(
            os.path.join(roots["Rodinia"], "afm")))]
    name = {k: f"{LABEL.get(k[1], k[1])} ({TAG[k[0]]})" for k in keys}
    cfgs = ["afm"] + [c for p in PAIRS.values() for c in p[:2]]
    d = {c: {k: final(os.path.join(roots[k[0]], c, k[1], "out.log"))
             for k in keys} for c in cfgs}
    sp = {c: {k: d["afm"][k][1] / d[c][k][1] for k in keys}
          for c in cfgs if c != "afm"}

    rows = []
    for t, (inv, wu, _) in PAIRS.items():
        for k in keys:
            row = dict(threshold=t, suite=k[0], bench=k[1],
                       afm_cycles=d["afm"][k][1])
            for pol, c in (("invalidate", inv), ("write_update", wu)):
                v, cyc = d[c][k]
                row.update({f"{pol}_config": c, f"{pol}_cycles": cyc,
                            f"{pol}_speedup": sp[c][k],
                            f"{pol}_replications": v["l2_replications"],
                            f"{pol}_replica_hits": v["l2_replica_hits"],
                            f"{pol}_writes_held":
                                v["l2_replica_writes_parked"],
                            f"{pol}_updates_or_invs":
                                v["l2_replica_updates"]})
            rows.append(row)
    with open(os.path.join(out, "data", "coherence_policy.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 1. Speedup over AFM per threshold: invalidate vs write-update.
    for t, (inv, wu, icol) in PAIRS.items():
        pol = [(inv, f"Invalidate-on-Write (threshold {t})", icol),
               (wu, f"Write-Update (threshold {t})", RED)]
        order = sorted(keys, key=lambda k: -sp[inv][k])
        flat = [k for k in order
                if all(round(sp[c][k], 3) == 1.0 for c, _, _ in pol)]
        shown = [k for k in order if k not in flat]
        entries = [(name[k], {c: sp[c][k] for c, _, _ in pol})
                   for k in shown]
        pos = sum(1 for _, v in entries if v[inv] > 1.0)
        if flat:
            entries.insert(pos, (f"{len(flat)} others\n(no change)",
                                 {c: 1.0 for c, _, _ in pol}))
        for g, lab in (("PolyBench", "PolyBench\ngeomean"),
                       ("Rodinia", "Rodinia\ngeomean"),
                       ("All", f"All {len(keys)}\ngeomean")):
            entries.append((lab, {c: gmean([sp[c][k] for k in keys
                                            if g == "All" or k[0] == g])
                                  for c, _, _ in pol}))
        ngeo = 3
        xs0 = list(range(len(entries) - ngeo))
        xs0 += [len(xs0) + 0.8 + i for i in range(ngeo)]
        fig, ax = plt.subplots(figsize=(13, 4.8))
        wdt = 0.4
        for j, (c, lab, col) in enumerate(pol):
            xs = [x + (j - 0.5) * wdt for x in xs0]
            vals = [e[1][c] for e in entries]
            ax.bar(xs, [v - 1 for v in vals], wdt * 0.92, bottom=1,
                   color=col, label=lab)
            for x, v in zip(xs, vals):
                below = v < 0.9995
                ax.text(x, v - 0.004 if below else max(v, 1) + 0.004,
                        f"{v:.3f}", ha="center",
                        va="top" if below else "bottom", fontsize=7.5,
                        color=TEXT1, rotation=90)
        ax.axhline(1, color=TEXT2, linewidth=1)
        ax.axvline(xs0[-ngeo] - 0.9, color=GRID, linewidth=1.2)
        ax.set_xticks(xs0)
        ax.set_xticklabels([e[0] for e in entries], rotation=30,
                           ha="right", color=TEXT1)
        allv = [v for e in entries for v in e[1].values()]
        ax.set_ylim(min(allv + [1]) - 0.045, max(allv + [1]) + 0.04)
        ax.set_ylabel("Speedup over AFM", color=TEXT2)
        ax.set_title(f"Write-Update never beats Invalidate-on-Write "
                     f"(threshold {t}, cooldown 100K)", loc="left",
                     color=TEXT1, fontsize=13, pad=24)
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
        note = "PB = PolyBench/GPU, Rod = Rodinia."
        if flat:
            note = ("No change (1.000 under both policies): " +
                    ", ".join(name[k] for k in flat) + ".  " + note)
        ax.text(0.0, -0.32, textwrap.fill(note, 150), transform=ax.transAxes,
                fontsize=8.5, color=TEXT2, ha="left", va="top")
        style(ax)
        save(fig, out, f"speedup_threshold{t}")

    # 2. Why write-update loses: small multiples, one column per benchmark
    #    where some write had to wait (own y scale each, so a large benchmark
    #    does not flatten the others). Row 1: writes held for a NoC round
    #    trip; row 2: reads served by the replica at home. Bars: invalidate
    #    and write-update at each threshold.
    wkeys = [k for k in keys
             if any(d[c][k][0]["l2_replica_writes_parked"] > 0
                    for p in PAIRS.values() for c in p[:2])]
    wkeys.sort(key=lambda k: -max(d[c][k][0]["l2_replica_writes_parked"]
                                  for p in PAIRS.values() for c in p[:2]))
    bars = []  # (threshold, policy label, config, colour)
    for t, (inv, wu, icol) in PAIRS.items():
        bars += [(t, f"Inv.\nT{t}", inv, icol), (t, f"WU\nT{t}", wu, RED)]
    rows_spec = [("l2_replica_writes_parked",
                  "Writes held for a\nNoC round trip"),
                 ("l2_replica_hits", "Reads served by\nthe replica at home")]
    fig, axes = plt.subplots(2, len(wkeys), figsize=(3.1 * len(wkeys), 5.6),
                             squeeze=False)
    for col, k in enumerate(wkeys):
        for row, (key, ylab) in enumerate(rows_spec):
            ax = axes[row][col]
            vals = [d[c][k][0][key] for _, _, c, _ in bars]
            ax.bar(range(len(bars)), vals, 0.7,
                   color=[b[3] for b in bars])
            top = max(vals + [1])
            for x, v in enumerate(vals):
                ax.text(x, v + top * 0.02, f"{v:,}", ha="center",
                        va="bottom", fontsize=7, color=TEXT1, rotation=90)
            ax.set_ylim(0, top * 1.35)
            ax.set_xticks(range(len(bars)))
            ax.set_xticklabels([b[1] for b in bars], fontsize=8,
                               color=TEXT1)
            ax.tick_params(axis="y", labelsize=8)
            if row == 0:
                ax.set_title(name[k], loc="left", color=TEXT1, fontsize=11)
            if col == 0:
                ax.set_ylabel(ylab, color=TEXT2, fontsize=9)
            style(ax)
            ax.yaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(
                    lambda v, _: (f"{v / 1000:.0f}K" if v >= 10000 else
                                  f"{v / 1000:.1f}K" if v >= 1000 else
                                  f"{v:.0f}")))
            if max(vals) == 0:
                ax.set_yticks([0])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in (BLUE, AQUA, RED)]
    fig.legend(handles, ["Invalidate-on-Write, threshold 4",
                         "Invalidate-on-Write, threshold 6",
                         "Write-Update (WU), same threshold"],
               frameon=False, fontsize=9, ncol=3, loc="upper left",
               bbox_to_anchor=(0.01, 0.94))
    fig.suptitle("Write-Update keeps replicas longer (more replica hits), "
                 "but makes far more writes wait for a round trip",
                 x=0.01, ha="left", color=TEXT1, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, out, "write_cost")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
