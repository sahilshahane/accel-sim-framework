#!/usr/bin/env python3
"""Result graphs: one replication configuration vs AFM.

Usage: gen_results_graphs.py <exp_root> <configs> <out_dir>
  <configs>: comma-separated configuration names from <exp_root>/CONFIGS.md,
  e.g. repl,thr8; each gets its own bar (and its own NoC-reads chart).
  <exp_root>/runs/{afm,<config>}/<bench>/out.log          PolyBench/GPU
  <exp_root>/runs_rodinia/{afm,<config>}/<bench>/out.log  Rodinia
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

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# PolyBench kernels that use both partitions (the others launch 2-16 thread
# blocks, all on partition 0, and were not simulated to completion).
POLYBENCH = ["2mm", "3mm", "gemm", "syrk", "syr2k", "2DConvolution",
             "3DConvolution", "fdtd2d"]
LABEL = {"2mm": "2MM", "3mm": "3MM", "gemm": "GEMM", "syrk": "SYRK",
         "syr2k": "SYR2K", "2DConvolution": "2DConv",
         "3DConvolution": "3DConv", "fdtd2d": "FDTD-2D"}
KEYS = ["l2_migrations", "l2_migration_home_forwards", "l2_replica_hits",
        "l2_replications"]


def final(log):
    vals, cyc, done = {}, None, False
    pat = re.compile(r"^(%s)\.sum = (\d+)" % "|".join(KEYS))
    with open(log) as f:
        for line in f:
            m = pat.match(line)
            if m:
                vals[m.group(1)] = int(m.group(2))
            if line.startswith("gpu_tot_sim_cycle"):
                cyc = int(line.split("=")[1])
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done and cyc, f"incomplete run: {log}"
    assert set(KEYS) <= set(vals), f"missing counters: {log}"
    return vals, cyc


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# Chart name -> (section folder under <out_dir>, file name).
PLACE = {
    "res_fwd_per_line_all": ("1_motivation", "remote_reads_per_line_all"),
    "res_speedup_over_afm": ("2_evaluation/compare_thresholds", "speedup_over_afm"),
}


def save(fig, out, name):
    sub, fname = PLACE[name]
    os.makedirs(os.path.join(out, sub), exist_ok=True)
    fig.savefig(os.path.join(out, sub, f"{fname}.svg"), bbox_inches="tight")
    plt.close(fig)


AQUA, VIOLET, GREEN = "#00b894", "#6a4ce2", "#008a17"
# Colour and legend text per configuration, fixed across all charts.
CONFIG_STYLE = {"afm": ("AFM", GRAY), "repl": ("Threshold 4", BLUE),
                "thr6": ("Threshold 6", "#00b894"),
                "thr8": ("Threshold 8", ORANGE)}
# Suite colours (aqua is threshold 6 in the other charts).
SUITE_COLOR = {"PolyBench": VIOLET, "Rodinia": "#e24d8b"}
# Folder per configuration for its single-configuration charts.
FILE_TAG = {"repl": "threshold4", "thr6": "threshold6", "thr8": "threshold8"}


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def bar_labels(ax, xs, vals, fontsize=7):
    """Speedup values above gains, below slowdowns."""
    for x, v in zip(xs, vals):
        below = v < 0.9995
        ax.text(x, v - 0.003 if below else max(v, 1) + 0.003, f"{v:.3f}",
                ha="center", va="top" if below else "bottom",
                fontsize=fontsize, color=TEXT1, rotation=90)


def main(exp_root, configs, out):
    """configs: comma-separated replication configs, e.g. "repl,thr8"."""
    configs = configs.split(",")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    roots = {"PolyBench": os.path.join(exp_root, "runs"),
             "Rodinia": os.path.join(exp_root, "runs_rodinia")}
    benches = {"PolyBench": POLYBENCH,
               "Rodinia": sorted(os.listdir(os.path.join(roots["Rodinia"],
                                                         "afm")))}
    label = lambda suite, b: LABEL[b] if suite == "PolyBench" else b
    # data[suite][bench][config] = (counters, cycles)
    data = {s: {b: {c: final(os.path.join(roots[s], c, b, "out.log"))
                    for c in ["afm"] + configs}
                for b in benches[s]} for s in roots}

    rows = []
    for s in roots:
        for b in benches[s]:
            av, ac = data[s][b]["afm"]
            m, f = av["l2_migrations"], av["l2_migration_home_forwards"]
            for c in configs:
                rv, rc = data[s][b][c]
                rows.append(dict(
                    suite=s, bench=label(s, b), config=c, afm_cycles=ac,
                    cycles=rc, speedup=ac / rc, migrations_afm=m,
                    home_forwards_afm=f,
                    home_forwards=rv["l2_migration_home_forwards"],
                    replications=rv["l2_replications"],
                    replica_hits=rv["l2_replica_hits"],
                    fwd_per_line_afm=f / m if m else 0.0))
    with open(os.path.join(out, "data", "results_stats.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sp = {(r["suite"], r["bench"], r["config"]): r["speedup"] for r in rows}

    # 1. Remote reads per migrated line under AFM (configuration-free).
    afm_rows = [r for r in rows if r["config"] == configs[0]]
    srt = sorted(afm_rows, key=lambda r: -r["fwd_per_line_afm"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(range(len(srt)), [r["fwd_per_line_afm"] for r in srt], 0.62,
           color=[SUITE_COLOR[r["suite"]] for r in srt])
    for i, r in enumerate(srt):
        v = r["fwd_per_line_afm"]
        ax.text(i, v, f"{v:.0f}" if v >= 1 or v == 0 else "<1", ha="center",
                va="bottom", fontsize=9, color=TEXT1)
    ax.set_xticks(range(len(srt)))
    ax.set_xticklabels([r["bench"] for r in srt], rotation=30, ha="right",
                       color=TEXT1)
    ax.set_ylabel("Remote reads per migrated line", color=TEXT2)
    ax.set_title("Under AFM, home keeps reading migrated lines across the "
                 "NoC", loc="left", color=TEXT1, fontsize=13)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SUITE_COLOR[s])
                       for s in ("PolyBench", "Rodinia")],
              labels=["PolyBench/GPU", "Rodinia"], frameon=False,
              fontsize=9, loc="upper right")
    style(ax)
    save(fig, out, "res_fwd_per_line_all")

    # 2. Speedup over AFM, one chart: benchmarks sorted by the first
    #    config's speedup, one bar per config. Benchmarks at 1.000 (rounded)
    #    under every config share one "no change" entry, named in a note;
    #    geomeans (over all benchmarks) at the end. Drawn once with all
    #    configs and once per config.
    def speedup_chart(configs, name):
        n = len(configs)
        wdt = 0.8 / n
        tag = {"PolyBench": "PB", "Rodinia": "Rod"}
        keys = sorted({(r["suite"], r["bench"]) for r in rows},
                      key=lambda k: -sp[(k[0], k[1], configs[0])])
        flat = [k for k in keys
                if all(round(sp[(k[0], k[1], c)], 3) == 1.0 for c in configs)]
        shown = [k for k in keys if k not in flat]
        entries = [(f"{b} ({tag[su]})", {c: sp[(su, b, c)] for c in configs})
                   for su, b in shown]
        # The "no change" entry goes where 1.000 falls in the sorted order.
        pos = sum(1 for _, v in entries if v[configs[0]] > 1.0)
        if flat:
            entries.insert(pos, (f"{len(flat)} others\n(no change)",
                                 {c: 1.0 for c in configs}))
        gnames = [("PolyBench", "PolyBench\ngeomean"),
                  ("Rodinia", "Rodinia\ngeomean"), ("All", f"All {len(keys)}\ngeomean")]
        for g, lab in gnames:
            entries.append((lab, {c: gmean([v for k, v in sp.items()
                                             if k[2] == c and
                                             (g == "All" or k[0] == g)])
                                  for c in configs}))
        ngeo = len(gnames)
        xs0 = list(range(len(entries) - ngeo))
        xs0 += [len(xs0) + 0.8 + i for i in range(ngeo)]  # gap before geomeans
        fig, ax = plt.subplots(figsize=(13, 4.8))
        for k, c in enumerate(configs):
            lab, col = CONFIG_STYLE[c]
            xs = [x + (k - (n - 1) / 2) * wdt for x in xs0]
            vals = [e[1][c] for e in entries]
            ax.bar(xs, [v - 1 for v in vals], wdt * 0.92, bottom=1, color=col,
                   label=lab)
            bar_labels(ax, xs, vals, fontsize=7.5)
        ax.axhline(1, color=TEXT2, linewidth=1)
        ax.axvline(xs0[-ngeo] - 0.9, color=GRID, linewidth=1.2)
        ax.set_xticks(xs0)
        ax.set_xticklabels([e[0] for e in entries], rotation=30, ha="right",
                           color=TEXT1)
        allv = [v for e in entries for v in e[1].values()]
        ax.set_ylim(min(allv + [1]) - 0.03, max(allv + [1]) + 0.035)
        ax.set_ylabel("Speedup over AFM", color=TEXT2)
        which = (f"{CONFIG_STYLE[configs[0]][0].lower()}, " if n == 1 else "")
        ax.set_title(f"Replication speedup over AFM ({which}"
                     "invalidate-on-write, cooldown 100K)", loc="left",
                     color=TEXT1, fontsize=13, pad=24)
        ax.legend(frameon=False, fontsize=9, ncol=n, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
        if flat:
            note = ("No change (1.000" +
                    (" under every configuration" if n > 1 else "") + "): " +
                    ", ".join(f"{b} ({tag[su]})" for su, b in flat) +
                    ".  PB = PolyBench/GPU, Rod = Rodinia.")
            ax.text(0.0, -0.32, textwrap.fill(note, 150),
                    transform=ax.transAxes, fontsize=8.5, color=TEXT2,
                    ha="left", va="top")
        style(ax)
        save(fig, out, name)

    speedup_chart(configs, "res_speedup_over_afm")
    for c in configs:
        PLACE[f"res_speedup_{c}"] = (
            f"2_evaluation/{FILE_TAG.get(c, c)}", "speedup_over_afm")
        speedup_chart([c], f"res_speedup_{c}")

    # 3. NoC reads, one chart per config: home reads across the NoC under
    #    AFM and under the config, and home reads served by a local replica
    #    (PolyBench kernels with more than 1000 forwarded reads).
    sel = [b for b in POLYBENCH
           if data["PolyBench"][b]["afm"][0]["l2_migration_home_forwards"]
           > 1000]
    sel.sort(key=lambda b: -data["PolyBench"][b]["afm"][0]
             ["l2_migration_home_forwards"])
    for c in configs:
        lab, col = CONFIG_STYLE[c]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        w3 = 0.27
        for i, b in enumerate(sel):
            va = data["PolyBench"][b]["afm"][0]["l2_migration_home_forwards"]
            rv = data["PolyBench"][b][c][0]
            vr, vh = rv["l2_migration_home_forwards"], rv["l2_replica_hits"]
            for dx, v, cc in ((-w3 - 0.02, va, GRAY), (0, vr, col),
                              (w3 + 0.02, vh, GREEN)):
                ax.bar(i + dx, v / 1000, w3, color=cc)
                ax.text(i + dx, v / 1000, f"{v / 1000:.0f}K", ha="center",
                        va="bottom", fontsize=8, color=TEXT1)
            ax.text(i, -0.12, f"{(vr - va) / va * 100:+.0f}% NoC reads",
                    transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=9, color=TEXT2)
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([LABEL[b] for b in sel], color=TEXT1)
        ax.set_ylabel("Reads (thousands)", color=TEXT2)
        ax.set_title(f"Replication turns remote reads into local replica "
                     f"hits ({lab.lower()})", loc="left", color=TEXT1,
                     fontsize=13, pad=24)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cc)
                           for cc in (GRAY, col, GREEN)],
                  labels=["Home reads across the NoC (AFM)",
                          f"Home reads across the NoC ({lab.lower()})",
                          "Home reads served by local replica"],
                  frameon=False, fontsize=9, ncol=3, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
        style(ax)
        PLACE[f"res_noc_reads_{c}"] = (f"2_evaluation/{FILE_TAG.get(c, c)}",
                                       "noc_reads_breakdown")
        save(fig, out, f"res_noc_reads_{c}")

    for c in configs:
        print(c, "geomean all", round(gmean([v for k, v in sp.items()
                                              if k[2] == c]), 4))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
