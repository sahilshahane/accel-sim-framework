#!/usr/bin/env python3
"""Result graphs: one replication configuration vs AFM.

Usage: gen_results_graphs.py <exp_root> <configs> <out_dir>
  <configs>: comma-separated configuration names from <exp_root>/CONFIGS.md,
  e.g. repl,thr8; each gets its own bar (and its own NoC-reads chart).
  <exp_root>/{runs,runs_rodinia,runs_extra}/{afm,<config>}/<bench>/out.log
  (every suite in suites.py)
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

import suites

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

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
    present = suites.suite_list(exp_root)
    benches = {s: suites.benchmarks(exp_root, s) for s in present}
    # data[suite][bench][config] = (counters, cycles)
    data = {s: {b: {c: final(os.path.join(suites.root(exp_root, s), c, b,
                                          "out.log"))
                    for c in ["afm"] + configs}
                for b in benches[s]} for s in present}

    rows = []
    for s in present:
        for b in benches[s]:
            av, ac = data[s][b]["afm"]
            m, f = av["l2_migrations"], av["l2_migration_home_forwards"]
            for c in configs:
                rv, rc = data[s][b][c]
                rows.append(dict(
                    suite=s, bench=suites.label(b), name=suites.name(s, b),
                    config=c, afm_cycles=ac,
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
    sp = {(r["suite"], r["name"], r["config"]): r["speedup"] for r in rows}

    # 1. Remote reads per migrated line under AFM (configuration-free).
    afm_rows = [r for r in rows if r["config"] == configs[0]]
    srt = sorted(afm_rows, key=lambda r: -r["fwd_per_line_afm"])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.bar(range(len(srt)), [r["fwd_per_line_afm"] for r in srt], 0.62,
           color=[suites.color(r["suite"]) for r in srt])
    for i, r in enumerate(srt):
        v = r["fwd_per_line_afm"]
        ax.text(i, v, f"{v:.0f}" if v >= 1 or v == 0 else "<1", ha="center",
                va="bottom", fontsize=9, color=TEXT1)
    ax.set_xticks(range(len(srt)))
    ax.set_xticklabels([r["name"] for r in srt], rotation=30, ha="right",
                       color=TEXT1)
    ax.set_ylabel("Remote reads per migrated line", color=TEXT2)
    ax.set_title("Under AFM, home keeps reading migrated lines across the "
                 "NoC", loc="left", color=TEXT1, fontsize=13)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=suites.color(s))
                       for s in present],
              labels=[suites.legend_text(s) for s in present], frameon=False,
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
        keys = sorted({(r["suite"], r["name"]) for r in rows},
                      key=lambda k: (-sp[(k[0], k[1], configs[0])], k))
        flat = [k for k in keys
                if all(round(sp[(k[0], k[1], c)], 3) == 1.0 for c in configs)]
        shown = [k for k in keys if k not in flat]
        entries = [(nm, {c: sp[(su, nm, c)] for c in configs})
                   for su, nm in shown]
        # The "no change" entry goes where 1.000 falls in the sorted order.
        pos = sum(1 for _, v in entries if v[configs[0]] > 1.0)
        if flat:
            entries.insert(pos, (f"{len(flat)} others (no change)",
                                 {c: 1.0 for c in configs}))
        gnames = [(su, {"PolyBench": "PolyBench", "Rodinia": "Rodinia",
                        "Other": "Other suites"}[su] + " geomean")
                  for su in present]
        gnames.append(("All", f"All {len(keys)} geomean"))
        for g, lab in gnames:
            entries.append((lab, {c: gmean([v for k, v in sp.items()
                                             if k[2] == c and
                                             (g == "All" or k[0] == g)])
                                  for c in configs}))
        ngeo = len(gnames)
        xs0 = list(range(len(entries) - ngeo))
        xs0 += [len(xs0) + 0.8 + i for i in range(ngeo)]  # gap before geomeans
        fig, ax = plt.subplots(figsize=(15, 4.8))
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
        ax.set_xticklabels([e[0] for e in entries], rotation=40, ha="right",
                           rotation_mode="anchor", color=TEXT1)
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
                    ", ".join(nm for su, nm in flat) + ".  " +
                    suites.TAG_NOTE)
            ax.text(0.0, -0.42, textwrap.fill(note, 170),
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
    #    (benchmarks of every suite with more than 1000 forwarded reads; log
    #    scale, since they span three orders of magnitude).
    sel = [(s, b) for s in present for b in benches[s]
           if data[s][b]["afm"][0]["l2_migration_home_forwards"] > 1000]
    sel.sort(key=lambda k: -data[k[0]][k[1]]["afm"][0]
             ["l2_migration_home_forwards"])
    for c in configs:
        lab, col = CONFIG_STYLE[c]
        fig, ax = plt.subplots(figsize=(15, 4.6))
        w3 = 0.27
        for i, (s, b) in enumerate(sel):
            va = data[s][b]["afm"][0]["l2_migration_home_forwards"]
            rv = data[s][b][c][0]
            vr, vh = rv["l2_migration_home_forwards"], rv["l2_replica_hits"]
            for dx, v, cc in ((-w3 - 0.02, va, GRAY), (0, vr, col),
                              (w3 + 0.02, vh, GREEN)):
                if v == 0:  # nothing to draw on a log scale
                    continue
                ax.bar(i + dx, max(v, 1) / 1000, w3, color=cc)
                ax.text(i + dx, max(v, 1) / 1000 * 1.08,
                        f"{v / 1000:.0f}K" if v >= 1000 else f"{v}",
                        ha="center", va="bottom", fontsize=7, color=TEXT1,
                        rotation=90)
            ax.text(i, -0.30, f"{(vr - va) / va * 100:+.0f}%",
                    transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=8.5, color=TEXT2)
        ax.set_yscale("log")
        ax.set_ylim(0.5, max(data[s][b]["afm"][0]
                             ["l2_migration_home_forwards"]
                             for s, b in sel) / 1000 * 8)
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([suites.name(s, b) for s, b in sel], color=TEXT1,
                           rotation=30, ha="right")
        ax.set_ylabel("Reads (thousands, log scale)", color=TEXT2)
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
        ax.text(0.0, -0.36, "Bottom row: change in home reads across the NoC "
                "(threshold vs AFM).  " + suites.TAG_NOTE,
                transform=ax.transAxes, fontsize=8.5, color=TEXT2,
                ha="left", va="top")
        style(ax)
        PLACE[f"res_noc_reads_{c}"] = (f"2_evaluation/{FILE_TAG.get(c, c)}",
                                       "noc_reads_breakdown")
        save(fig, out, f"res_noc_reads_{c}")

    # 4. The same counters as one bar per benchmark on a linear scale, in
    #    percent of AFM's home reads across the NoC (100% = AFM): the part
    #    that still crosses the NoC and the part the local replica now
    #    serves. Benchmarks that never replicate (no replica made) are left
    #    out and named in the note.
    for c in configs:
        lab, col = CONFIG_STYLE[c]
        rows, idle = [], []
        for s, b in sel:
            va = data[s][b]["afm"][0]["l2_migration_home_forwards"]
            rv = data[s][b][c][0]
            if rv["l2_replications"] == 0:
                idle.append(suites.name(s, b))
                continue
            rows.append((suites.name(s, b),
                         rv["l2_migration_home_forwards"] / va * 100,
                         rv["l2_replica_hits"] / va * 100))
        assert rows
        rows.sort(key=lambda r: r[1])  # biggest drop first
        fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.6))
        y = list(range(len(rows)))[::-1]
        for yi, (name, still, hits) in zip(y, rows):
            ax.barh(yi, still, 0.62, color=col, edgecolor="white",
                    linewidth=1.5)
            ax.barh(yi, hits, 0.62, left=still, color=GREEN,
                    edgecolor="white", linewidth=1.5)
            ax.text(max(still + hits, 100) + 2, yi,
                    f"{still - 100:+.0f}% NoC reads".replace("-", "\u2212"),
                    va="center",
                    ha="left", fontsize=10, color=TEXT1)
        # AFM line stops below its label
        ax.plot([100, 100], [-0.6, len(rows) - 0.55], color=TEXT1,
                linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(100, len(rows) - 0.5, "Before replication (AFM) = 100%",
                ha="center",
                va="bottom", fontsize=10, color=TEXT1)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], color=TEXT1, fontsize=10.5)
        top = max(max(r[1] + r[2], 100) for r in rows)
        ax.set_xlim(0, top + 30)
        ax.set_ylim(-0.6, len(rows) + 0.1)
        ax.set_xticks(range(0, int(top) + 1, 20))
        ax.set_xticklabels([f"{v}%" for v in range(0, int(top) + 1, 20)])
        ax.set_xlabel("Home reads of migrated lines, as % of the reads that "
                      "crossed the NoC under AFM", color=TEXT2)
        ax.set_title("With replication, most reads that crossed the NoC "
                     f"under AFM hit the local replica ({lab.lower()})",
                     loc="left", color=TEXT1, fontsize=13, pad=26)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cc)
                           for cc in (col, GREEN)],
                  labels=["After replication: reads that still cross the "
                          "NoC",
                          "After replication: reads served by the local "
                          "replica"],
                  frameon=False, fontsize=10, ncol=2, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
        note = ""
        if idle:
            note = (", ".join(idle) + ": no line reaches the threshold, "
                    "unchanged.  ")
        ax.annotate(note + suites.TAG_NOTE, xy=(0, 0),
                    xycoords="axes fraction", xytext=(0, -44),
                    textcoords="offset points", fontsize=8.5, color=TEXT2,
                    ha="left", va="top")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRAY)
        ax.tick_params(colors=TEXT2, labelsize=10)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        PLACE[f"res_noc_reads_share_{c}"] = (
            f"2_evaluation/{FILE_TAG.get(c, c)}", "noc_reads_share")
        save(fig, out, f"res_noc_reads_share_{c}")

    # 5. Locality is not speed: per benchmark that replicates, the cut in
    #    home reads across the NoC (x) against the speedup over AFM (y).
    #    Colour by outcome (more than 1% faster, within 1%, more than 1%
    #    slower), every point named.
    OFFSET = {"B+Tree": (8, 8), "SGEMM": (8, -14), "SYRK": (-8, 9),
              "2MM": (9, -4), "GEMM": (-9, 2), "3MM": (9, -3),
              "streamcluster": (-9, 3), "SYR2K": (-8, -13),
              "PageRank": (9, -4), "SpMV": (8, 7), "hotspot": (-9, 7),
              "3DConv": (8, 10), "FDTD-2D": (9, -4)}
    for c in configs:
        lab = CONFIG_STYLE[c][0]
        pts = []
        for s, b in sel:
            (av, ac), (rv, rc) = data[s][b]["afm"], data[s][b][c]
            if rv["l2_replications"] == 0:
                continue
            cut = (1 - rv["l2_migration_home_forwards"] /
                   av["l2_migration_home_forwards"]) * 100
            pts.append((suites.label(b), suites.name(s, b), cut, ac / rc))
        assert pts
        groups = (("More than 1% faster", GREEN, lambda v: v > 1.01),
                  ("Within 1% of AFM", GRAY, lambda v: abs(v - 1) <= 0.01),
                  ("More than 1% slower", ORANGE, lambda v: v < 0.99))
        fig, ax = plt.subplots(figsize=(9, 5.4))
        ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        for glab, gcol, test in groups:
            g = [p for p in pts if test(p[3])]
            ax.scatter([p[2] for p in g], [p[3] for p in g], s=70,
                       color=gcol, edgecolor="white", linewidth=1.5,
                       zorder=3, label=f"{glab} ({len(g)})")
        for short, name, x, y in pts:
            dx, dy = OFFSET.get(short, (8, 4))
            ax.annotate(short, (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=10,
                        color=TEXT1, va="center",
                        ha="left" if dx >= 0 else "right")
        ax.set_xlim(-25, 100)
        ax.set_xticks(range(-20, 101, 20))
        ax.set_xticklabels([f"{v}%" for v in range(-20, 101, 20)])
        ax.set_xlabel("Fewer home reads across the NoC than under AFM "
                      "(right = more saved)", color=TEXT2)
        ax.set_ylabel(f"Speedup over AFM ({lab.lower()})", color=TEXT2)
        ax.set_title("Fewer NoC reads does not mean faster "
                     f"({lab.lower()})", loc="left", color=TEXT1,
                     fontsize=13, pad=26)
        ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2,
                  handletextpad=0.3)
        ax.annotate("Benchmarks where at least one replica was made.  " +
                    suites.TAG_NOTE, xy=(0, 0), xycoords="axes fraction",
                    xytext=(0, -46), textcoords="offset points",
                    fontsize=8.5, color=TEXT2, ha="left", va="top")
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        for sp_ in ("left", "bottom"):
            ax.spines[sp_].set_color(GRAY)
        ax.tick_params(colors=TEXT2, labelsize=10)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        PLACE[f"res_noc_vs_speedup_{c}"] = (
            f"2_evaluation/{FILE_TAG.get(c, c)}", "noc_reads_vs_speedup")
        save(fig, out, f"res_noc_vs_speedup_{c}")

    for c in configs:
        print(c, "geomean all", round(gmean([v for k, v in sp.items()
                                              if k[2] == c]), 4))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
