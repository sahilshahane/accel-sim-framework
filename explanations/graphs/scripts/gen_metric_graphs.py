#!/usr/bin/env python3
"""Local L2 hit rate, local L2 bandwidth and NoC read bandwidth: replication vs AFM
(every suite in suites.py).

Usage: gen_metric_graphs.py <exp_root> <configs> <out_dir>
  <configs>: comma-separated configuration names from <exp_root>/CONFIGS.md,
  e.g. repl,thr8; each is drawn as its own bar next to the others.
  <exp_root>/{runs,runs_rodinia,runs_extra}/{afm,<config>}/<bench>/out.log,
  run to completion.
All counters are cumulative, so the last printed value is the run total.
  IPC            gpu_tot_ipc
  Local L2 hit rate
                 (HIT + HIT_RESERVED - l2_migration_owner_hits)
                 / (TOTAL_ACCESS + l2_migration_owner_nacks)
                 of L2_cache_stats_breakdown[GLOBAL_ACC_R]. A home read that
                 the directory forwards is counted as a GLOBAL_ACC_R hit at
                 the owner (remote); l2_migration_owner_hits counts exactly
                 those, so subtracting them leaves hits in the reader's own
                 partition (replica hits included). A read the owner nacks
                 accesses no L2, so it is added to the denominator.
  Local L2 BW    local hits x 32 B sector / total cycles, normalized to AFM
                 (the clock cancels).
  NoC read BW    read requests sent to the other partition per cycle,
                 normalized to AFM: l2_migration_home_forwards (forwarded
                 home reads) + interchip_read_requests (every other read or
                 atomic sent to the peer, including the owner's misses home
                 serves from DRAM without an L2 access, which CHIPLET_ACC_R
                 TOTAL_ACCESS leaves out). Read requests only: invalidations,
                 acks and writes are not counted.
"""
import csv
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
# Memory charts show benchmarks where replication can act: at least this
# many home reads of migrated lines under AFM.
MIN_HOME_FORWARDS = 1000
SECTOR_BYTES = 32


def metrics(log):
    last = {}
    pat = re.compile(r"^\s*(gpu_tot_ipc|gpu_tot_sim_cycle|"
                     r"L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[(?:HIT|"
                     r"HIT_RESERVED|TOTAL_ACCESS)\]|"
                     r"L2_cache_stats_breakdown\[CHIPLET_ACC_R\]"
                     r"\[TOTAL_ACCESS\]|"
                     r"l2_migration_owner_hits\.sum|"
                     r"l2_migration_home_forwards\.sum|"
                     r"l2_migration_owner_nacks\.sum|"
                     r"interchip_read_requests)\s*=\s*([\d.]+)")
    done = False
    with open(log) as f:
        for line in f:
            m = pat.match(line)
            if m:
                last[m.group(1)] = float(m.group(2))
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done, f"incomplete run: {log}"
    k = "L2_cache_stats_breakdown[GLOBAL_ACC_R]"
    owner_hits = last["l2_migration_owner_hits.sum"]
    hits = last[f"{k}[HIT]"] + last[f"{k}[HIT_RESERVED]"]
    local_hits = hits - owner_hits
    total = last[f"{k}[TOTAL_ACCESS]"] + last["l2_migration_owner_nacks.sum"]
    remote_reads = (last["l2_migration_home_forwards.sum"] +
                    last["interchip_read_requests"])
    cyc = last["gpu_tot_sim_cycle"]
    assert total > 0 and cyc > 0 and local_hits >= 0
    return dict(ipc=last["gpu_tot_ipc"], hit_rate=local_hits / total,
                local_bw=local_hits * SECTOR_BYTES / cyc,
                noc_bw=remote_reads / cyc, cycles=cyc,
                home_forwards=last["l2_migration_home_forwards.sum"])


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
    "met_local_l2_bw": ("2_evaluation/compare_thresholds", "local_l2_bandwidth"),
    "met_noc_read_bw": ("2_evaluation/compare_thresholds", "noc_read_bandwidth"),
    "met_l2_hit_rate": ("2_evaluation/compare_thresholds", "local_l2_hit_rate"),
}


def save(fig, out, name):
    sub, fname = PLACE[name]
    os.makedirs(os.path.join(out, sub), exist_ok=True)
    fig.savefig(os.path.join(out, sub, f"{fname}.svg"), bbox_inches="tight")
    plt.close(fig)


# Colour and legend text per configuration (see CONFIGS.md); fixed across
# all charts so a configuration always has the same colour.
CONFIG_STYLE = {"afm": ("AFM", GRAY), "repl": ("Threshold 4", BLUE),
                "thr6": ("Threshold 6", "#00b894"),
                "thr8": ("Threshold 8", ORANGE)}
# Folder per configuration for its single-configuration charts (as in
# gen_results_graphs.py).
FILE_TAG = {"repl": "threshold4", "thr6": "threshold6", "thr8": "threshold8"}


def grouped_chart(out, name, title, ylabel, names, series, normalized,
                  note=None):
    """names: x labels; series: list of (config, [value per name]).
    normalized: bars start at 1.0 (ratio to AFM); otherwise at 0 (%)."""
    width = max(8, 0.85 * len(names) + 2)
    fig, ax = plt.subplots(figsize=(width, 4.2))
    n = len(series)
    wdt = 0.8 / n
    base = 1 if normalized else 0
    for k, (cfg, vals) in enumerate(series):
        lab, col = CONFIG_STYLE[cfg]
        xs = [i + (k - (n - 1) / 2) * wdt for i in range(len(vals))]
        ax.bar(xs, [v - base for v in vals], wdt * 0.92, bottom=base,
               color=col, label=lab)
        for x, v in zip(xs, vals):
            if normalized:
                below = v < 0.9995
                ax.text(x, v - 0.003 if below else v + 0.003, f"{v:.3f}",
                        ha="center", va="top" if below else "bottom",
                        fontsize=7, color=TEXT1, rotation=90)
            else:
                ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7, color=TEXT1, rotation=90)
    if normalized:
        ax.axhline(1, color=TEXT2, linewidth=1)
        allv = [v for _, vals in series for v in vals] + [1]
        lo, hi = min(allv), max(allv)
        pad = max(0.03, (hi - lo) * 0.2)
        ax.set_ylim(lo - pad, hi + pad)
    else:
        ax.set_ylim(0, 105)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", color=TEXT1)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_title(title, loc="left", color=TEXT1, fontsize=13, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=n, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    if note:
        # About 12 characters of 8.5 pt text per inch of figure width.
        ax.text(0.0, -0.3, textwrap.fill(note, int(width * 12)),
                transform=ax.transAxes,
                fontsize=8.5, color=TEXT2, ha="left", va="top")
    style(ax)
    save(fig, out, name)


def main(exp_root, configs, out):
    """configs: comma-separated replication configs, e.g. "repl,thr8"."""
    configs = configs.split(",")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    keys = [(su, b) for su in suites.suite_list(exp_root)
            for b in suites.benchmarks(exp_root, su)]
    name = {k: suites.name(*k) for k in keys}
    m = {c: {k: metrics(os.path.join(suites.root(exp_root, k[0]), c, k[1],
                                     "out.log"))
             for k in keys} for c in ["afm"] + configs}
    a = m["afm"]
    rows = []
    for c in configs:
        for k in keys:
            r = m[c][k]
            rows.append(dict(config=c, suite=k[0], bench=k[1],
                             cycles_afm=a[k]["cycles"], cycles=r["cycles"],
                             ipc_afm=a[k]["ipc"], ipc=r["ipc"],
                             ipc_norm=r["ipc"] / a[k]["ipc"],
                             home_forwards_afm=a[k]["home_forwards"],
                             local_hit_rate_afm=a[k]["hit_rate"],
                             local_hit_rate=r["hit_rate"],
                             local_bw_norm=r["local_bw"] / a[k]["local_bw"],
                             noc_read_bw_norm=(r["noc_bw"] / a[k]["noc_bw"]
                                               if a[k]["noc_bw"] else "")))
    with open(os.path.join(out, "data", "metrics_stats.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def norm(key, ks):
        return [(c, [m[c][k][key] / a[k][key] for k in ks]) for c in configs]

    # No IPC chart: normalized IPC equals the speedup over AFM (both configs
    # replay the same trace, so the instruction count is the same); the
    # speedup charts come from gen_results_graphs.py. IPC stays in the CSV.

    # Memory metrics: benchmarks where replication can act.
    act = [k for k in keys if a[k]["home_forwards"] >= MIN_HOME_FORWARDS]
    act.sort(key=lambda k: -a[k]["home_forwards"])
    skipped = [name[k] for k in keys if k not in act]
    mnote = (f"Benchmarks with at least {MIN_HOME_FORWARDS:,} home reads of "
             "migrated lines under AFM, most first. Not shown (nothing for "
             "replication to act on): " + ", ".join(skipped) +
             ".  " + suites.TAG_NOTE)
    anames = [name[k] for k in act]
    grouped_chart(out, "met_local_l2_bw", "Local L2 bandwidth with "
                  "replication, normalized to AFM",
                  "Normalized local L2 bandwidth", anames,
                  norm("local_bw", act), True, mnote)
    grouped_chart(out, "met_noc_read_bw", "NoC read bandwidth with "
                  "replication, normalized to AFM",
                  "Normalized NoC read requests / cycle", anames,
                  norm("noc_bw", act), True, mnote)
    grouped_chart(out, "met_l2_hit_rate", "L2 reads served by the reader's "
                  "own partition", "Local L2 read hit rate (%)", anames,
                  [(c, [m[c][k]["hit_rate"] * 100 for k in act])
                   for c in ["afm"] + configs], False, mnote)
    # The same three charts per configuration, in its own folder (hit rate
    # next to AFM; the bandwidths are already normalized to AFM).
    for c in configs:
        lab = CONFIG_STYLE[c][0].lower()
        sub = f"2_evaluation/{FILE_TAG.get(c, c)}"
        for key, fname in (("bw", "local_l2_bandwidth"),
                           ("noc", "noc_read_bandwidth"),
                           ("hit", "local_l2_hit_rate")):
            PLACE[f"met_{key}_{c}"] = (sub, fname)
        grouped_chart(out, f"met_bw_{c}", "Local L2 bandwidth with "
                      f"replication ({lab}), normalized to AFM",
                      "Normalized local L2 bandwidth", anames,
                      [(cc, v) for cc, v in norm("local_bw", act)
                       if cc == c], True, mnote)
        grouped_chart(out, f"met_noc_{c}", "NoC read bandwidth with "
                      f"replication ({lab}), normalized to AFM",
                      "Normalized NoC read requests / cycle", anames,
                      [(cc, v) for cc, v in norm("noc_bw", act)
                       if cc == c], True, mnote)
        grouped_chart(out, f"met_hit_{c}", "L2 reads served by the reader's "
                      f"own partition ({lab})", "Local L2 read hit rate (%)",
                      anames, [(cc, [m[cc][k]["hit_rate"] * 100 for k in act])
                               for cc in ("afm", c)], False, mnote)
    for x in rows:
        print(x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
