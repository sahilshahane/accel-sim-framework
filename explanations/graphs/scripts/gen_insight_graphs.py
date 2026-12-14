#!/usr/bin/env python3
"""Why replication helps or not: load latency, chip-link traffic, DRAM reads
and replica efficiency, replication vs AFM (every suite in suites.py).

Usage: gen_insight_graphs.py <exp_root> <configs> <out_dir>
  <configs>: comma-separated configuration names from <exp_root>/CONFIGS.md,
  e.g. repl,thr6,thr8. Needs runs from the d92f311f counters build (logs with
  l2_read_path[ lines) for afm and every config on every benchmark shown.
All counters are cumulative, so the last printed value is the run total.
  Load latency   l2_read_path[all] average: issue to SM, loads only (the
                 stock averagemflatency also averages write acks).
  Latency by path
                 l2_read_path[local_hit], [replica_hit] and
                 [fwd_owner_hit] averages: a read that hits the reader's own
                 L2 partition, a home read served by its replica, and (under
                 AFM) a home read of a migrated line forwarded to and served
                 by the owner, the read a replica hit replaces. [remote] (a
                 miss on a line homed in the other partition) is kept in the
                 CSV but not drawn: replication does not change it.
  Link traffic   link_bytes.sum: every message on the partition-to-partition NoC (read
                 requests and replies, nacks, writes and acks, invalidations
                 and other control), counted at the receiver; normalized to
                 AFM. Unlike the NoC read chart, this includes what
                 replication adds (replica fills, invalidations).
  DRAM reads     "total dram reads", normalized to AFM: replicas take L2
                 capacity, so more DRAM reads would show the capacity cost.
  Hits per replica
                 l2_replica_hits.sum / l2_replications.sum (an average).
  Unused replicas
                 l2_replica_dead_drops.sum / l2_replications.sum: replicas
                 dropped before serving a single read.
"""
import csv
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gen_metric_graphs as gm
import suites

GRAY, TEXT1, TEXT2 = gm.GRAY, gm.TEXT1, gm.TEXT2
GREEN, DARK = "#008a17", "#4a4a4a"
MIN_HOME_FORWARDS = gm.MIN_HOME_FORWARDS

SUMS = ("link_bytes", "l2_replications", "l2_replica_hits",
        "l2_replica_dead_drops", "l2_migration_home_forwards")


def metrics(log):
    last, path = {}, {}
    pat = re.compile(r"^\s*(gpu_tot_sim_cycle|total dram reads|"
                     r"(?:" + "|".join(SUMS) + r")\.sum)\s*=\s*([\d.]+)")
    ppat = re.compile(r"^l2_read_path\[(\w+)\] = (\d+) reads, ([\d.]+) avg")
    done = False
    with open(log) as f:
        for line in f:
            m = pat.match(line)
            if m:
                last[m.group(1)] = float(m.group(2))
            m = ppat.match(line)
            if m:
                path[m.group(1)] = (int(m.group(2)), float(m.group(3)))
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done, f"incomplete run: {log}"
    assert "all" in path and "link_bytes.sum" in last, \
        f"not a counters-build (d92f311f) run: {log}"
    r = {k: last.get(f"{k}.sum", 0.0) for k in SUMS}
    r.update(cycles=last["gpu_tot_sim_cycle"],
             dram_reads=last["total dram reads"], lat_all=path["all"][1])
    for p in ("local_hit", "replica_hit", "fwd_owner_hit", "remote"):
        r[f"n_{p}"], r[f"lat_{p}"] = path.get(p, (0, 0.0))
    assert r["l2_replica_dead_drops"] <= r["l2_replications"]
    return r


def latency_path_chart(out, name, cfg, names, ks, m):
    """Per benchmark: local L2 hit and replica hit latency under cfg, and the
    latency under AFM of a home read forwarded to the owner (the read a
    replica hit replaces)."""
    width = max(8, 0.85 * len(names) + 2)
    fig, ax = plt.subplots(figsize=(width, 4.2))
    a, c = m["afm"], m[cfg]
    series = [("Local L2 hit", DARK, [c[k]["lat_local_hit"] for k in ks]),
              (f"Replica hit ({gm.CONFIG_STYLE[cfg][0].lower()})", GREEN,
               [c[k]["lat_replica_hit"] if c[k]["n_replica_hit"] else None
                for k in ks]),
              ("Home read forwarded to the owner (AFM)", GRAY,
               [a[k]["lat_fwd_owner_hit"] for k in ks])]
    wdt = 0.8 / len(series)
    for j, (lab, col, vals) in enumerate(series):
        xs = [i + (j - 1) * wdt for i in range(len(ks))]
        ax.bar([x for x, v in zip(xs, vals) if v is not None],
               [v for v in vals if v is not None], wdt * 0.92, color=col,
               label=lab)
        for x, v in zip(xs, vals):
            if v is not None:
                ax.text(x, v + 8, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7, color=TEXT1, rotation=90)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", color=TEXT1)
    ax.set_ylabel("Average load latency (cycles)", color=TEXT2)
    ax.set_ylim(0, max(v for _, _, vals in series for v in vals
                       if v is not None) * 1.18)
    ax.set_title("Load latency by where the read is served "
                 f"({gm.CONFIG_STYLE[cfg][0].lower()})", loc="left",
                 color=TEXT1, fontsize=13, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    note = ("Issue to SM, loads only. A replica hit replaces a home read "
            "forwarded to the owner; "
            "no green bar: no replica hits. " + suites.TAG_NOTE)
    ax.text(0.0, -0.3, textwrap.fill(note, int(width * 12)),
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, ha="left",
            va="top")
    gm.style(ax)
    gm.save(fig, out, name)


def efficiency_chart(out, name, configs, names, ks, m):
    """Two panels: reads served per replica (log) and replicas never read."""
    width = max(8, 0.85 * len(names) + 2)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(width, 7), sharex=True)
    n = len(configs)
    wdt = 0.8 / n
    for j, cfg in enumerate(configs):
        lab, col = gm.CONFIG_STYLE[cfg]
        xs = [i + (j - (n - 1) / 2) * wdt for i in range(len(ks))]
        rep = [m[cfg][k]["l2_replications"] for k in ks]
        hpr = [m[cfg][k]["l2_replica_hits"] / r if r else 0
               for k, r in zip(ks, rep)]
        dead = [m[cfg][k]["l2_replica_dead_drops"] / r * 100 if r else 0
                for k, r in zip(ks, rep)]
        a1.bar(xs, hpr, wdt * 0.92, color=col, label=lab)
        a2.bar(xs, dead, wdt * 0.92, color=col)
        for x, v in zip(xs, hpr):
            if v:
                # One decimal below 10: rounding 0.46 to "0" would misread
                # as no hits.
                a1.text(x, v * 1.08, f"{v:.1f}" if v < 10 else f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7, color=TEXT1,
                        rotation=90)
        for x, v in zip(xs, dead):
            a2.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7, color=TEXT1, rotation=90)
    a1.set_yscale("log")
    allhpr = [m[c][k]["l2_replica_hits"] / m[c][k]["l2_replications"]
              for c in configs for k in ks if m[c][k]["l2_replica_hits"]]
    # Bars start at the axis bottom: keep it below the smallest value.
    a1.set_ylim(bottom=min(0.8, min(allhpr) * 0.5), top=max(allhpr) * 6)
    a1.set_ylabel("Reads served per replica\n(log scale)", color=TEXT2)
    a2.set_ylabel("Replicas dropped\nbefore any read (%)", color=TEXT2)
    a2.set_ylim(0, 110)
    a1.set_title("Replica efficiency by threshold", loc="left", color=TEXT1,
                 fontsize=13, pad=24)
    a1.legend(frameon=False, fontsize=9, ncol=n, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    a2.set_xticks(range(len(names)))
    a2.set_xticklabels(names, rotation=30, ha="right", color=TEXT1)
    note = ("Benchmarks where every threshold made at least one replica. "
            "Reads per replica is an average, not a distribution. " +
            suites.TAG_NOTE)
    a2.text(0.0, -0.45, textwrap.fill(note, int(width * 12)),
            transform=a2.transAxes, fontsize=8.5, color=TEXT2, ha="left",
            va="top")
    for ax in (a1, a2):
        gm.style(ax)
    gm.save(fig, out, name)


def dropped_chart(out, name, configs, names, ks, m):
    """One panel: share of replicas dropped before any read, per threshold
    (the lower panel of efficiency_chart, alone, for slides)."""
    width = max(8, 0.85 * len(names) + 2)
    fig, ax = plt.subplots(figsize=(width, 4.2))
    n = len(configs)
    wdt = 0.8 / n
    for j, cfg in enumerate(configs):
        lab, col = gm.CONFIG_STYLE[cfg]
        xs = [i + (j - (n - 1) / 2) * wdt for i in range(len(ks))]
        dead = []
        for k in ks:
            r = m[cfg][k]["l2_replications"]
            assert r > 0, (cfg, k)
            assert m[cfg][k]["l2_replica_dead_drops"] <= r
            dead.append(m[cfg][k]["l2_replica_dead_drops"] / r * 100)
        ax.bar(xs, dead, wdt * 0.92, color=col, label=lab)
        for x, v in zip(xs, dead):
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7, color=TEXT1, rotation=90)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Replicas dropped\nbefore any read (%)", color=TEXT2)
    ax.set_title("Replicas dropped before anyone read them",
                 loc="left", color=TEXT1, fontsize=13, pad=24)
    ax.legend(frameon=False, fontsize=9, ncol=n, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", color=TEXT1)
    note = ("l2_replica_dead_drops / l2_replications. Benchmarks where "
            "every threshold made at least one replica. " + suites.TAG_NOTE)
    ax.text(0.0, -0.36, textwrap.fill(note, int(width * 12)),
            transform=ax.transAxes, fontsize=8.5, color=TEXT2, ha="left",
            va="top")
    gm.style(ax)
    gm.save(fig, out, name)


def main(exp_root, configs, out):
    configs = configs.split(",")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    keys = [(su, b) for su in suites.suite_list(exp_root)
            for b in suites.benchmarks(exp_root, su)]
    name = {k: suites.name(*k) for k in keys}
    m = {c: {k: metrics(os.path.join(suites.root(exp_root, k[0]), c, k[1],
                                     "out.log"))
             for k in keys} for c in ["afm"] + configs}
    a = m["afm"]
    rows = [dict(config=c, suite=k[0], bench=k[1], **m[c][k])
            for c in ["afm"] + configs for k in keys]
    with open(os.path.join(out, "data", "insight_stats.csv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    act = [k for k in keys
           if a[k]["l2_migration_home_forwards"] >= MIN_HOME_FORWARDS]
    act.sort(key=lambda k: -a[k]["l2_migration_home_forwards"])
    skipped = [name[k] for k in keys if k not in act]
    note = (f"Benchmarks with at least {MIN_HOME_FORWARDS:,} home reads of "
            "migrated lines under AFM, most first. " +
            ("Not shown (nothing for replication to act on): " +
             ", ".join(skipped) + ".  " if skipped else "") + suites.TAG_NOTE)
    anames = [name[k] for k in act]

    def norm(key, cs):
        return [(c, [m[c][k][key] / a[k][key] for k in act]) for c in cs]

    charts = (("lat_all", "load_latency", "Average load latency with "
               "replication, normalized to AFM (lower is better)",
               "Normalized load latency"),
              ("link_bytes", "link_traffic", "Partition-to-partition NoC "
               "traffic, all messages, normalized to AFM",
               "Normalized NoC bytes"),
              ("dram_reads", "dram_reads", "DRAM reads with replication, "
               "normalized to AFM", "Normalized DRAM reads"))
    for key, fname, title, ylabel in charts:
        gm.PLACE[f"ins_{fname}"] = ("2_evaluation/compare_thresholds", fname)
        gm.grouped_chart(out, f"ins_{fname}", title, ylabel, anames,
                         norm(key, configs), True, note)
        for c in configs:
            lab = gm.CONFIG_STYLE[c][0].lower()
            gm.PLACE[f"ins_{fname}_{c}"] = (
                f"2_evaluation/{gm.FILE_TAG.get(c, c)}", fname)
            gm.grouped_chart(out, f"ins_{fname}_{c}",
                             title.replace("replication", f"replication "
                                           f"({lab})"), ylabel, anames,
                             norm(key, [c]), True, note)
    for c in configs:
        gm.PLACE[f"ins_path_{c}"] = (f"2_evaluation/{gm.FILE_TAG.get(c, c)}",
                                     "latency_by_path")
        latency_path_chart(out, f"ins_path_{c}", c, anames, act, m)

    eff = [k for k in act if all(m[c][k]["l2_replications"] for c in configs)]
    gm.PLACE["ins_efficiency"] = ("3_sensitivity", "replica_efficiency")
    efficiency_chart(out, "ins_efficiency", configs, [name[k] for k in eff],
                     eff, m)
    gm.PLACE["ins_dropped"] = ("3_sensitivity", "replicas_dropped_unread")
    dropped_chart(out, "ins_dropped", configs, [name[k] for k in eff], eff, m)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
