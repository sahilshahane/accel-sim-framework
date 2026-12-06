#!/usr/bin/env python3
"""One row per simulation run, every configuration: all_runs.csv.

Usage: summarize_all.py [extra_out.csv ...]
Reads runs/<config>/<bench>/out.log (PolyBench) and
runs_rodinia/<config>/<bench>/out.log (Rodinia); see CONFIGS.md for what each
<config> means. Counters are cumulative, so the last printed value is the
run total. Metric definitions match explanations/graphs/scripts and
.claude/rules/afm-experiments.md:
  local_l2_hit_rate  (GLOBAL_ACC_R HIT + HIT_RESERVED - owner_hits)
                     / (GLOBAL_ACC_R TOTAL_ACCESS + owner_nacks)
                     A read the owner nacks never accesses any L2, so it is
                     missing from TOTAL_ACCESS; adding it counts every SM
                     read once.
  noc_read_requests  l2_migration_home_forwards + interchip_read_requests
                     (directory-forwarded reads, plus every read or atomic
                     sent to the peer: misses of peer-homed lines and the
                     owner's misses home serves from DRAM).
Before 2026-12-06 noc_read_requests used CHIPLET_ACC_R TOTAL_ACCESS instead
of interchip_read_requests, which left out the owner's own reads home sends
to DRAM without an L2 access (l2_migration_home_bypass_reads minus owner
nacks), and local_l2_hit_rate left the nacked reads out of the denominator.
Columns of counters added later are empty for runs made before them.
"""
import csv
import os
import re
import shutil
import sys

# Experiment data root (see CONFIGS.md there).
W = os.environ.get("EXP_ROOT", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "Benchmark",
    "afm_experiments"))
SUITES = [("PolyBench", os.path.join(W, "runs")),
          ("Rodinia", os.path.join(W, "runs_rodinia")),
          ("Extra", os.path.join(W, "runs_extra"))]
SUMS = ["l2_migrations", "l2_migration_home_forwards",
        "l2_migration_owner_hits", "l2_migration_owner_nacks",
        "l2_migration_home_bypass_reads", "l2_replica_requests",
        "l2_replications", "l2_replica_hits", "l2_replica_cancels",
        "l2_replica_drops", "l2_replica_writes_parked"]
# Added 2026-12-06 (gpgpu-sim after ce3d58d3); empty for older runs.
NEW_SUMS = ["l2_migration_owner_nacks_absent",
            "l2_migration_owner_nacks_sector_miss",
            "l2_migration_owner_nacks_reserved",
            "l2_migration_owner_nacks_not_owned",
            "l2_replica_triggers", "l2_replica_sector_fills",
            "l2_replica_blocked_cooldown", "l2_replica_blocked_inflight",
            "l2_replication_window_resets", "l2_replica_cancels_nack",
            "l2_replica_cancels_no_way", "l2_replica_cancels_write",
            "l2_replica_drops_evicted", "l2_replica_drops_dir_conflict",
            "l2_replica_drops_home_write", "l2_replica_drops_memcpy",
            "l2_replica_drops_owner_write",
            "l2_replica_drops_fill_race", "l2_replica_released",
            "l2_replica_dead_drops", "l2_replica_fill_evictions",
            "l2_replica_fill_evicted_owned", "link_read_requests",
            "link_read_replies", "link_nacks", "link_writes",
            "link_write_acks", "link_write_forwards", "link_control",
            "link_bytes"]
# l2_read_path[<name>] = <reads> reads, <avg> avg latency
PATHS = ["local_hit", "replica_hit", "local_miss", "owned_hit", "remote",
         "mshr_merged", "fwd_owner_hit", "fwd_nack", "all"]
SCALARS = ["gpu_tot_sim_cycle", "gpu_tot_sim_insn", "gpu_tot_ipc",
           "total dram reads", "interchip_read_requests",
           "L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT]",
           "L2_cache_stats_breakdown[GLOBAL_ACC_R][HIT_RESERVED]",
           "L2_cache_stats_breakdown[GLOBAL_ACC_R][TOTAL_ACCESS]",
           "L2_cache_stats_breakdown[CHIPLET_ACC_R][TOTAL_ACCESS]"]
OPTS = ["l2_replication_enabled", "l2_replication_invalidate",
        "l2_replication_threshold", "l2_replication_window",
        "l2_replication_cooldown"]


def parse(log):
    v, opts, kernels, done = {}, {}, 0, False
    sum_pat = re.compile(r"^(%s)\.sum = (\d+)" % "|".join(SUMS + NEW_SUMS))
    path_pat = re.compile(r"^l2_read_path\[(\w+)\] = (\d+) reads, "
                          r"([\d.]+) avg latency")
    sc_pat = re.compile(r"^\s*(%s)\s*=\s*([\d.]+)" %
                        "|".join(re.escape(s) for s in SCALARS))
    opt_pat = re.compile(r"^-(%s)\s+(\S+)" % "|".join(OPTS))
    with open(log, errors="replace") as f:
        for line in f:
            m = sum_pat.match(line)
            if m:
                v[m.group(1)] = int(m.group(2))
                continue
            m = path_pat.match(line)
            if m:
                v[f"path_{m.group(1)}_reads"] = int(m.group(2))
                v[f"path_{m.group(1)}_latency"] = float(m.group(3))
                continue
            m = sc_pat.match(line)
            if m:
                v[m.group(1)] = float(m.group(2))
                continue
            m = opt_pat.match(line)
            if m and m.group(1) not in opts:
                opts[m.group(1)] = m.group(2)
                continue
            if line.startswith("kernel_name ="):
                kernels += 1
            elif "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    return v, opts, kernels, done


def main(extra):
    rows = []
    for suite, root in SUITES:
        if not os.path.isdir(root):
            continue
        for cfg in sorted(os.listdir(root)):
            for b in sorted(os.listdir(os.path.join(root, cfg))):
                log = os.path.join(root, cfg, b, "out.log")
                if not os.path.exists(log):
                    continue
                v, opts, kernels, done = parse(log)
                row = dict(suite=suite, bench=b, config=cfg,
                           status="complete" if done else "incomplete",
                           kernels_simulated=kernels, **opts)
                if done:
                    g = "L2_cache_stats_breakdown[GLOBAL_ACC_R]"
                    hits = v[f"{g}[HIT]"] + v[f"{g}[HIT_RESERVED]"]
                    own = v.get("l2_migration_owner_hits", 0)
                    nacks = v.get("l2_migration_owner_nacks", 0)
                    cyc = v["gpu_tot_sim_cycle"]
                    row.update(
                        cycles=int(cyc), instructions=int(v["gpu_tot_sim_insn"]),
                        ipc=v["gpu_tot_ipc"],
                        dram_reads=int(v.get("total dram reads", 0)),
                        local_l2_hit_rate=round(
                            (hits - own) / (v[f"{g}[TOTAL_ACCESS]"] + nacks),
                            5),
                        noc_read_requests=int(
                            v.get("l2_migration_home_forwards", 0) +
                            v["interchip_read_requests"]),
                        **{k: v.get(k, 0) for k in SUMS},
                        **{k: v.get(k, "") for k in NEW_SUMS},
                        **{f"path_{p}_{q}": v.get(f"path_{p}_{q}", "")
                           for p in PATHS for q in ("reads", "latency")})
                rows.append(row)
    afm = {(r["suite"], r["bench"]): r["cycles"] for r in rows
           if r["config"] == "afm" and r["status"] == "complete"}
    for r in rows:
        base = afm.get((r["suite"], r["bench"]))
        r["speedup_vs_afm"] = (round(base / r["cycles"], 4)
                               if base and r.get("cycles") else "")
    fields = ["suite", "bench", "config", "status", "kernels_simulated",
              "speedup_vs_afm", "cycles", "instructions", "ipc",
              "local_l2_hit_rate", "noc_read_requests", "dram_reads"] + \
        SUMS + OPTS + NEW_SUMS + \
        [f"path_{p}_{q}" for p in PATHS for q in ("reads", "latency")]
    out = os.path.join(W, "all_runs.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for e in extra:
        shutil.copyfile(out, e)
    print(f"{len(rows)} runs -> {out}")
    for r in rows:
        print(f"{r['suite']:<9} {r['bench']:<14} {r['config']:<8} "
              f"{r['status']:<10} {r['speedup_vs_afm']}")


if __name__ == "__main__":
    main(sys.argv[1:])
