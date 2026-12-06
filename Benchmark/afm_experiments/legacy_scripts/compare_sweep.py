#!/usr/bin/env python3
"""Speedup over AFM of every replication variant under runs/<variant>/<bench>.
Speedup = AFM cycles / variant cycles (>1 means faster than AFM)."""
import os
import re

W = os.path.dirname(os.path.abspath(__file__))
KEYS = ["l2_migration_home_forwards", "l2_migration_owner_nacks",
        "l2_replica_requests", "l2_replications", "l2_replica_hits"]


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
    return (vals, cyc) if done else (None, None)


variants = sorted(v for v in os.listdir(os.path.join(W, "runs"))
                  if v != "afm")
print(f"{'bench':<7}{'variant':<9}{'cycles':>10}{'speedup':>9}{'fwd':>8}"
      f"{'nacks':>7}{'rep req':>9}{'replicas':>9}{'rep hits':>9}")
for b in ("gemm", "2mm", "3mm", "syrk", "syr2k"):
    a_log = os.path.join(W, "runs", "afm", b, "out.log")
    if not os.path.exists(a_log):
        continue
    a, ac = final(a_log)
    print(f"{b:<7}{'afm':<9}{ac:>10,}{1:>9.3f}"
          f"{a['l2_migration_home_forwards']:>8,}"
          f"{a['l2_migration_owner_nacks']:>7,}")
    for v in variants:
        log = os.path.join(W, "runs", v, b, "out.log")
        if not os.path.exists(log):
            continue
        r, rc = final(log)
        if r is None:
            print(f"{b:<7}{v:<9}  (running)")
            continue
        print(f"{b:<7}{v:<9}{rc:>10,}{ac / rc:>9.3f}"
              f"{r['l2_migration_home_forwards']:>8,}"
              f"{r['l2_migration_owner_nacks']:>7,}"
              f"{r['l2_replica_requests']:>9,}{r['l2_replications']:>9,}"
              f"{r['l2_replica_hits']:>9,}")
