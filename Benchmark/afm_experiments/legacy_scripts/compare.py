#!/usr/bin/env python3
"""Compare AFM vs AFM+replication runs under runs/{afm,repl}/<bench>/out.log.
Speedup = AFM cycles / replication cycles (>1 means replication is faster)."""
import os
import re
import sys

W = os.path.dirname(os.path.abspath(__file__))
KEYS = ["l2_migrations", "l2_migration_home_forwards", "l2_replications",
        "l2_replica_hits", "l2_replica_drops", "l2_replica_writes_parked"]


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
    return vals, cyc, done


rows = []
benches = sorted(os.listdir(os.path.join(W, "runs", "afm")))
print(f"{'bench':<15}{'AFM cyc':>11}{'repl cyc':>11}{'speedup':>9}"
      f"{'migr':>7}{'fwd':>9}{'fwd/line':>9}{'replicas':>9}{'rep hits':>10}")
for b in benches:
    a_log = os.path.join(W, "runs", "afm", b, "out.log")
    r_log = os.path.join(W, "runs", "repl", b, "out.log")
    if not (os.path.exists(a_log) and os.path.exists(r_log)):
        continue
    a, ac, ad = final(a_log)
    r, rc, rd = final(r_log)
    if not (ad and rd and ac and rc):
        print(f"{b:<15} (not finished)")
        continue
    mig = a.get("l2_migrations", 0)
    fwd = a.get("l2_migration_home_forwards", 0)
    print(f"{b:<15}{ac:>11,}{rc:>11,}{ac / rc:>9.3f}{mig:>7,}{fwd:>9,}"
          f"{(fwd / mig if mig else 0):>9.1f}{r.get('l2_replications', 0):>9,}"
          f"{r.get('l2_replica_hits', 0):>10,}")
