#!/usr/bin/env python3
"""Cross-checks the AFM migration/replication counters of finished runs.

Usage: check_counters.py <out.log> [<reference out.log>]

Each check compares two independent ways of counting the same thing (the
simulator's own split-counter sums are asserted inside the simulator).
With a reference log (the same configuration run by an older simulator),
it also checks that the run is the same simulation: equal cycles and equal
values for every counter both logs print, except l2_replica_hits, which
older simulators could count twice when a bank stalled (printed as a diff).
Exits non-zero if any check fails.
"""
import re
import sys

LAST = re.compile(r"^\s*([A-Za-z_][\w\[\]]*(?:\.sum)?)\s*=\s*(\d+)\s*$")
PATH = re.compile(r"^l2_read_path\[(\w+)\] = (\d+) reads, ([\d.]+) avg")


def parse(log):
    v, paths, done = {}, {}, False
    with open(log, errors="replace") as f:
        for line in f:
            m = LAST.match(line)
            if m:
                v[m.group(1)] = int(m.group(2))
                continue
            m = PATH.match(line)
            if m:
                paths[m.group(1)] = (int(m.group(2)), float(m.group(3)))
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    assert done, f"incomplete run: {log}"
    return v, paths


def s(v, name):
    return v.get(name + ".sum", 0)


def main(log, ref=None):
    v, paths = parse(log)
    fails = []

    def check(what, a, b):
        ok = a == b
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {a} vs {b}")
        if not ok:
            fails.append(what)

    g = "L2_cache_stats_breakdown[GLOBAL_ACC_R]"
    if "l2_migration_owner_nacks_absent.sum" in v:
        check("owner nack split = owner_nacks",
              sum(s(v, f"l2_migration_owner_nacks_{k}")
                  for k in ("absent", "sector_miss", "reserved", "not_owned")),
              s(v, "l2_migration_owner_nacks"))
        check("forwarded reads = owner hits + owner nacks",
              s(v, "l2_migration_home_forwards"),
              s(v, "l2_migration_owner_hits") + s(v, "l2_migration_owner_nacks"))
        # Link messages, counted at the receiver, against the senders' counts.
        check("link read requests = home_forwards + interchip_read_requests",
              s(v, "link_read_requests"),
              s(v, "l2_migration_home_forwards") +
              v["interchip_read_requests"])
        check("link nacks = owner read nacks + owner write nacks",
              s(v, "link_nacks"),
              s(v, "l2_migration_owner_nacks") +
              s(v, "l2_migration_owner_write_nacks"))
        # Every read request that crossed comes back as data, except the
        # forwarded ones the owner nacked (home then reads its own DRAM).
        check("link read replies = link read requests - owner read nacks",
              s(v, "link_read_replies"),
              s(v, "link_read_requests") - s(v, "l2_migration_owner_nacks"))
        check("link writes + write forwards = interchip writes + home "
              "write forwards",
              s(v, "link_writes") + s(v, "link_write_forwards"),
              v["interchip_write_requests"] +
              s(v, "l2_migration_home_write_forwards"))
    if paths:
        n = {k: paths.get(k, (0, 0))[0] for k in paths}
        check("path fwd_nack = owner nacks (no atomics forwarded)"
              if s(v, "l2_migration_atomic_forwards") == 0 else
              "path fwd_nack <= owner nacks",
              n["fwd_nack"] if s(v, "l2_migration_atomic_forwards") == 0
              else min(n["fwd_nack"], s(v, "l2_migration_owner_nacks")),
              s(v, "l2_migration_owner_nacks"))
        if s(v, "l2_migration_atomic_forwards") == 0:
            check("path fwd_owner_hit = owner hits",
                  n["fwd_owner_hit"], s(v, "l2_migration_owner_hits"))
        check("path replica_hit = l2_replica_hits",
              n["replica_hit"], s(v, "l2_replica_hits"))
        check("path sum = all", sum(n[k] for k in n if k != "all"), n["all"])
        # Against the L2's own statistics (loads only when the kernel has no
        # atomics, texture, constant or local reads: then GLOBAL_ACC_R holds
        # every load). Printed for information.
        print(f"info GLOBAL_ACC_R HIT={v.get(g + '[HIT]')} "
              f"HIT_RESERVED={v.get(g + '[HIT_RESERVED]')} "
              f"MISS+SECTOR_MISS="
              f"{v.get(g + '[MISS]', 0) + v.get(g + '[SECTOR_MISS]', 0)}")
        print(f"info paths local_hit+replica_hit+owned_hit+fwd_owner_hit="
              f"{n['local_hit'] + n['replica_hit'] + n['owned_hit'] + n['fwd_owner_hit']}"
              f" mshr_merged={n['mshr_merged']}"
              f" local_miss+remote={n['local_miss'] + n['remote']}")
    if ref:
        r, _ = parse(ref)
        check("same cycles as reference", v["gpu_tot_sim_cycle"],
              r["gpu_tot_sim_cycle"])
        diffs = [(k, r[k], v[k]) for k in sorted(set(r) & set(v))
                 if r[k] != v[k]]
        for k, a, b in diffs:
            print(f"diff {k}: reference {a}, new {b}")
        bad = [k for k, _, _ in diffs
               if not k.startswith("l2_replica_hits")]
        # Wall-clock and host-side values differ between any two runs.
        bad = [k for k in bad if not re.match(
            r"gpgpu_simulation_rate|gpgpu_silicon_slowdown|"
            r"gpgpu_simulation_time|gpu_total_sim_rate|gpu_sim_rate", k)]
        check("counters equal to reference (except l2_replica_hits)",
              len(bad), 0)
    print("PASS" if not fails else f"FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
