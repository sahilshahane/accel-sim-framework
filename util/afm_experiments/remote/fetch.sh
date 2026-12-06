#!/bin/bash
# Usage: fetch.sh [local EXP_ROOT, default Benchmark/afm_experiments]
# Copies every FINISHED run on the server ($RRESULTS/runs*/<config>/<bench>,
# whole directory: out.log, perf counters, configs) into the same place in
# the local EXP_ROOT. Results are kept locally; the server copy is scratch.
# A run that already finished locally is never overwritten (prints SKIP).
# Unfinished server runs are not copied. Then rebuild the local table with
# util/afm_experiments/summarize_all.py.
source "$(dirname "$0")/common.sh"
LOCAL=${1:-$REPO/Benchmark/afm_experiments}
done_list=$(rssh "cd $RRESULTS 2>/dev/null && grep -l 'exit detected' runs*/*/*/out.log 2>/dev/null" |
            sed 's|/out.log$||')
n=0
for d in $done_list; do
  if grep -qs "exit detected" "$LOCAL/$d/out.log"; then
    echo "SKIP $d (already finished locally)"; continue
  fi
  mkdir -p "$LOCAL/$d"
  rrsync "$REMOTE:$RRESULTS/$d/" "$LOCAL/$d/" && n=$((n + 1)) && echo "fetched $d"
done
echo "$n runs fetched into $LOCAL"
