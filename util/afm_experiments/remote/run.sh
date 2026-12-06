#!/bin/bash
# Usage: run.sh <jobs file> [max parallel simulators, default 64]
# Starts util/afm_experiments/run_many.sh on the server with the given jobs
# file (lines "<config> <bench> [options]", as for local runs; record every
# config in Benchmark/afm_experiments/CONFIGS.md first). The run is detached
# (survives the ssh connection); outputs go to $RRESULTS/runs*/<config>/<bench>
# on the server. Watch it with status.sh, then copy results back with
# fetch.sh. FORCE=1 (in the local environment) reruns finished server runs.
# Cap: ~2 GB RAM and one core per simulator; the server is shared
# (251 GB, 96 cores, no swap), keep the default unless told otherwise.
source "$(dirname "$0")/common.sh"
JOBS=$1; MAX=${2:-64}
[ -f "$JOBS" ] || { echo "usage: run.sh <jobs file> [max sims]" >&2; exit 1; }
name=$(basename "$JOBS" .txt)-$(date +%Y%m%d-%H%M%S)
rssh "mkdir -p $RROOT/jobs $RROOT/logs $RRESULTS" || exit 1
rrsync "$JOBS" "$REMOTE:$RROOT/jobs/$name.txt" || exit 1
rssh "source $RROOT/env.sh
  export EXP_ROOT=$RRESULTS MAX_SIMS=$MAX FORCE=${FORCE:-0}
  setsid nohup $RREPO/util/afm_experiments/run_many.sh $RROOT/jobs/$name.txt \
    > $RROOT/logs/$name.log 2>&1 < /dev/null &
  echo \"started: log $RROOT/logs/$name.log (max $MAX simulators)\""
