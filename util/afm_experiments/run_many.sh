#!/bin/bash
# Usage: run_many.sh <jobs file>
# Each non-empty, non-# line of the jobs file is "<config> <bench> [options...]"
# and is run with run_config.sh, at most $MAX_SIMS (default 4) simulators at
# once: each needs about 2 GB of RAM and this machine has 15 GB.
D=$(cd "$(dirname "$0")" && pwd)
MAX_SIMS=${MAX_SIMS:-4}
while read -r line; do
  [ -z "$line" ] || [ "${line#\#}" != "$line" ] && continue
  while [ $(pgrep -c -x accel-sim.out) -ge $MAX_SIMS ]; do sleep 15; done
  $D/run_config.sh $line &
  sleep 5
done < "$1"
wait
echo "ALL DONE"
