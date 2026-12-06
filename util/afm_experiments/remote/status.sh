#!/bin/bash
# Usage: status.sh
# Shows our simulators running on the server, server load and memory, and the
# tail of each job log (run.sh writes them to $RROOT/logs).
source "$(dirname "$0")/common.sh"
rssh "echo \"our simulators running: \$(pgrep -c -f '^$RREPO/gpu-simulator/bin/release/accel-sim.out')\"
  uptime; free -g | head -2
  for f in \$(ls -t $RROOT/logs/*.log 2>/dev/null | head -5); do
    echo \"== \$f: \$(grep -c 'exit=0' \$f) ok, \$(grep -c 'exit=[^0]' \$f) failed, \$(grep -c 'ALL DONE' \$f) done\"
    grep 'exit=[^0]' \$f | head -3
  done"
