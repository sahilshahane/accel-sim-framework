#!/bin/bash
# Start each benchmark's AFM + replication sims, in order, keeping at most
# 4 simulator processes (about 2 GB each) running.
W=/media/sahil/newvolume/polybench-work
for b in "$@"; do
  while [ $(pgrep -c -x accel-sim.out) -gt 2 ]; do sleep 15; done
  $W/sim.sh $b &
  sleep 5
done
wait
echo QUEUE DONE
