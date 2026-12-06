#!/bin/bash
# Runs the sweep, at most 4 simulators at a time (about 2 GB each).
W=/media/sahil/newvolume/polybench-work
jobs_list=(
  "thr8 gemm -l2_replication_threshold 8"
  "thr16 gemm -l2_replication_threshold 16"
  "thr2 gemm -l2_replication_threshold 2"
  "win100k gemm -l2_replication_window 100000"
  "thr8 2mm -l2_replication_threshold 8"
  "thr16 2mm -l2_replication_threshold 16"
  "thr2 2mm -l2_replication_threshold 2"
  "win100k 2mm -l2_replication_window 100000"
)
for j in "${jobs_list[@]}"; do
  while [ $(pgrep -c -x accel-sim.out) -ge 4 ]; do sleep 15; done
  $W/variant.sh $j &
  sleep 5
done
wait
echo SWEEP DONE
