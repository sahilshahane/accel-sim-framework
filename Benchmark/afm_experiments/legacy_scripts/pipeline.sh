#!/bin/bash
# Trace the remaining benchmarks after the running trace job, and start each
# benchmark's sims as soon as its trace is complete (at most 4 benchmarks,
# i.e. 8 simulator processes, at once).
W=/media/sahil/newvolume/polybench-work
TR=/media/sahil/newvolume/accel-sim-framework/Benchmark/traces/GTX1650/polybench
( while pgrep -f "trace.sh correlation" >/dev/null; do sleep 5; done
  $W/trace.sh gemm syrk 2mm syr2k ) &
ready() {  # trace done: kernelslist.g non-empty and no raw .trace.xz left
  local d=$TR/$1/NO_ARGS/traces
  [ -s $d/kernelslist.g ] && ! ls $d/*.trace.xz >/dev/null 2>&1
}
for b in 3mm gemm syrk 2mm syr2k 2DConvolution; do
  until ready $b; do sleep 10; done
  while [ $(pgrep -c -x accel-sim.out) -ge 8 ]; do sleep 10; done
  $W/sim.sh $b &
  sleep 2
done
wait
echo PIPELINE DONE
