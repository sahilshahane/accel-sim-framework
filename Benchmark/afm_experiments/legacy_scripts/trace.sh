#!/bin/bash
# Usage: trace.sh <bench> [<bench> ...]   traces bin/<bench> on GPU 0
set -e
R=/media/sahil/newvolume/accel-sim-framework
T=$R/util/tracer_nvbit/tracer_tool
W=/media/sahil/newvolume/polybench-work
export PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0
for b in "$@"; do
  d=$R/Benchmark/traces/GTX1650/polybench/$b/NO_ARGS
  rm -rf $d; mkdir -p $d; cd $d
  start=$(date +%s)
  TRACES_FOLDER=$d CUDA_INJECTION64_PATH=$T/tracer_tool.so $W/bin/$b > trace_app.log 2>&1
  $T/traces-processing/post-traces-processing $d/traces -j 8 > postproc.log 2>&1
  rm -f $d/traces/*.trace $d/traces/*.trace.xz $d/traces/kernelslist
  echo "TRACED $b in $(( $(date +%s) - start ))s, $(du -sh $d/traces | cut -f1)"
done
