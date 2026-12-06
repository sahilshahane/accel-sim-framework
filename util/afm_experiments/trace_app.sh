#!/bin/bash
# Usage: [KERNELS=<range>] trace_app.sh <bench> <workdir> <command> [args...]
# Traces any CUDA application (not only PolyBench) on GPU 0 with NVBit: runs
# <command> from <workdir> and writes Benchmark/traces/GTX1650/extra/<bench>/
# traces, which run_config.sh finds (runs go to $EXP_ROOT/runs_extra/).
# KERNELS limits tracing to some launches (tracer's DYNAMIC_KERNEL_RANGE,
# e.g. "1-6" or "3"), for iterative apps that would otherwise be too long to
# simulate. The command and range are kept in the trace dir (trace_cmd.txt).
set -e
R=$(cd "$(dirname "$0")/../.." && pwd)
T=$R/util/tracer_nvbit/tracer_tool
b=$1; wd=$2; shift 2
export PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0
d=$R/Benchmark/traces/GTX1650/extra/$b
rm -rf "$d"; mkdir -p "$d"
{ echo "workdir: $wd"; echo "command: $*"; echo "kernels: ${KERNELS:-all}"; } > "$d/trace_cmd.txt"
start=$(date +%s)
( cd "$wd" && exec env TRACES_FOLDER="$d" DYNAMIC_KERNEL_RANGE="${KERNELS:-}" \
    CUDA_INJECTION64_PATH="$T/tracer_tool.so" "$@" > "$d/trace_app.log" 2>&1 ) &
app=$!
# The traced app can spin forever at exit after its last kernel is written
# (seen with b+tree). Once no trace file has changed for IDLE seconds
# (default 300), tracing is over: kill the app and post-process.
IDLE=${IDLE:-300}
while kill -0 $app 2>/dev/null; do
  sleep 10
  last=$(find "$d/traces" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
  if [ -n "$last" ] && [ $(( $(date +%s) - ${last%.*} )) -ge "$IDLE" ]; then
    echo "WATCHDOG: no trace output for ${IDLE}s, killing app (pid $app)" | tee -a "$d/trace_app.log"
    kill $app; sleep 5; kill -9 $app 2>/dev/null || true
  fi
done
wait $app || true
ls "$d"/traces/kernelslist_ctx_* > /dev/null  # fails (set -e) if nothing was traced
"$T/traces-processing/post-traces-processing" "$d/traces" -j 8 > "$d/postproc.log" 2>&1
rm -f "$d"/traces/*.trace "$d"/traces/*.trace.xz "$d/traces/kernelslist"
echo "TRACED $b in $(( $(date +%s) - start ))s, $(du -sh "$d/traces" | cut -f1)"
