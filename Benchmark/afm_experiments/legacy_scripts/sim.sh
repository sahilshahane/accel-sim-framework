#!/bin/bash
# Usage: sim.sh <bench> : runs AFM baseline and AFM+replication (invalidate,
# cooldown 100K) in parallel on the polybench trace of <bench>.
R=/media/sahil/newvolume/accel-sim-framework
W=/media/sahil/newvolume/polybench-work
b=$1
t=$R/Benchmark/traces/GTX1650/polybench/$b/NO_ARGS/traces
cd $R && source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
run() {  # run <variant> <extra options...>
  local v=$1; shift
  local d=$W/runs/$v/$b; rm -rf $d; mkdir -p $d
  cp $R/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM80_A100_AFM/gpgpusim.config \
     $R/gpu-simulator/configs/tested-cfgs/SM80_A100_AFM/trace.config $d/
  local start=$(date +%s)
  ( cd $d && $R/gpu-simulator/bin/release/accel-sim.out -trace $t/kernelslist.g \
      -config gpgpusim.config -config trace.config "$@" > out.log 2>&1 )
  local rc=$?
  echo "SIM $v $b exit=$rc $(( $(date +%s) - start ))s cycles=$(grep gpu_tot_sim_cycle $d/out.log | tail -1 | cut -d= -f2)"
}
run afm &
run repl -l2_replication_enabled 1 -l2_replication_invalidate 1 -l2_replication_cooldown 100000 &
wait
