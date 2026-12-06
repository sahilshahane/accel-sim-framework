#!/bin/bash
# Usage: variant.sh <name> <bench> [extra options]: replication run (invalidate,
# cooldown 100K) with extra options, logged under runs/<name>/<bench>.
R=/media/sahil/newvolume/accel-sim-framework
W=/media/sahil/newvolume/polybench-work
v=$1; b=$2; shift 2
t=$R/Benchmark/traces/GTX1650/polybench/$b/NO_ARGS/traces
cd $R && source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
d=$W/runs/$v/$b; rm -rf $d; mkdir -p $d
cp $R/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM80_A100_AFM/gpgpusim.config \
   $R/gpu-simulator/configs/tested-cfgs/SM80_A100_AFM/trace.config $d/
start=$(date +%s)
( cd $d && $R/gpu-simulator/bin/release/accel-sim.out -trace $t/kernelslist.g \
    -config gpgpusim.config -config trace.config -l2_replication_enabled 1 \
    -l2_replication_invalidate 1 -l2_replication_cooldown 100000 "$@" > out.log 2>&1 )
echo "SIM $v $b exit=$? $(( $(date +%s) - start ))s cycles=$(grep gpu_tot_sim_cycle $d/out.log | tail -1 | cut -d= -f2)"
