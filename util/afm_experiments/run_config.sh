#!/bin/bash
# Usage: run_config.sh <config> <bench> [simulator options...]
# Simulates one benchmark under one named configuration: SM80_A100_AFM plus the
# given options (pass every option the config needs; nothing is implied).
# The log goes to $EXP_ROOT/runs/<config>/<bench>/out.log (PolyBench) or
# $EXP_ROOT/runs_rodinia/<config>/<bench>/out.log (Rodinia) or
# $EXP_ROOT/runs_extra/<config>/<bench>/out.log (other suites, traced with
# trace_app.sh into Benchmark/traces/GTX1650/extra/<bench>). Record what
# <config> means in $EXP_ROOT/CONFIGS.md before running it.
R=$(cd "$(dirname "$0")/../.." && pwd)
EXP_ROOT=${EXP_ROOT:-$R/Benchmark/afm_experiments}
cfg=$1; b=$2; shift 2
TR=$R/Benchmark/traces/GTX1650
if [ -d "$TR/polybench/$b" ]; then
  t=$TR/polybench/$b/NO_ARGS/traces; d=$EXP_ROOT/runs/$cfg/$b
elif [ -d "$TR/extra/$b" ]; then
  t=$TR/extra/$b/traces; d=$EXP_ROOT/runs_extra/$cfg/$b
else
  t=$(ls -d $TR/rodinia_2.0-ft/$b-rodinia-2.0-ft/*/traces 2>/dev/null | head -1)
  d=$EXP_ROOT/runs_rodinia/$cfg/$b
fi
[ -f "$t/kernelslist.g" ] || { echo "no trace for $b" >&2; exit 1; }
# Never overwrite a finished run: results of every configuration are kept for
# later comparison. Use a new config name, or FORCE=1 to redo this one.
if grep -qs "exit detected" $d/out.log && [ "${FORCE:-0}" != 1 ]; then
  echo "SKIP $cfg $b: finished run exists in $d (FORCE=1 to redo)" >&2
  exit 0
fi
cd $R && source ./gpu-simulator/setup_environment.sh >/dev/null 2>&1
rm -rf $d; mkdir -p $d
cp $R/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM80_A100_AFM/gpgpusim.config \
   $R/gpu-simulator/configs/tested-cfgs/SM80_A100_AFM/trace.config $d/
echo "$*" > $d/extra_options.txt
start=$(date +%s)
( cd $d && $R/gpu-simulator/bin/release/accel-sim.out -trace $t/kernelslist.g \
    -config gpgpusim.config -config trace.config "$@" > out.log 2>&1 )
rc=$?
echo "SIM $cfg $b exit=$rc $(( $(date +%s) - start ))s cycles=$(grep gpu_tot_sim_cycle $d/out.log | tail -1 | cut -d= -f2)"
