# Experiment configurations

All runs: Accel-Sim trace-driven, config `SM80_A100_AFM` (gpgpusim.config +
trace.config, copied into every run directory), simulator built from
gpgpu-sim `afm` branch at **ce3d58d3** ("feat: invalidate-on-write option for
L2 replicas"), no local changes. Traces recorded on a GTX 1650 (NVBit, tracer
v6). Every `out.log` also echoes the full option list at its top.

Run logs: `runs/<config>/<bench>/out.log` (PolyBench) and
`runs_rodinia/<config>/<bench>/out.log` (Rodinia).
One summary table of every run: `all_runs.csv` (`summarize_all.py`).

Scripts (canonical copies, in the repo): `util/afm_experiments/`
(`run_config.sh`, `run_many.sh`, `trace.sh`, `summarize_all.py`); workflow and
metric definitions: `.claude/rules/afm-experiments.md`. `legacy_scripts/` holds
the originals used for the first 2026-12-06 runs. Runs made with
`run_config.sh` also store their extra options in `extra_options.txt`.

| Config | Options on top of SM80_A100_AFM | Meaning |
|---|---|---|
| `afm` | none | AFM baseline (migration on, replication off) |
| `repl` | `-l2_replication_enabled 1 -l2_replication_invalidate 1 -l2_replication_cooldown 100000` | Replication, invalidate-on-write, cooldown 100K, threshold 4 (default), window 10K (default) |
| `thr2` | `repl` + `-l2_replication_threshold 2` | Replicate after 2 forwarded reads |
| `thr6` | `repl` + `-l2_replication_threshold 6` | Replicate after 6 forwarded reads (added 2026-12-06, between the 4 and 8 trade-off) |
| `thr8` | `repl` + `-l2_replication_threshold 8` | Replicate after 8 forwarded reads |
| `thr16` | `repl` + `-l2_replication_threshold 16` | Replicate after 16 forwarded reads |
| `win100k` | `repl` + `-l2_replication_window 100000` | Count forwarded reads over 100K cycles instead of 10K |

## Workloads

| Suite | Benchmarks | Size | Trace dir |
|---|---|---|---|
| Rodinia 2.0 (`rodinia_2.0-ft`) | backprop, bfs, heartwall, hotspot, lud, nn, nw, pathfinder, srad_v2, streamcluster | stock arguments | `Benchmark/traces/GTX1650/rodinia_2.0-ft` |
| PolyBench/GPU 1.0 | 2mm, 3mm, gemm, syrk, syr2k | N = 256 (reduced from 512-2048) | `Benchmark/traces/GTX1650/polybench` |
| PolyBench/GPU 1.0 | 2DConvolution, atax, mvt | stock (4096) | same |
| PolyBench/GPU 1.0 | covariance, correlation | M = N = 512 (reduced from 2048) | same |

Sources with the size changes: `polybench_src/CUDA/src/*.cu`; binaries: `bin/`.

## Runs that were stopped on purpose (incomplete logs)

covariance, atax, mvt (`afm` and `repl`): these launch 2-16 thread blocks,
which all land on SMs 0-15 = partition 0 (`-gpgpu_chiplet_interleave 0`:
partition = cluster / 49), so no line is read by both partitions and
replication cannot act. Stopped to free CPU. correlation was traced but not
simulated for the same reason.

## Coverage (2026-12-06)

`afm`, `repl`, `thr6`, `thr8`: all 10 Rodinia and the 6 two-partition PolyBench
kernels (2mm, 3mm, gemm, syrk, syr2k, 2DConvolution). `thr2`, `thr16`,
`win100k`: gemm and 2mm only (threshold sweep). Rodinia `repl` matches the
2026-12-05 numbers on slide 13 of afm_replication_slides.pptx.
