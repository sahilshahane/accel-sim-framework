# Experiment configurations

All runs: Accel-Sim trace-driven, config `SM80_A100_AFM` (gpgpusim.config +
trace.config, copied into every run directory), simulator built from
gpgpu-sim `afm` branch at **ce3d58d3** ("feat: invalidate-on-write option for
L2 replicas"), no local changes; runs started after 2026-12-06 23:03 use
d92f311f (same simulation, more counters: see the end of this file). Traces recorded on a GTX 1650 (NVBit, tracer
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
| `wu4` | `-l2_replication_enabled 1 -l2_replication_invalidate 0 -l2_replication_cooldown 100000` (threshold 4, default) | Same as `repl` but **Write-Update** coherence. Added 2026-12-06: at threshold 4 bfs replicates written lines, so it shows the write-update cost on a second benchmark. |
| `wu6` | `-l2_replication_enabled 1 -l2_replication_invalidate 0 -l2_replication_cooldown 100000 -l2_replication_threshold 6` | Same as `thr6` but **Write-Update** coherence (owner updates home's replica before each write). Added 2026-12-06 to compare coherence policies against the best Invalidate-on-Write config. |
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

## Interrupted and rerun

`wu4` 2mm, 3mm, syrk: interrupted at ~22:30 on 2026-12-06 when the Claude
session running them exited (syr2k and 2DConvolution had not started). All
five were rerun from scratch with the same release binary (ce3d58d3, built
14:56) via `jobs_wu4_resume.txt`; the logs in `runs/wu4/` are the reruns.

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

## Counters build and validation runs (2026-12-06)

A gpgpu-sim build with more statistics (owner-nack reasons, replica
trigger/cancel/drop reasons, dead/released replicas, chiplet-link traffic by
kind, load latency by L2 path; see `.claude/rules/afm-experiments.md`) is
gpgpu-sim **d92f311f**. It only adds counters: it reproduces the reference
runs cycle for cycle. Installed to `bin/release/accel-sim.out` on 2026-12-06
23:03 (the ce3d58d3 binary is kept as `bin/release/accel-sim.out.ce3d58d3`).
Runs started before then used ce3d58d3; a run's `out.log` has
`l2_read_path[` lines only if it used d92f311f.

`runs_validation/<config>/<bench>/` holds its runs of existing configs,
each checked with `util/afm_experiments/check_counters.py <out.log>
<reference out.log>` (same cycles and counters, plus counter identities):
Rodinia `repl` bfs, srad_v2, hotspot, nn, heartwall, streamcluster; `afm`
hotspot, gemm; PolyBench `repl` and `thr6` gemm (explicit options: the
PolyBench `repl`/`thr6` runs predate `extra_options.txt`). `wucheck`
(write-update, `-l2_replication_check 1`, forced test drops) has no
reference: hotspot (threshold 2, cooldown 1000, drop period 3000) and
srad_v2 (threshold 6, cooldown 100K, drop period 5000).
