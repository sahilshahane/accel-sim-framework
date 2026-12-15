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
| `cd0_t<T>_w<W>` | `-l2_replication_enabled 1 -l2_replication_invalidate 1 -l2_replication_cooldown 0 -l2_replication_threshold <T> -l2_replication_window <W>`, T in {2, 4, 6, 8, 12}, W in {1000 (`1k`), 10000 (`10k`), 100000 (`100k`)}: 15 configs, e.g. `cd0_t6_w10k` | Cooldown-0 sweep (added 2026-12-15): a dropped replica may be made again at once; threshold x window grid. Jobs: `jobs_cd0_sweep.txt` (all 22 benchmarks), run on the server with d92f311f |
| `cd0_t<T>_winf` | `-l2_replication_enabled 1 -l2_replication_invalidate 1 -l2_replication_cooldown 0 -l2_replication_threshold <T> -l2_replication_window 4294967295`, T in {2, 4, 8, 16, 32, 64}: 6 configs | Infinite window (added 2026-12-15): 4294967295 is the option's maximum, far above any run (at most ~1.2M cycles), so the count never resets: a line replicates after T forwarded reads over the whole run. Thresholds up to 64 because `afm` averages 5-50 forwarded reads per migrated line on the benchmarks replication helps (110-210 on fdtd2d, hotspot, streamcluster). Jobs: `jobs_cd0_winf.txt` (all 22 benchmarks), server, d92f311f |

## Workloads

| Suite | Benchmarks | Size | Trace dir |
|---|---|---|---|
| Rodinia 2.0 (`rodinia_2.0-ft`) | backprop, bfs, heartwall, hotspot, lud, nn, nw, pathfinder, srad_v2, streamcluster | stock arguments | `Benchmark/traces/GTX1650/rodinia_2.0-ft` |
| PolyBench/GPU 1.0 | 2mm, 3mm, gemm, syrk, syr2k | N = 256 (reduced from 512-2048) | `Benchmark/traces/GTX1650/polybench` |
| PolyBench/GPU 1.0 | 2DConvolution, atax, mvt | stock (4096) | same |
| PolyBench/GPU 1.0 | covariance, correlation | M = N = 512 (reduced from 2048) | same |
| PolyBench/GPU 1.0 | 3DConvolution | NI = 64 planes (reduced from 256), NJ = NK = 256: 62 launches of 256 thread blocks | same (traced 2026-12-06) |
| PolyBench/GPU 1.0 | fdtd2d | NX = NY = 512 (reduced from 2048), tmax = 20 (from 500): 60 launches of 1,024 thread blocks | same (traced 2026-12-06) |

Sources with the size changes: `polybench_src/CUDA/src/*.cu`; binaries: `bin/`.

### Other suites (added 2026-12-06, `runs_extra/`)

Chosen because each keeps a read-only structure in L2 that thread blocks on
both partitions read (the pattern replication targets); all stock sources
from `gpu-app-collection`, built for sm_75 into `bin/`, stock inputs from
`gpu-app-collection/data_dirs`. Traced with `util/afm_experiments/trace_app.sh`
(the command and kernel range are kept in each trace dir's `trace_cmd.txt`).
Jobs: `jobs_extra.txt` (`afm`, `repl`, `thr6`, `thr8`).

| Benchmark | Source | Input | Kernels traced | Shared read-only data |
|---|---|---|---|---|
| b+tree | Rodinia 3.1 | `mil.txt` (1M keys, 16 MB tree), `command.txt` | all 2 (findRangeK 6,000 blocks; findK 10,000 blocks) | upper tree levels, read by every query |
| spmv | Parboil (cuda, JDS) | large: Dubcova3 (146K rows, 62 MB) | 1-10 of 50 identical launches, 765 blocks each | dense vector `x` (586 KB) |
| pagerank_spmv | Pannotia (pull-based) | coAuthorsDBLP (299K vertices, 1.96M edges) | 3-6 (2 iterations: spmv_csr_scalar + pagerank2), 4,673 blocks each | rank vector (rewritten by pagerank2 between iterations) |
| sgemm | Parboil (cuda, shared-memory tiled) | medium (1024 x 992 x 1056) | the single launch, 528 blocks | A and B tiles, read by every block in a row/column |

**Server build fix (2026-12-07 00:10).** Until then the server binary ran
older replication code (ce3d58d3-equivalent, without the d92f311f counters)
although its source and version banner said d92f311f: rsync keeps local
modification times, so make skipped the updated sources.
`sync_and_build.sh` now rebuilds from scratch when the gpgpu-sim commit
changes. The rebuilt binary was validated with `check_counters.py` (PASS:
same cycles and counters): `repl` hotspot against the local
`runs_validation` reference, and `thr6` 3DConvolution against the earlier
server run, which shows the earlier server runs (3DConvolution, fdtd2d, all
configs) are valid; they only lack the d92f311f counters. The first 7
finished runs of these new benchmarks (old binary) are kept in
`archive_server_oldbuild/runs_extra/`; all 16 were rerun with the fixed
binary into `runs_extra/`.

Considered and not run (expected no replication effect, so not worth the
simulation time): Rodinia kmeans (centroids in `__constant__` memory, features
streamed), Pannotia push pagerank (shared ranks written with atomics),
XSBench (random lookups, nearly every line read once), Parboil lbm
(streaming).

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

## Counters reruns (2026-12-07)

The 18 PolyBench/GPU and Rodinia benchmarks (10 Rodinia, 2mm, 3mm, gemm,
syrk, syr2k, 2DConvolution, 3DConvolution, fdtd2d) were simulated for `afm`,
`repl`, `thr6`, `thr8` before the d92f311f counters build (or, for
3DConvolution and fdtd2d, by the old server binary), so their logs lack load
latency by path, link traffic by kind and the replica lifecycle counters.
All 72 were rerun on the server with d92f311f, same config names and options
(`jobs_counters_rerun.txt`, `FORCE=1`), fetched into `staging_counters/`, and
each checked against its old log with `check_counters.py` (same cycles and
counters). The old logs are kept in `archive_precounters/` (same layout); the
reruns replace them in `runs/` and `runs_rodinia/`.

Then the threshold-sweep runs (`thr2`, `thr16`, `win100k`; gemm and 2mm)
were rerun the same way (`jobs_counters_rerun_sweep.txt`). `wu4` and `wu6`
stay on ce3d58d3 (no more write-update runs); their results are the same
simulation, only without the d92f311f counters.
`staging_counters/` was deleted after the swap: every run left in it was
byte-identical to the one in place, except a server `wu4` bfs run from the
old server binary (same cycles and counters as the local one,
check_counters PASS), kept in `archive_server_oldbuild/runs_rodinia/wu4/bfs`.
