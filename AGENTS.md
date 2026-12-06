# Notes for agents working in this repository

Project rules for Claude Code sessions are in `.claude/rules/` (loaded
automatically). The AFM / L2 replication experiment workflow (naming configs,
where outputs go, metric definitions, graphs) is in
`.claude/rules/afm-experiments.md`; read it before running experiments.

## Remote simulation server

Simulations can run on a shared server with far more capacity than the local
machine (local: 15 GB RAM, about 4 simulators at once).

| | |
|---|---|
| Host | `protectdr@ranking.cse.iitb.ac.in` |
| Password | in the repo file `server_password` (gitignored: never commit it, never print it, never copy it to the server) |
| Hardware | AMD EPYC 9654, 96 cores / 192 threads, 251 GB RAM, **no swap**, no GPU, no CUDA (measured 2026-12-06) |
| Our root | `/home/protectdr/neel` |

### Rules (from the user; they always apply)

1. **Everything we create lives under `/home/protectdr/neel`**: builds,
   copies of CUDA and headers, tools, temp files, logs, results. Never create,
   change or delete anything outside it, and **never use sudo**, even though
   the account has it. `server_env.sh` points `HOME` and `TMPDIR` into
   `neel` so tools cannot write elsewhere.
2. **The server is for running simulations only. Results are stored on this
   (local) machine**: copy every finished run back with `fetch.sh` into
   `Benchmark/afm_experiments/runs*/<config>/<bench>/`, exactly where local
   runs go, then make tables and graphs locally. Outputs on the server are
   scratch.
3. **It is shared** (other users, a PostgreSQL server using ~32 GB, no swap:
   running out of memory kills processes). Each simulator needs about 2 GB and
   one core; default cap 64 simulators (~128 GB; raised from 40 by the user on
   2026-12-07 after measuring 190 GB free and a near-idle server: 64 leaves
   ~30 cores and ~60 GB for others). Do not raise it further without the
   user's approval.
4. **Same simulator on both machines.** Results are only comparable if the
   server builds the same gpgpu-sim source as the local runs used.
   `sync_and_build.sh` refuses when local gpgpu-sim has uncommitted changes
   (override with `ALLOW_DIRTY=1` only on purpose). Validate a new server
   build by rerunning a few finished local runs and comparing cycle counts.

### How to use it (from the repo root on the local machine)

Scripts are in `util/afm_experiments/remote/`; all read `common.sh` (host,
paths, password handling via `SSH_ASKPASS` + `askpass.sh`).

```bash
R=util/afm_experiments/remote
$R/sync_and_build.sh            # copy sources + traces, build on the server
# write a jobs file (same format as for local run_many.sh), after adding
# every new config to Benchmark/afm_experiments/CONFIGS.md:
#   <config> <bench> [simulator options...]
$R/run.sh jobs.txt [max_sims]   # start, detached; default 64 simulators
$R/status.sh                    # running simulators, load, job log summary
$R/fetch.sh                     # copy finished runs back (never overwrites a
                                # finished local run)
python3 util/afm_experiments/summarize_all.py explanations/graphs/data/all_runs.csv
```

Benchmarks: any name with a trace under `Benchmark/traces/GTX1650/`
(`rodinia_2.0-ft/<bench>-rodinia-2.0-ft/...` or `polybench/<bench>/NO_ARGS`).
New traces must be made locally on the GPU (`util/afm_experiments/trace.sh`)
and synced with `sync_and_build.sh`; the server has no GPU.

### Server layout (`/home/protectdr/neel`)

| Path | Content |
|---|---|
| `env.sh` | Copy of `util/afm_experiments/remote/server_env.sh`; `source` it before any build or run |
| `accel-sim-framework/` | Synced copy of this repo (no run logs, no `server_password`) |
| `cuda-12.8/` | CUDA 12.8 subset from the local machine (`nvcc`, headers, `libcudart`): enough to build the simulator |
| `deps/include`, `deps/lib` | Headers missing on the server (GL, Python 3.12, zstd) and links to the system `libGL`/`libzstd` runtimes |
| `results/` | `EXP_ROOT` for server runs (scratch; fetch back) |
| `jobs/`, `logs/` | Jobs files and logs of `run.sh` |
| `home/`, `tmp/` | `HOME` and `TMPDIR` while our commands run |

### Why the build needs the extra pieces

The server has the compilers but none of the development packages, and we
must not install packages. `server_env.sh` documents each workaround: CUDA
from the local install (CMake `find_package(CUDAToolkit)`), GL headers
(CMake requires OpenGL and `accel-sim.out` links `-lGL`, though no GL code is
compiled), Python 3.12 headers (pybind11 bindings are always built), zstd
headers (trace reader). `cmake`, `bison` and `flex` come from
`~protectdr/.local` (used read-only, via `PYTHONUSERBASE`).

### History

- 2026-12-06: set up; server copy of gpgpu-sim built at clean `ce3d58d3`
  (the local working tree's uncommitted counters work was stashed in the
  server copy as `stash@{0}`, so the server matched the local release binary
  used for all runs that day). Validated: `afm` pathfinder, `repl` hotspot,
  `wu4` bfs and `thr6` gemm give cycle counts identical to the local runs
  (33,883 / 56,658 / 164,210 / 155,725); the server ran gemm in 5.7 min vs
  ~12.5 min locally.
