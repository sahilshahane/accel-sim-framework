#!/bin/bash
# Usage: sync_and_build.sh
# Copies this repo's sources and traces to the server ($RREPO; big or private
# files excluded by sync_exclude.txt, including server_password) and the
# server environment (server_env.sh -> $RROOT/env.sh), then builds the
# release simulator there. The server must run the same simulator as the
# local runs it is compared with: by default this refuses when gpgpu-sim has
# uncommitted changes (the server would build them); ALLOW_DIRTY=1 overrides.
source "$(dirname "$0")/common.sh"
G=$REPO/gpu-simulator/gpgpu-sim
if [ -n "$(git -C "$G" status --porcelain --untracked-files=no)" ] && \
   [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo "gpgpu-sim has uncommitted changes; the server would build them." >&2
  echo "Commit or stash them, or set ALLOW_DIRTY=1 on purpose." >&2
  exit 1
fi
echo "local gpgpu-sim: $(git -C "$G" log -1 --format='%h %s')"
rrsync --exclude-from="$HERE/sync_exclude.txt" "$REPO/" "$REMOTE:$RREPO/" || exit 1
rrsync "$HERE/server_env.sh" "$REMOTE:$RROOT/env.sh" || exit 1
# rsync keeps the local modification times, so a source file edited locally
# before the server's last build looks older than its object file and make
# skips it (2026-12-06: the server ran ce3d58d3 code while its source and
# version banner said d92f311f). So rebuild from scratch whenever the synced
# gpgpu-sim commit differs from the one last built. After a new build, still
# validate it: rerun a finished local run there and compare with
# check_counters.py (comparing strings of the binaries does not work: the two
# compilers lay out string constants differently).
stamp=$(git -C "$G" rev-parse HEAD)
rssh "source $RROOT/env.sh
  cd $RREPO
  echo \"server gpgpu-sim: \$(git -C gpu-simulator/gpgpu-sim log -1 --format='%h %s')\"
  [ -f gpu-simulator/build/release/CMakeCache.txt ] ||
    cmake -S gpu-simulator -B gpu-simulator/build/release \$ACCELSIM_CMAKE_ARGS > \$TMPDIR/cmake_config.log 2>&1 ||
    { echo 'configure failed: see '\$TMPDIR/cmake_config.log; exit 1; }
  clean=
  [ \"\$(cat gpu-simulator/build/release/.built_from 2>/dev/null)\" = $stamp ] ||
    { clean=--clean-first; echo 'new gpgpu-sim commit: full rebuild'; }
  cmake --build gpu-simulator/build/release -j32 \$clean > \$TMPDIR/cmake_build.log 2>&1 ||
    { echo 'build failed: see '\$TMPDIR/cmake_build.log; grep -E ' error:|cannot find' \$TMPDIR/cmake_build.log | head; exit 1; }
  echo $stamp > gpu-simulator/build/release/.built_from
  cmake --install gpu-simulator/build/release > \$TMPDIR/cmake_install.log 2>&1
  ls -la gpu-simulator/bin/release/accel-sim.out" || exit 1
