# Source before building or running Accel-Sim on this server:
#   source /home/protectdr/neel/env.sh
# Everything we create lives under /home/protectdr/neel: never write outside it
# and never use sudo (shared machine).
N=/home/protectdr/neel
export HOME=$N/home TMPDIR=$N/tmp
# cmake/bison/flex are user installs in ~protectdr/.local (used read-only).
export PYTHONUSERBASE=/home/protectdr/.local
# CUDA 12.8 subset (nvcc + headers + libcudart) copied from the laptop; the
# server has no CUDA toolkit and no GPU (simulation needs neither).
export CUDA_INSTALL_PATH=$N/cuda-12.8
export PATH=$N/cuda-12.8/bin:/home/protectdr/.local/bin:$PATH
# Headers missing on the server (no -dev packages, no sudo), copied from the
# laptop (also Ubuntu 24.04): zstd*.h, GL/ (CMake requires OpenGL; no GL code
# is compiled, OpenGL support comes only with OpenCL, which is off) and
# python3.12 (pybind11 bindings, always built).
export CPLUS_INCLUDE_PATH=$N/deps/include C_INCLUDE_PATH=$N/deps/include
# Unversioned links in $N/deps/lib to the system runtimes: libzstd.so (trace
# reader, zstd 1.5.5; headers in $N/deps/include) and libGL.so (accel-sim.out
# links -lGL, gpu-simulator/CMakeLists.txt, though no GL code is compiled).
export LIBRARY_PATH=$N/deps/lib CMAKE_LIBRARY_PATH=$N/deps/lib
export ACCELSIM_CMAKE_ARGS="-DOPENGL_INCLUDE_DIR=$N/deps/include -DOPENGL_opengl_LIBRARY=/lib/x86_64-linux-gnu/libOpenGL.so.0 -DOPENGL_glx_LIBRARY=/lib/x86_64-linux-gnu/libGLX.so.0 -DPython_EXECUTABLE=/usr/bin/python3 -DPython_INCLUDE_DIR=$N/deps/include/python3.12"
mkdir -p $HOME $TMPDIR
cd $N/accel-sim-framework && source ./gpu-simulator/setup_environment.sh > $TMPDIR/setup_env.log 2>&1
