#!/usr/bin/env bash
# Builds libsputnik.so for sm_89 (CUDA 12.4 from anaconda base; glog from anaconda base) and our cold-L2 driver.
# Patch to the official repo (see NOTES.md): cmake/Dependencies.cmake links the shared cudart/cublas/cusparse/cublasLt
# instead of the *_static archives, which this toolkit install does not ship.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
SRC=$HERE/sputnik
if [ ! -f "$SRC/build/sputnik/libsputnik.so" ]; then
  mkdir -p "$SRC/build" && cd "$SRC/build"
  cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF -DCUDA_ARCHS="89" \
    -DGLOG_ROOT_DIR=$CUDA -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc \
    -DCMAKE_CUDA_FLAGS="-Xcompiler -B/usr/bin -I$CUDA/include" -DCMAKE_CXX_FLAGS="-I$CUDA/include" \
    -DCMAKE_EXE_LINKER_FLAGS="-B/usr/bin" -DCMAKE_SHARED_LINKER_FLAGS="-B/usr/bin" -DCMAKE_BUILD_RPATH="$CUDA/lib"
  make -j16
fi
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/../common" -I"$SRC" \
    -o "$HERE/bench_sputnik" "$HERE/bench_sputnik.cu" -L"$SRC/build/sputnik" -lsputnik -L$CUDA/lib -lcublas -lglog \
    -L/usr/lib/x86_64-linux-gnu -lnvidia-ml -Xlinker -rpath="$SRC/build/sputnik" -Xlinker -rpath=$CUDA/lib
echo "built $HERE/bench_sputnik"
