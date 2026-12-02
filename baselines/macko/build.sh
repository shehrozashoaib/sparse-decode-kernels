#!/usr/bin/env bash
# MACKO-SpMV (header-only kernels + CPU compressor from the repo) + our cold-L2 driver, sm_89, CUDA 12.4. No source patches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/../common" -I"$HERE/macko_spmv/src/macko_spmv/cuda" \
    -o "$HERE/bench_macko" "$HERE/bench_macko.cu" -L$CUDA/lib -lcublas -L/usr/lib/x86_64-linux-gnu -lnvidia-ml -Xlinker -rpath=$CUDA/lib
echo "built $HERE/bench_macko"
