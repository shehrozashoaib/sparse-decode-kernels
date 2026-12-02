#!/usr/bin/env bash
# cuSPARSE CSR SpMM harness (ours; kernels are NVIDIA's). CUDA 12.4 toolkit from anaconda base.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/../common" \
    -o "$HERE/bench_cusparse" "$HERE/bench_cusparse.cu" -L$CUDA/lib -lcusparse -lcublas -L/usr/lib/x86_64-linux-gnu -lnvidia-ml \
    -Xlinker -rpath=$CUDA/lib
echo "built $HERE/bench_cusparse"
