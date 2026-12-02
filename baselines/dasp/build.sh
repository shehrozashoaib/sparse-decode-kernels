#!/usr/bin/env bash
# DASP (SC'23) fp16 SpMV, official sources, sm_89 with CUDA 12.4 (the Makefile hardcodes cuda-12.0/gcc-12.2/sm_80; only the
# toolchain path and arch change). Also builds make_mtx (ours), which writes our matrices as pattern .mtx for DASP's reader.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
cd "$HERE/DASP"
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -m64 -gencode arch=compute_89,code=sm_89 src/main_f16.cu -o spmv_half \
    -Xcompiler -fopenmp-simd -lineinfo -lcusparse -lcublas -L$CUDA/lib -Xlinker -rpath=$CUDA/lib
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/../common" -o "$HERE/make_mtx" "$HERE/make_mtx.cu" \
    -L$CUDA/lib -lcublas -L/usr/lib/x86_64-linux-gnu -lnvidia-ml -Xlinker -rpath=$CUDA/lib
echo "built $HERE/DASP/spmv_half and $HERE/make_mtx"
