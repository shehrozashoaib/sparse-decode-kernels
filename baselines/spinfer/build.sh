#!/usr/bin/env bash
# Builds the official SpInfer library (libSpMM_API.so, already targets sm_89) and our cold-L2 driver.
# Only change to the official build: CUDA 12.4 toolkit path (Makefile hardcodes /usr/local/cuda = 11.7 here).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
INC=$CUDA/targets/x86_64-linux/include
make -C "$HERE/SpInfer/build" SMS=89 CUDA_PATH=$CUDA "INCLUDES=-I$INC" -j 2>&1 | grep -v "^ptxas info\|bytes stack frame\|Used .* registers\|Compiling entry\|^$" || true
test -f "$HERE/SpInfer/build/libSpMM_API.so"
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/SpInfer/build" -I"$HERE/SpInfer/kernel_benchmark" -I"$HERE/../common" \
    -o "$HERE/bench_spinfer" "$HERE/bench_spinfer.cu" \
    -L"$HERE/SpInfer/build" -lSpMM_API -L$CUDA/lib -lcublas -L/usr/lib/x86_64-linux-gnu -lnvidia-ml \
    -Xlinker -rpath="$HERE/SpInfer/build" -Xlinker -rpath=$CUDA/lib
echo "built $HERE/bench_spinfer"
