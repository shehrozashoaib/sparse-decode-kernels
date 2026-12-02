#!/usr/bin/env bash
# Builds the official Flash-LLM SpMM library (libSpMM_API.so) for sm_89 and our cold-L2 driver.
# No GPU needed. The only change to the official build: arch 80 -> 89 and the CUDA 12.4 toolkit path
# (the Makefile hardcodes /usr/local/cuda, which is 11.7 on this machine and cannot target sm_89).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA=/home/shehroz/anaconda3
INC=$CUDA/targets/x86_64-linux/include
make -C "$HERE/flash-LLM/build" SMS=89 CUDA_PATH=$CUDA "INCLUDES=-I$INC" -j 2>&1 | grep -v "^ptxas info\|bytes stack frame\|Used .* registers\|Compiling entry\|^$" || true
test -f "$HERE/flash-LLM/build/libSpMM_API.so"
# our driver (harness only: calls the official API + official reformatting tool)
$CUDA/bin/nvcc -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin -O3 -std=c++17 -arch=sm_89 -I"$HERE/flash-LLM/build" -I"$HERE/../common" \
    -o "$HERE/bench_flashllm" "$HERE/bench_flashllm.cu" \
    -L"$HERE/flash-LLM/build" -lSpMM_API -L$CUDA/lib -lcublas -L/usr/lib/x86_64-linux-gnu -lnvidia-ml \
    -Xlinker -rpath="$HERE/flash-LLM/build" -Xlinker -rpath=$CUDA/lib
echo "built $HERE/bench_flashllm"
