#!/usr/bin/env bash
# Builds libsparse.so: the C shim + the K0/K1/K2 plugins + the cuSPARSELt baseline plugin. Same toolchain as harness/Makefile.
set -e
cd "$(dirname "$0")"
R=..
NVCC=nvcc; export NVCC_PREPEND_FLAGS=
HOSTCC="-ccbin /usr/bin/g++ -Xcompiler -B/usr/bin"
CUSPARSELT=$HOME/anaconda3/envs/py312/lib/python3.12/site-packages/nvidia/cusparselt
CUDA_LIB=$HOME/anaconda3/targets/x86_64-linux/lib
$NVCC $HOSTCC -O3 -std=c++17 -arch=sm_89 -lineinfo -Xcompiler -fPIC -shared -I$R/harness -I$CUSPARSELT/include \
  -o libsparse.so libsparse.cu $R/kernels/K0_sp24/plugin.cu $R/kernels/K1_rowgather/plugin.cu $R/kernels/K2_comp24/plugin.cu \
  $R/harness/plugins/cusparselt_24/plugin.cu \
  -L$CUDA_LIB -lcublas -lcusparse -Xlinker -rpath=$CUDA_LIB -L$CUSPARSELT/lib -l:libcusparseLt.so.0 -Xlinker -rpath=$CUSPARSELT/lib
ls -la libsparse.so
