#!/bin/bash
cd ~/sparse-decode-kernels-rtx4090/harness; L=$(cd ../cudalib; pwd); CS=$HOME/venvs/vllm/lib/python3.12/site-packages/nvidia/cusparselt/lib
g++-13 -o bench build/*.o -L$L -l:libcublas.so.12 -l:libcusparse.so.12 -L$CS -l:libcusparseLt.so.0 -l:libcudart_static.a -Wl,-rpath,$L:$CS -Wl,-rpath-link,$L -lpthread -ldl -lrt 2>&1 | tail -5
ldd bench | grep -iE 'cublas|cusparse|not found'; ./bench --list | tr '\n' ' '
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PATH=$HOME/venvs/py312/bin:$PATH; cd ../harness; python sweep.py --tag SMOKE --synthetic 4096x4096 --pattern 24 --sparsities 0.5 --kernels cublas_dense,k2_comp24,cusparselt_24 --N 1,32 2>&1 | cut -c1-220
