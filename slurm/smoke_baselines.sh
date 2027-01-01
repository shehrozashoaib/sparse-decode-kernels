#!/bin/bash
# one small case per published kernel. usage: smoke_baselines.sh (from a repository root)
[ -d cudalib ] && export LD_LIBRARY_PATH=$PWD/cudalib; nvidia-smi -L; O=/tmp/sm.$SLURM_JOB_ID.csv
for b in macko/bench_macko:1 flash_llm/bench_flashllm:8,32 spinfer/bench_spinfer:8,32 sputnik/bench_sputnik:8,32 cusparse/bench_cusparse:1,8; do e=; [ $b = flash_llm/bench_flashllm:8,32 ] && e="--cublas-N 1,8,32"
./baselines/${b%:*} 4096 4096 70 ${b#*:} $O --iters 30 $e > /tmp/o.$SLURM_JOB_ID 2>&1; echo "$b rc=$?"; tail -2 /tmp/o.$SLURM_JOB_ID | cut -c1-200; done; echo; cut -d, -f1,2,5-7,14 $O
