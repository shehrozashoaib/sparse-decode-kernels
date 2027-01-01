#!/bin/bash
# Published kernels on synthetic masks: same shapes, sparsities and options as baselines/*/run.sh. usage: slurm/sweep_baselines.sh <GPU tag>
G=$1; cd $SLURM_SUBMIT_DIR; [ -d cudalib ] && export LD_LIBRARY_PATH=$PWD/cudalib; T=results/$G/synthetic_parts; O=results/$G/baselines_synthetic.csv; mkdir -p $T; rm -f $T/*.csv
hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; B=baselines; rc=0
run(){ "$@" || { echo "FAILED rc=$?: $*"; }; }
for s in "4096 11008" "11008 4096" "4096 4096" "16384 4096" "4096 16384"; do for sp in 50 60 70 80 90; do
  e=""; [ $sp = 50 ] && e="--cublas-N 1,2,4,8,16,32"
  run $B/macko/bench_macko $s $sp 1 $T/macko.csv --iters 50
  run $B/flash_llm/bench_flashllm $s $sp 8,16,32 $T/flashllm.csv --iters 50 $e
  run $B/spinfer/bench_spinfer $s $sp 8,16,32 $T/spinfer.csv --iters 50 --no-bundled-flashllm
  run $B/sputnik/bench_sputnik $s $sp 1,2,4,8,16,32 $T/sputnik.csv --iters 50
  CUSPARSE_ALGS=cusparse_csr_alg3,cusparse_csr_spmv run $B/cusparse/bench_cusparse $s $sp 1,2,4,8,16,32 $T/cusparse.csv --iters 50
done; done
for f in macko flashllm spinfer sputnik cusparse; do [ -s $T/$f.csv ] || { echo "MISSING $f"; rc=1; }; done
{ head -n 1 $T/macko.csv; for f in $T/*.csv; do tail -n +2 $f; done; } > $O; wc -l $O; date; echo "SWEEP_DONE rc=$rc"; exit $rc
