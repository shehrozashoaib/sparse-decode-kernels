#!/bin/bash
# Synthetic sweeps (queue/done/50_synthetic.sh) for one GPU. usage: sbatch ... slurm/synthetic.sh <results tag> [microbench]
# Without the flashllm_* plugins: their source (flash_llm/kernels.cuh) is not in the repository. Adds a 2:4 sweep for cuSPARSELt.
TAG=$1; ROOT=${ROOT:-$SLURM_SUBMIT_DIR}; cd "$ROOT/harness" || exit 1
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH
hostname; date; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,ecc.mode.current,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader
if [ "$2" = microbench ]; then
  mkdir -p ../microbench/logs_$TAG
  for b in issue smem cpasync loaded_latency; do bash ../microbench/run_with_clock.sh ../microbench/build_$TAG/$b ../microbench/logs_$TAG/$b.txt || echo "microbench $b FAILED"; done
  (cd .. && python ideas/budgets_from_logs.py microbench/logs_$TAG "$TAG" > ideas/BUDGETS_$TAG.md) || echo "budgets FAILED"
fi
S=4096x4096,11008x4096,4096x11008,16384x4096,4096x16384
python sweep.py --resume --tag ${TAG}_synthetic_iid --synthetic $S --pattern iid --kernels cublas_dense,k0_sp24,k1_rowgather,k1_rowgather_xsmem,k2_comp24,k2_comp24_w4,cusparse_csr --N 1,2,4,8,16,32
python sweep.py --resume --tag ${TAG}_synthetic_le2of4 --synthetic $S --pattern le2of4 --kernels cublas_dense,k0_sp24,k1_rowgather,k2_comp24,k2_comp24_w4 --N 1,2,4,8,16,32
python sweep.py --resume --tag ${TAG}_synthetic_24 --synthetic $S --pattern 24 --sparsities 0.5 --kernels cublas_dense,k0_sp24,k2_comp24,cusparselt_24 --N 1,2,4,8,16,32
date
