#!/bin/bash
# cuSPARSELt 0.8.0 check + single-layer 2:4 sweep on the A6000 (same protocol as slurm/synthetic.sh)
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH
for r in ~/sparse-decode-kernels ~/sparse-decode-kernels-pro6000; do cd $r/e2e; echo "== $r"; grep -c . /dev/null; python - <<'P'
import ctypes, sparse_lib; print([l.split()[-1] for l in open('/proc/self/maps') if 'cusparseLt' in l][:1])
P
python ../slurm/run_e2e_fixed.py ../slurm/test_plan_switch.py 2>&1 | grep -E 'PASS|WRONG'; python test_lib.py 2>/dev/null | grep -E 'PASS|FAIL'; done
cd ~/sparse-decode-kernels/harness
python sweep.py --resume --tag A6000_lt080_synthetic_24 --synthetic 4096x4096,11008x4096,4096x11008,16384x4096,4096x16384 --pattern 24 --sparsities 0.5 --kernels cublas_dense,k0_sp24,k2_comp24,cusparselt_24 --N 1,2,4,8,16,32
echo "sweep rc=$?"
