#!/bin/bash
# cuSPARSELt 0.8.0 through torch (run_24.py) on the real and synthetic 2:4 masks. usage: slurm/lt_baselines.sh <GPU tag>   (resumable)
G=$1; ROOT=$SLURM_SUBMIT_DIR; W=$HOME/sparse-weights/weights; O=$ROOT/results/$G; mkdir -p $O; cd $ROOT/baselines
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH; hostname; date
X="--only cusparselt --out $O/baselines_cusparselt.csv"; rc=0
python -I run_real.py $X --manifest $W/manifest_all.json || rc=1
python -I run_real.py $X --manifest $W/manifest_sgpt.json --methods sgpt_2of4 --sparsities 0.5 || rc=1
S=$O/synthetic_cusparselt.csv; [ -s $S ] || python -I cusparselt/run_24.py --out $S || rc=1
echo "versions:"; cat $O/*cusparselt.csv | grep -oE 'lt=[^;]*' | sort | uniq -c; date; echo "rc=$rc"; exit $rc
