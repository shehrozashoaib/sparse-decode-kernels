#!/bin/bash
# Whole-model decode (e2e/) on one GPU. usage: slurm/e2e.sh <results tag> <repo> <model tag>
# Same configurations and protocol as e2e/run_opt.sh + run_addon.sh + run_profile.sh, written to separate CSVs.
G=$1 REPO=$2 TAG=$3; cd "${ROOT:-$SLURM_SUBMIT_DIR}/e2e" || exit 1
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1; PY=$HOME/venvs/py312/bin/python; RES=../results/${G}_E2E${SUFFIX}
hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
# k2_comp24_w4 is exempt: test_lib compares it with the UNquantised weights (3% limit), and int4 rounding alone is ~9-11% on random data.
# The harness checks it against the quantised weights (max error 2.4e-6 on the A6000).
$PY ../slurm/run_e2e_fixed.py test_lib.py | tee /tmp/tl.$SLURM_JOB_ID; [ "${PIPESTATUS[0]}" = 0 ] && ! grep FAIL /tmp/tl.$SLURM_JOB_ID | grep -qv '^k2_comp24_w4 ' || { echo "test_lib FAILED: not benchmarking"; exit 1; }
[ -n "$REPO" ] || exit 0
A=dense; for s in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.9; do A=$A,k2_comp24:le2of4:$s; done
A=$A,k2_comp24_w4:le2of4:0.5,k2_comp24_w4:le2of4:0.7
for s in 0.5 0.6 0.7 0.8 0.9; do A=$A,k1_rowgather:unstructured:$s; done
A=$A,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
B=dense,k2_comp24:le2of4:0.5,k2_comp24:le2of4:0.7,k2_comp24:le2of4:0.9,k1_rowgather:unstructured:0.7,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
[ -n "$CONFIGS_ONLY" ] && A=$CONFIGS_ONLY B=$CONFIGS_ONLY; rc=0
$PY ../slurm/run_e2e_fixed.py ../slurm/test_plan_switch.py || { echo "plan switch test FAILED"; exit 1; }
$PY ../slurm/run_e2e_fixed.py decode_bench.py --repo $REPO --tag $TAG --configs $A --N 1,8,32 --ctx 256 --prompt 64 --steps 128 --csv ${RES}_decode.csv || rc=1
$PY ../slurm/run_e2e_fixed.py decode_bench.py --repo $REPO --tag $TAG --configs $B --N 1,8,32 --steps 64 --profile --csv ${RES}_profile_timing.csv --breakdown-csv ${RES}_breakdown.csv || rc=1
date; echo "rc=$rc"; exit $rc
