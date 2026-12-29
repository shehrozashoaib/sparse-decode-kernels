#!/usr/bin/env bash
# OPT-6.7B after the attention-mask fix: smoke test, full sweep, finer grid, kernel-time breakdown.
cd "$(dirname "$0")"
PY=/home/shehroz/anaconda3/envs/py312/bin/python
CFGS=dense,k2_comp24:le2of4:0.5,k2_comp24:le2of4:0.6,k2_comp24:le2of4:0.7,k2_comp24:le2of4:0.8,k2_comp24:le2of4:0.9,k2_comp24_w4:le2of4:0.5,k2_comp24_w4:le2of4:0.7,k1_rowgather:unstructured:0.5,k1_rowgather:unstructured:0.7,k1_rowgather:unstructured:0.9,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
ADD=k2_comp24:le2of4:0.55,k2_comp24:le2of4:0.65,k2_comp24:le2of4:0.75,k1_rowgather:unstructured:0.6,k1_rowgather:unstructured:0.8
PROF=dense,k2_comp24:le2of4:0.5,k2_comp24:le2of4:0.7,k2_comp24:le2of4:0.9,k1_rowgather:unstructured:0.7,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
: smoke test already passed
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs $CFGS,$ADD --N 1,8,32 --ctx 256 --prompt 64 --steps 128 --csv ../results/E2E_decode.csv
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs $PROF --N 1,8,32 --steps 64 --profile \
   --csv ../results/E2E_profile_timing.csv --breakdown-csv ../results/E2E_breakdown.csv
echo ALL_OPT_DONE
