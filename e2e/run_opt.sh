#!/usr/bin/env bash
# OPT-6.7B: calibrate all layers, smoke-test, then the full decode sweep. Each GPU step takes the lock.
cd "$(dirname "$0")"
PY=/home/shehroz/anaconda3/envs/py312/bin/python
CFGS=dense,k2_comp24:le2of4:0.5,k2_comp24:le2of4:0.6,k2_comp24:le2of4:0.7,k2_comp24:le2of4:0.8,k2_comp24:le2of4:0.9,k2_comp24_w4:le2of4:0.5,k2_comp24_w4:le2of4:0.7,k1_rowgather:unstructured:0.5,k1_rowgather:unstructured:0.7,k1_rowgather:unstructured:0.9,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
[ -f calib/opt-6.7b_xnorm.pt ] || ../gpu_run.sh $PY calib_xnorm.py facebook/opt-6.7b opt-6.7b || exit 1
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs dense,k2_comp24:le2of4:0.7 --N 1 --steps 16 --csv /tmp/claude-1002/s/715105148264/scratchpad/smoke_opt.csv || exit 1
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs $CFGS --N 1,8,32 --ctx 256 --prompt 64 --steps 128 --csv ../results/E2E_decode.csv
