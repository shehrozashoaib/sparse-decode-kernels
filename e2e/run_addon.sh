#!/usr/bin/env bash
# Finer sparsity grid for the accuracy-matched end-to-end comparison (K2 at 55/65/75, K1 at 60/80), both models.
cd "$(dirname "$0")"
PY=/home/shehroz/anaconda3/envs/py312/bin/python
CFGS=k2_comp24:le2of4:0.55,k2_comp24:le2of4:0.65,k2_comp24:le2of4:0.75,k1_rowgather:unstructured:0.6,k1_rowgather:unstructured:0.8
../gpu_run.sh $PY decode_bench.py --repo neuralmagic/Llama-2-7b-pruned50-retrained --tag llama2-7b-nm50 --configs $CFGS --N 1,8,32 --ctx 256 --prompt 64 --steps 128 --csv ../results/E2E_decode.csv
while [ ! -f calib/opt-6.7b_xnorm.pt ]; do sleep 30; done
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs $CFGS --N 1,8,32 --ctx 256 --prompt 64 --steps 128 --csv ../results/E2E_decode.csv
