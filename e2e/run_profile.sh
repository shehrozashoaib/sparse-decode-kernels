#!/usr/bin/env bash
# Kernel-time breakdown (torch.profiler over the replayed graph) for a subset of configurations, both models.
cd "$(dirname "$0")"
PY=/home/shehroz/anaconda3/envs/py312/bin/python
CFGS=dense,k2_comp24:le2of4:0.5,k2_comp24:le2of4:0.7,k2_comp24:le2of4:0.9,k1_rowgather:unstructured:0.7,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5
rm -f ../results/E2E_breakdown.csv ../results/E2E_profile_timing.csv
../gpu_run.sh $PY decode_bench.py --repo neuralmagic/Llama-2-7b-pruned50-retrained --tag llama2-7b-nm50 --configs $CFGS --N 1,8,32 --steps 64 --profile \
   --csv ../results/E2E_profile_timing.csv --breakdown-csv ../results/E2E_breakdown.csv
while [ ! -f calib/opt-6.7b_xnorm.pt ]; do sleep 30; done
../gpu_run.sh $PY decode_bench.py --repo facebook/opt-6.7b --tag opt-6.7b --configs $CFGS --N 1,8,32 --steps 64 --profile \
   --csv ../results/E2E_profile_timing.csv --breakdown-csv ../results/E2E_breakdown.csv
