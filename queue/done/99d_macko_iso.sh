#!/usr/bin/env bash
# Accuracy-matched study, part 5: MACKO-SpMV (the N=1 official winner) on the masks it was never run on:
# SparseGPT masks 50-75% (manifest_iso.json, exported by 99a) and the Wanda 55/65/75% masks (exported by 98).
# Without these the N=1 "best official prior" row of ISO_PPL.md falls back to cuSPARSE on sgpt masks and interpolates
# between MACKO (60%) and cuSPARSE (65%) on wanda masks, which is wrong. Resumable via results/newbase_done.txt.
ROOT=/home/shehroz/sparse_llm/research
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/baselines
[ -x macko/bench_macko ] || macko/build.sh
python3 -I run_new_baselines.py --real --what macko --manifest $ROOT/weights/manifest_iso.json \
  --models opt-6.7b,llama2-7b-nm50 --methods sgpt --sparsities 0.5,0.55,0.6,0.65,0.7,0.75
python3 -I run_new_baselines.py --real --what macko --manifest $ROOT/weights/manifest_iso.json \
  --models opt-6.7b,llama2-7b-nm50 --methods wanda --sparsities 0.55,0.65,0.75
python merge_results.py; python summarize_real.py; python merge_results.py
cd $ROOT/results
python iso_ppl.py
python make_results.py && date >> RESULTS_last_regen.txt
echo "99d_macko_iso done $(date)"
