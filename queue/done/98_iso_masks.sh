#!/usr/bin/env bash
# Iso-perplexity (accuracy-matched) study, part 2: kernel latency on real masks at the intermediate sparsities 55/65/75%.
# 1. export wanda + wanda_le2of4 masks for every exported layer of both 7B models (CPU, ~1 s/layer) -> weights/manifest_iso.json
# 2. harness sweep (same kernels/N as FULL_wanda / FULL_le2of4) -> results/ISO_wanda.csv, results/ISO_le2of4.csv
# 3. official baselines (Flash-LLM, SpInfer, Sputnik, cuSPARSE) on the new wanda masks -> baselines/results/baselines_real.csv
# 4. merge + iso-perplexity analysis (results/iso_ppl.py -> results/ISO_PPL.md, results/fig/iso_ppl_*.png) + make_results
ROOT=/home/shehroz/sparse_llm/research
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/weights/scripts
for TAG in opt-6.7b llama2-7b-nm50; do
  python export_iso.py $ROOT/tmp/wanda_$TAG $TAG $ROOT/weights --sparsities 55,65,75 --threads 16 2>&1 | grep -vE "^\+|^INFO"
done
cd $ROOT/harness
python sweep.py --resume --tag ISO_wanda --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b:wanda,llama2-7b-nm50:wanda \
  --kernels cublas_dense,flashllm_tiledcsl,flashllm_bitmap,k1_rowgather,k1_rowgather_xsmem,cusparse_csr --N 1,2,4,8,16,32
python sweep.py --resume --tag ISO_le2of4 --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b:wanda_le2of4,llama2-7b-nm50:wanda_le2of4 \
  --kernels cublas_dense,flashllm_tiledcsl,flashllm_bitmap,k0_sp24,k1_rowgather,k2_comp24,k2_comp24_w4 --N 1,2,4,8,16,32
cd $ROOT/baselines
python -I run_real.py --sparsities 0.55,0.65,0.75 --methods wanda --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b,llama2-7b-nm50
python merge_results.py; python summarize_real.py; python merge_results.py
cd $ROOT/results
[ -f iso_ppl.py ] && python iso_ppl.py
python make_results.py && date >> RESULTS_last_regen.txt
echo "98_iso_masks done $(date)"
