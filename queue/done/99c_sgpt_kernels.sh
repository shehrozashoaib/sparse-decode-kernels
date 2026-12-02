#!/usr/bin/env bash
# Accuracy-matched study, part 4: kernel latency on the SparseGPT masks exported by 99a_sgpt_ppl.sh (blocks 0/16/31, 50-75%).
ROOT=/home/shehroz/sparse_llm/research
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/harness
python sweep.py --resume --tag ISO_sgpt --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b:sgpt,llama2-7b-nm50:sgpt \
  --kernels cublas_dense,flashllm_tiledcsl,flashllm_bitmap,k1_rowgather,k1_rowgather_xsmem,cusparse_csr --N 1,2,4,8,16,32
python sweep.py --resume --tag ISO_sgpt_le2of4 --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b:sgpt_le2of4,llama2-7b-nm50:sgpt_le2of4 \
  --kernels cublas_dense,flashllm_tiledcsl,flashllm_bitmap,k0_sp24,k1_rowgather,k2_comp24,k2_comp24_w4 --N 1,2,4,8,16,32
cd $ROOT/baselines
python -I run_real.py --sparsities 0.5,0.55,0.6,0.65,0.7,0.75 --methods sgpt --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b,llama2-7b-nm50
python -I run_real.py --sparsities 0.5 --methods sgpt_2of4 --manifest $ROOT/weights/manifest_iso.json --models opt-6.7b,llama2-7b-nm50
python merge_results.py; python summarize_real.py; python merge_results.py
cd $ROOT/results
python iso_ppl.py
python make_results.py && date >> RESULTS_last_regen.txt
echo "99c_sgpt_kernels done $(date)"
