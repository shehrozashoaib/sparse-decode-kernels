#!/usr/bin/env bash
# baselines: MACKO-SpMV, DASP, GeneralSparse (official repos, built under baselines/) on the synthetic grid and the real
# masks, then merge into results/baselines.csv / baselines_real.csv and regenerate BASELINES.md. Every step is resumable
# (baselines/results/newbase_done.txt keys; GeneralSparse rows are appended only after a cold-L2 re-timing passes its check).
# GPU access: all drivers go through gpu_run.sh per invocation (GeneralSparse's own candidate runs too, via its a.out wrapper).
set -uo pipefail
B=/home/shehroz/sparse_llm/research/baselines
cd "$B"
# never run two sweeps at once (an agent-started sweep may still be alive)
while pgrep -f "run_new_baselines.py" > /dev/null; do sleep 60; done
# builds are idempotent and need no GPU
[ -x macko/bench_macko ] || macko/build.sh
[ -x dasp/DASP/spmv_half ] || dasp/build.sh
[ -x generalsparse/GeneralSparse/token_test ] || (cd generalsparse/GeneralSparse && make token_test -j16 CXX="g++ -B/usr/bin")

echo "== 1. MACKO + DASP, synthetic grid (fast; already done -> skipped)"
python3 -I run_new_baselines.py --what macko,dasp --dasp-raw
echo "== 2. GeneralSparse N support probe at 4096x4096 90% (N=1 and N=4; the paper only uses 8/32/64)"
python3 -I run_new_baselines.py --what gs --gs-N 1,4 --gs-shapes 4096x4096 --gs-sparsities 90 || true
echo "== 3. GeneralSparse synthetic, N=8 then 32 then 16, all 5 shapes x 5 sparsities (~10-30 min per generation)"
python3 -I run_new_baselines.py --what gs --gs-N 8
python3 -I run_new_baselines.py --what gs --gs-N 32
python3 -I run_new_baselines.py --what gs --gs-N 16
echo "== 4. MACKO + DASP on all real masks (opt-6.7b, llama2-7b-nm50 wanda 50-90, sparsegpt_retrained nm50/nm70)"
python3 -I run_new_baselines.py --real --what macko,dasp
echo "== 5. GeneralSparse on real masks: block 16 of both models at wanda 70% (all matrices), 4096x4096 at 50/90%, llama sparsegpt 50%"
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 70 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-shapes 4096x4096 --gs-sparsities 50,90 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 50 --gs-methods sparsegpt_retrained --models llama2-7b-nm50
echo "== 6. merge: results/baselines.csv (+ newbase.csv), BASELINES_REAL.md from baselines_real.csv, BASELINES.md"
python3 -I merge_results.py
python3 -I summarize_real.py
python3 -I merge_results.py
echo "15_baselines_new done $(date)"
