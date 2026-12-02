#!/usr/bin/env bash
# GeneralSparse (ATC'25, official generator) with the cold-L2 re-timing, after gs_coldify.py's correctness reference was fixed
# on 2026-11-26 (the generator stores 1.0 for every nonzero, so y = per-row nnz count; the old check compared against true row
# sums and rejected every candidate). Each (shape, sparsity, N) costs 4-40 min of CPU-side code generation; the whole job is
# ~15-20 h. Resumable: keys in results/newbase_done.txt, rows appended only after a passing cold check.
set -uo pipefail
B=/home/shehroz/sparse_llm/research/baselines
cd "$B"
while pgrep -f "run_new_baselines.py" > /dev/null; do sleep 60; done
[ -x generalsparse/GeneralSparse/token_test ] || (cd generalsparse/GeneralSparse && make token_test -j16 CXX="g++ -B/usr/bin")
echo "== 1. GeneralSparse synthetic grid, N=8 first (the paper's main N), then 32, then 16"
python3 -I run_new_baselines.py --what gs --gs-N 8
echo "== 2. GeneralSparse on real masks, N=8: block 16 of both models at wanda 70% (all matrices), 4096x4096 at 50/90%, llama sparsegpt 50%"
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 70 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-shapes 4096x4096 --gs-sparsities 50,90 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 50 --gs-methods sparsegpt_retrained --models llama2-7b-nm50
echo "== 3. merge after N=8 so partial results are visible"
python3 -I merge_results.py; python3 -I summarize_real.py; python3 -I merge_results.py
(cd /home/shehroz/sparse_llm/research && python results/make_results.py) || true
echo "== 4. N=32 then N=16 synthetic"
python3 -I run_new_baselines.py --what gs --gs-N 32
python3 -I run_new_baselines.py --what gs --gs-N 16
echo "== 5. final merge + results regeneration"
python3 -I merge_results.py; python3 -I summarize_real.py; python3 -I merge_results.py
(cd /home/shehroz/sparse_llm/research && python results/make_results.py)
echo "95_gs_all done $(date)"
