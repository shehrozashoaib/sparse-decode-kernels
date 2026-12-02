#!/usr/bin/env bash
# GeneralSparse re-run (2026-11-27) after two fixes to the cold re-timing (baselines/generalsparse/{gs_coldify,run_gs}.py):
#  (a) correctness check: x = +-1 by column instead of all ones, so the fp16 output no longer saturates at 2048 for rows with
#      > 2048 nonzeros (28 of 111 cases had failed for that reason, none because of the kernel);
#  (c) y is zeroed before every launch (two thirds of the candidates accumulate into y with atomicAdd; the memset is timed
#      for those, as for our split-K kernels), so repeated launches no longer multiply the result;
#  (b) candidate selection: every generated candidate is re-timed cold and the fastest passing one is kept, instead of the
#      generator's warm-L2 favourite (which was up to 2x slower cold than the best cold candidate).
# All earlier generalsparse rows and done-keys are removed first so every case is regenerated. ~20-25 h, resumable.
set -uo pipefail
B=/home/shehroz/sparse_llm/research/baselines
cd "$B"
while pgrep -f "run_new_baselines.py" > /dev/null; do sleep 60; done
if [ ! -f results/.gs_reset_20261127 ]; then
  cp results/newbase.csv results/newbase.csv.pre_gs_rerun_20261127
  cp results/baselines_real.csv results/baselines_real.csv.pre_gs_rerun_20261127
  cp results/newbase_done.txt results/newbase_done.txt.pre_gs_rerun_20261127
  grep -v '^generalsparse,' results/newbase.csv > results/newbase.csv.tmp && mv results/newbase.csv.tmp results/newbase.csv
  grep -v '^generalsparse,' results/baselines_real.csv > results/baselines_real.csv.tmp && mv results/baselines_real.csv.tmp results/baselines_real.csv
  grep -v '^gs|' results/newbase_done.txt > results/newbase_done.txt.tmp && mv results/newbase_done.txt.tmp results/newbase_done.txt
  touch results/.gs_reset_20261127
  echo "reset done: $(grep -c '^generalsparse' results/newbase.csv results/baselines_real.csv) gs rows left, $(grep -c '^gs|' results/newbase_done.txt) gs keys left"
fi
echo "== 1. GeneralSparse synthetic grid, N=8"
python3 -I run_new_baselines.py --what gs --gs-N 8
echo "== 2. GeneralSparse on real masks, N=8"
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 70 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-shapes 4096x4096 --gs-sparsities 50,90 --gs-methods wanda
python3 -I run_new_baselines.py --real --what gs --gs-N 8 --gs-layer-filter layer16 --gs-sparsities 50 --gs-methods sparsegpt_retrained --models llama2-7b-nm50
echo "== 3. merge after N=8"
python3 -I merge_results.py; python3 -I summarize_real.py; python3 -I merge_results.py
(cd /home/shehroz/sparse_llm/research && python results/make_results.py && date >> results/RESULTS_last_regen.txt) || true
echo "== 4. N=32 then N=16 synthetic"
python3 -I run_new_baselines.py --what gs --gs-N 32
python3 -I run_new_baselines.py --what gs --gs-N 16
echo "== 5. final merge + results regeneration"
python3 -I merge_results.py; python3 -I summarize_real.py; python3 -I merge_results.py
(cd /home/shehroz/sparse_llm/research && python results/make_results.py && date >> results/RESULTS_last_regen.txt)
echo "96_gs_rerun done $(date)"
