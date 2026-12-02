#!/usr/bin/env bash
# MACKO-SpMV + DASP on all real masks, then merge into baselines.csv / baselines_real.csv and regenerate BASELINES*.md.
# Split out of 15_baselines_new.sh (killed 2026-11-26: its GeneralSparse stage was failing every cold check because the
# check used the wrong reference; GeneralSparse now runs separately in 95_gs_all.sh with the fixed gs_coldify.py).
set -uo pipefail
B=/home/shehroz/sparse_llm/research/baselines
cd "$B"
while pgrep -f "run_new_baselines.py" > /dev/null; do sleep 60; done
[ -x macko/bench_macko ] || macko/build.sh
[ -x dasp/DASP/spmv_half ] || dasp/build.sh
echo "== MACKO + DASP on all real masks (resumable via results/newbase_done.txt)"
python3 -I run_new_baselines.py --real --what macko,dasp
echo "== merge"
python3 -I merge_results.py
python3 -I summarize_real.py
python3 -I merge_results.py
echo "70_baselines_real_nogs done $(date)"
