#!/usr/bin/env bash
# Whole-model perplexity sweep for one model. Each configuration is a separate process that holds the GPU lock
# only for its own run. Skips configurations already present in the results file.
# usage: run_ppl_sweep.sh <hf_repo> <tag> [sparsities="0.5 0.6 0.7 0.8 0.9"]

REPO=$1; TAG=$2; SPARS=${3:-"0.5 0.6 0.7 0.8 0.9"}
ROOT=/home/shehroz/sparse_llm/research
OUT=$ROOT/weights/ppl_results.jsonl
WORK=$ROOT/tmp/ppl_$TAG
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/weights/scripts
run() { # method sparsity [extra args]
  if grep -q "\"model\": \"$TAG\", .*\"method\": \"$1\", \"sparsity_target\": $2," $OUT 2>/dev/null; then echo "skip $1 $2"; return; fi
  echo "[$(date '+%H:%M:%S')] $TAG $1 $2"
  $ROOT/gpu_run.sh python ppl_eval.py $REPO $WORK $1 $2 $OUT --tag $TAG ${3:-} 2>&1 | grep -E "RESULT|Error|Traceback|calibration|out of memory" 
}
if [ "${PERM_ONLY:-0}" = "1" ]; then   # permuted <=2-of-4 runs; needs tmp/perm_<tag>/s<pct>.pt from perm_all.py
  for s in $SPARS; do pct=$(python -c "print(int(round($s*100)))"); run wanda_le2of4_perm $s "--perms $ROOT/tmp/perm_$TAG/s$pct.pt"; done
  echo SWEEP_DONE $TAG perm; exit 0
fi
run dense 0.0
run magnitude_2of4 0.5
for s in $SPARS; do for m in wanda wanda_le2of4 wanda_tilebal wanda_le2of4_tilebal; do run $m $s; done; done
echo SWEEP_DONE $TAG
