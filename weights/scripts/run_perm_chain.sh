#!/usr/bin/env bash
# Whole-model permutation caches (one GPU lock hold per model x sparsity) followed by the wanda_le2of4_perm perplexity runs.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
ROOT=/home/shehroz/sparse_llm/research; cd $ROOT/weights/scripts
BUDGET=${BUDGET:-4}
for spec in "facebook/opt-6.7b opt-6.7b" "neuralmagic/Llama-2-7b-pruned50-retrained llama2-7b-nm50"; do
  set -- $spec; REPO=$1; TAG=$2; mkdir -p $ROOT/tmp/perm_$TAG
  for pct in 60 70 80; do
    s=$(python -c "print($pct/100)")
    echo "[$(date '+%H:%M:%S')] perm_all $TAG s=$s"
    $ROOT/gpu_run.sh python perm_all.py $REPO $ROOT/tmp/ppl_$TAG $s $BUDGET $ROOT/tmp/perm_$TAG/s$pct.pt --shared-blocks 0,16,31 --shared-budget 20 \
       2>&1 | grep -E "^\[|shared:|DONE|Error|Traceback|loaded"
  done
done
for spec in "facebook/opt-6.7b opt-6.7b" "neuralmagic/Llama-2-7b-pruned50-retrained llama2-7b-nm50"; do
  set -- $spec
  PERM_ONLY=1 $ROOT/weights/scripts/run_ppl_sweep.sh $1 $2 "0.6 0.7 0.8"
done
echo CHAIN_DONE
