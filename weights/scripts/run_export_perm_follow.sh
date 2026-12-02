#!/usr/bin/env bash
# Waits for each whole-model permutation cache (perm_all.py DONE line in tmp/perm_chain.log) and then runs the CPU
# 60 s export for that sparsity. usage: run_export_perm_follow.sh <tag>
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
ROOT=/home/shehroz/sparse_llm/research; TAG=$1; cd $ROOT/weights/scripts
for pct in 60 70 80; do
  until grep -q "DONE $ROOT/tmp/perm_$TAG/s$pct.pt" $ROOT/tmp/perm_chain.log; do sleep 30; done
  echo "[$(date '+%H:%M:%S')] export_perm $TAG s$pct"
  python export_perm.py $ROOT/tmp/wanda_$TAG $TAG .. $ROOT/tmp/perm_$TAG --sparsities $pct --threads 5 2>&1 | grep -vE "^\+|^INFO"
done
echo FOLLOW_DONE $TAG
