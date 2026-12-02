#!/usr/bin/env bash
# Iso-perplexity (accuracy-matched) study, part 1: whole-model wikitext-2 perplexity on a fine sparsity grid.
# Same protocol/code as every PPL.md row (ppl_eval.py). Resumable: skips (model, method, sparsity) already in ppl_results.jsonl.
# wanda_le2of4_perm uses the nearest whole-model permutation cache (s60.pt for s <= 0.65, s70.pt above): the permutation
# was searched at 60/70% and is re-used at the neighbouring sparsities (recorded in the jsonl 'perms' field).
ROOT=/home/shehroz/sparse_llm/research
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/weights/scripts
OUT=$ROOT/weights/ppl_results.jsonl
have() { python -c "
import json,sys
m,meth,s=sys.argv[1],sys.argv[2],float(sys.argv[3])
ok=any(r['model']==m and r['method']==meth and abs(r['sparsity_target']-s)<1e-6 for r in map(json.loads,open('$OUT')))
sys.exit(0 if ok else 1)" "$1" "$2" "$3"; }
ppl() { # tag repo method sparsity [extra args...]
  local tag=$1 repo=$2 method=$3 s=$4; shift 4
  if have $tag $method $s; then echo "skip ppl $tag $method $s"; return 0; fi
  echo "[$(date '+%H:%M:%S')] ppl $tag $method $s"
  $ROOT/gpu_run.sh python ppl_eval.py $repo $ROOT/tmp/ppl_$tag $method $s $OUT --tag $tag "$@" 2>&1 | grep -E "RESULT|Error|Traceback|out of memory"
}
GRID="0.5 0.525 0.55 0.575 0.6 0.625 0.65 0.675 0.7 0.725 0.75"
for spec in "llama2-7b-nm50 neuralmagic/Llama-2-7b-pruned50-retrained 1" "opt-6.7b facebook/opt-6.7b 1" "opt-1.3b facebook/opt-1.3b 0"; do
  set -- $spec; TAG=$1; REPO=$2; HASPERM=$3
  ppl $TAG $REPO wanda_2of4 0.5
  for s in $GRID; do ppl $TAG $REPO wanda $s; done
  for s in $GRID; do ppl $TAG $REPO wanda_le2of4 $s; done
  if [ "$HASPERM" = 1 ]; then
    for s in $GRID; do
      P=$ROOT/tmp/perm_$TAG/s60.pt; awk "BEGIN{exit !($s > 0.65)}" && P=$ROOT/tmp/perm_$TAG/s70.pt
      ppl $TAG $REPO wanda_le2of4_perm $s --perms $P
    done
  fi
done
python build_ppl.py $ROOT/weights && echo "PPL.md rebuilt"
echo "97_iso_ppl done $(date)"
