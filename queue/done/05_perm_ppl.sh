#!/usr/bin/env bash
# weights agent handoff job: finish the <=2-of-4 permutation study and the sparse+int4 (W4) perplexity rows.
# Self-contained and resumable: every step checks for its outputs and skips what exists. Re-run as often as needed.
# Outputs (all under /home/shehroz/sparse_llm/research):
#   tmp/perm_<tag>/s<pct>.pt                    whole-model permutation caches (perm_all.py), pct in 60 70 80
#   weights/<tag>/<layer>.wanda_le2of4_perm.s<pct>.{mask,perm}.bin + manifest entries (export_perm.py), pct in 50 60 70 80
#   weights/ppl_results.jsonl                   one JSON line per perplexity run (method, sparsity_target, ppl, protocol)
#   weights/PPL.md, weights/STATS.md, weights/manifest.json, weights/manifest_all.json   rebuilt at the end
ROOT=/home/shehroz/sparse_llm/research
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
set -u
cd $ROOT/weights/scripts
OUT=$ROOT/weights/ppl_results.jsonl
have() { grep -q "\"model\": \"$1\", .*\"method\": \"$2\", \"sparsity_target\": $3," $OUT 2>/dev/null; }
ppl() { # tag repo method sparsity [extra args...]; method may carry "+w4"
  local tag=$1 repo=$2 method=$3 s=$4; shift 4
  if have $tag $method $s; then echo "skip ppl $tag $method $s"; return 0; fi
  local base=${method%+w4} q=""; [ "$base" != "$method" ] && q="--quant w4"
  echo "[$(date '+%H:%M:%S')] ppl $tag $method $s"
  $ROOT/gpu_run.sh python ppl_eval.py $repo $ROOT/tmp/ppl_$tag $base $s $OUT --tag $tag $q "$@" 2>&1 | grep -E "RESULT|Error|Traceback|out of memory"
}
for spec in "opt-6.7b facebook/opt-6.7b" "llama2-7b-nm50 neuralmagic/Llama-2-7b-pruned50-retrained"; do
  set -- $spec; TAG=$1; REPO=$2; mkdir -p $ROOT/tmp/perm_$TAG
  # 1. whole-model permutation caches (GPU, ~14 min each, one lock hold per sparsity)
  for pct in 60 70 80; do
    P=$ROOT/tmp/perm_$TAG/s$pct.pt
    if python -c "import torch,sys; d=torch.load('$P'); sys.exit(0 if sum('perm' in v for k,v in d.items() if not k.startswith('shared:'))>=192 else 1)" 2>/dev/null; then echo "skip perm_all $TAG $pct"; continue; fi
    echo "[$(date '+%H:%M:%S')] perm_all $TAG s=0.$pct"
    $ROOT/gpu_run.sh python perm_all.py $REPO $ROOT/tmp/ppl_$TAG 0.$pct 4 $P --shared-blocks 0,16,31 --shared-budget 20 2>&1 | grep -E "DONE|shared:|Error|Traceback"
  done
  # 2. exported-layer masks + perm.bin (CPU, 60 s per missing layer; export_perm.py skips existing manifest entries)
  python export_perm.py $ROOT/tmp/wanda_$TAG $TAG .. $ROOT/tmp/perm_$TAG --sparsities 50,60,70,80 --threads 8 2>&1 | grep -vE "^\+|^INFO" | tail -3
  # 3. perplexity: permuted <=2-of-4 at 60/70/80
  for pct in 60 70 80; do ppl $TAG $REPO wanda_le2of4_perm 0.$pct --perms $ROOT/tmp/perm_$TAG/s$pct.pt; done
  # 4. perplexity: sparse + int4 (k2_comp24_w4 quantiser), dense+w4 reference first
  ppl $TAG $REPO dense+w4 0.0
  for s in 0.5 0.6 0.7; do ppl $TAG $REPO wanda+w4 $s; ppl $TAG $REPO wanda_le2of4+w4 $s; done
  for pct in 60 70; do ppl $TAG $REPO wanda_le2of4_perm+w4 0.$pct --perms $ROOT/tmp/perm_$TAG/s$pct.pt; done
done
# 5. rebuild the documents
python build_ppl.py $ROOT/weights && python build_stats.py $ROOT/weights && python build_manifest.py $ROOT/weights
echo "05_perm_ppl DONE $(date)"
