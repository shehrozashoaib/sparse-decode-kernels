#!/usr/bin/env bash
# Accuracy-matched study, part 3: SparseGPT (our implementation, weights/scripts/sparsegpt_prune.py) with the unconstrained,
# <= 2-of-4 and exact-2:4 mask rules; whole-model perplexity on the same grid as 97_iso_ppl.sh, plus int4 (RTN, K2-w4 quantiser)
# follow-up perplexity in the same run (--also-w4). Masks of blocks 0/16/31 are exported for the kernel harness at the
# sparsities the latency sweep uses (50/55/60/65/70/75%) -> weights/manifest_iso.json (model "<tag>:sgpt*").
# Order: key points first (50/60/70 both methods, 2:4), then 55/65/75, then the 2.5% grid, then OPT-1.3B. Resumable.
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
sg() { # tag repo method sparsity export(0/1)
  local tag=$1 repo=$2 method=$3 s=$4 exp=$5
  if have $tag $method $s; then echo "skip sgpt $tag $method $s"; return 0; fi
  local x=""; [ "$exp" = 1 ] && x="--export --export-blocks 0,16,31 --export-root $ROOT/weights"
  echo "[$(date '+%H:%M:%S')] sgpt $tag $method $s export=$exp"
  $ROOT/gpu_run.sh python sparsegpt_prune.py $repo $ROOT/tmp/ppl_$tag $method $s $OUT --tag $tag --also-w4 $x 2>&1 | grep -E "RESULT|exported|Error|Traceback|out of memory|block 31"
}
LL="llama2-7b-nm50 neuralmagic/Llama-2-7b-pruned50-retrained"
OP="opt-6.7b facebook/opt-6.7b"
for spec in "$LL" "$OP"; do set -- $spec
  for s in 0.5 0.6 0.7; do sg $1 $2 sgpt $s 1; sg $1 $2 sgpt_le2of4 $s 1; done
  sg $1 $2 sgpt_2of4 0.5 1
done
for spec in "$LL" "$OP"; do set -- $spec
  for s in 0.55 0.65 0.75; do sg $1 $2 sgpt $s 1; sg $1 $2 sgpt_le2of4 $s 1; done
done
for spec in "$LL" "$OP"; do set -- $spec
  for s in 0.525 0.575 0.625 0.675 0.725; do sg $1 $2 sgpt $s 0; sg $1 $2 sgpt_le2of4 $s 0; done
done
# OPT-1.3B deliberately excluded: SparseGPT gives 26.9 ppl at 50% on it in this environment (published 17.46) while OPT-6.7B reproduces 11.55 exactly; see JOURNAL 2026-11-29 23:40.
python build_ppl.py $ROOT/weights && echo "PPL.md rebuilt"
cd $ROOT/results && python iso_ppl.py
echo "99a_sgpt_ppl done $(date)"
