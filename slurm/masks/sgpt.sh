#!/bin/bash
# SparseGPT masks used by the latency study. usage: sgpt.sh <tag> <repo>      (resumable)
. ~/sparse-weights/env.sh; T=$1 R=$2 X=$D/sgpt_$1 O=$D/sgpt_$1/ppl.jsonl; touch $O; rc=0
run(){ python - $O $1 $2 <<'P' && return
import json,sys
sys.exit(0 if any(r["method"]==sys.argv[2] and abs(r["sparsity_target"]-float(sys.argv[3]))<1e-6 for r in map(json.loads,open(sys.argv[1]))) else 1)
P
python sparsegpt_prune.py $R $D/work $1 $2 $O --tag $T --export --export-blocks 0,16,31 --export-root $X 2>&1 | grep -E "RESULT|exported|Error|Traceback|out of memory|block 31" ; [ ${PIPESTATUS[0]} = 0 ] || rc=1; }
for s in 0.5 0.6 0.7 0.55 0.65 0.75; do run sgpt $s; run sgpt_le2of4 $s; done; run sgpt_2of4 0.5; date; echo rc=$rc; exit $rc
