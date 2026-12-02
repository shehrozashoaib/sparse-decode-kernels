#!/usr/bin/env bash
# Sweep the official Flash-LLM SpMM over the reference shapes (PLAN.md), cold L2, through the GPU lock.
# One lock hold per (shape, sparsity): ~10-20 s each. Output: ../results/flashllm.csv (truncated first).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/../results/flashllm.csv}
: > "$OUT"
SHAPES=("4096 4096" "11008 4096" "4096 11008" "16384 4096" "4096 16384")
for shape in "${SHAPES[@]}"; do
  set -- $shape
  for sp in 50 60 70 80 90; do
    extra=""
    [ "$sp" = 50 ] && extra="--cublas-N 1,2,4,8,16,32"   # dense reference once per shape
    "$ROOT/gpu_run.sh" "$HERE/bench_flashllm" $1 $2 $sp 8,16,32 "$OUT" --iters 50 $extra 2>&1 | grep -v "^   N=" || true
  done
done
echo "done: $OUT"
