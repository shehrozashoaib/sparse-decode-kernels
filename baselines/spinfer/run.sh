#!/usr/bin/env bash
# Sweep official SpInfer (+ its bundled Flash-LLM copy) over the reference shapes, cold L2, one lock hold per
# (shape, sparsity). Output: ../results/spinfer.csv
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/../results/spinfer.csv}
: > "$OUT"
SHAPES=("4096 4096" "11008 4096" "4096 11008" "16384 4096" "4096 16384")
for shape in "${SHAPES[@]}"; do
  set -- $shape
  for sp in 50 60 70 80 90; do
    "$ROOT/gpu_run.sh" "$HERE/bench_spinfer" $1 $2 $sp 8,16,32 "$OUT" --iters 50 2>&1 | grep -v "^   " || echo "FAILED: $1 $2 $sp"
  done
done
echo "done: $OUT"
