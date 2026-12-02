#!/usr/bin/env bash
# Sweep over the reference shapes, cold L2, one GPU-lock hold per (shape, sparsity). Output: ../results/cusparse.csv
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/../results/cusparse.csv}
: > "$OUT"
SHAPES=("4096 4096" "11008 4096" "4096 11008" "16384 4096" "4096 16384")
for shape in "${SHAPES[@]}"; do
  set -- $shape
  for sp in 50 60 70 80 90; do
    "$ROOT/gpu_run.sh" "$HERE/bench_cusparse" $1 $2 $sp 1,2,4,8,16,32 "$OUT" --iters 50 || echo "FAILED: $1 $2 $sp"
  done
done
echo "done: $OUT"
