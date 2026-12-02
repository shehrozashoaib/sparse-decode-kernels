#!/usr/bin/env bash
# cuSPARSELt 2:4 / CUTLASS 2:4 / cuBLAS (torch, env py312) at the reference shapes, one lock hold per shape.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${1:-$HERE/../results/cusparselt.csv}
PY=/home/shehroz/anaconda3/envs/py312/bin/python   # called directly: `conda activate` trips on set -u/-e in its hook scripts
: > "$OUT"
for shape in 4096x4096 11008x4096 4096x11008 16384x4096 4096x16384; do
  "$ROOT/gpu_run.sh" "$PY" -I "$HERE/run_24.py" --shapes $shape --out "$OUT" --iters 50
done
echo "done: $OUT"
