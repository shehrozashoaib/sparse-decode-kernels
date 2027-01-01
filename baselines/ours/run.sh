#!/usr/bin/env bash
# Our Flash-LLM re-implementation (flash_llm/ at the repo root; build with make there) on the reference shapes.
# One lock hold per (shape, sparsity). Logs in ../results/ours_logs/, rows in ../results/ours.csv.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
FB=${FB:-$(dirname "$0")/../../flash_llm}
OUT=${1:-$HERE/../results/ours.csv}
: > "$OUT"
mkdir -p "$HERE/../results/ours_logs"
export BLOCKS_PER_SM=${BLOCKS_PER_SM:-4}
SHAPES=("4096 4096" "11008 4096" "4096 11008" "16384 4096" "4096 16384")
for shape in "${SHAPES[@]}"; do
  set -- $shape
  for sp in 50 60 70 80 90; do
    log="$HERE/../results/ours_logs/${1}x${2}_s${sp}.log"
    # sample the SM clock while the run is going (every 0.5 s), keep the median of the samples
    ( cd "$FB" && "$ROOT/gpu_run.sh" bash -c "nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits -lms 500 > '$log.clk' & P=\$!; ./flash_bench --synthetic $1 $2 0.$sp; kill \$P" ) > "$log" 2>&1 || true
    clk=$(sort -n "$log.clk" | awk '$1>1000' | awk '{a[NR]=$1} END{print (NR? a[int((NR+1)/2)] : 0)}')
    python3 "$HERE/parse_flash_bench.py" $1 $2 $sp "$clk" "$OUT" < "$log"
    grep -q "verification failed" "$log" && echo "VERIFICATION FAILED: $log"
    tail -1 "$OUT"
  done
done
echo "done: $OUT"
