#!/usr/bin/env bash
# usage: ./gpu_run.sh microbench/run_with_clock.sh <binary> <logfile>   (samples SM clock at 100 ms during the run)
set -u
bin=$1; log=$2; dir=$(dirname "$log")
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader -lms 100 > "$dir/$(basename "$bin").clock.csv" &
smi=$!
sleep 0.3
"$bin" > "$log" 2>&1
rc=$?
kill $smi 2>/dev/null; wait $smi 2>/dev/null
awk -F', ' 'NR>1 {gsub(/ MHz/,"",$2); if ($2+0 > 300) {n++; s+=$2; if (min==""||$2<min) min=$2; if ($2>max) max=$2}} END {if (n) printf("SM clock during run (samples>300 MHz): n=%d min=%d mean=%.0f max=%d MHz\n", n, min, s/n, max)}' "$dir/$(basename "$bin").clock.csv" | tee -a "$log"
exit $rc
