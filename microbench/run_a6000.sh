#!/bin/bash
# Slurm: run the four microbenchmarks (sm_86 build) and log the SM clock.
cd "$(dirname "$0")/build_sm86" || exit 1
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit,ecc.mode.current,memory.total --format=csv
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
rc=0; for b in issue smem cpasync loaded_latency; do bash ../run_with_clock.sh ./$b ../logs_A6000/$b.txt || { echo "$b FAILED"; rc=1; }; done; exit $rc
