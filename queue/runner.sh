#!/usr/bin/env bash
# Agent-independent job runner. Executes queue/pending/*.sh in name order, one at a time, forever.
# Each job is a self-contained bash script; GPU commands inside use ../gpu_run.sh or sweep.py (which does).
# Start (survives terminal and agent death):   setsid nohup bash queue/runner.sh > queue/logs/runner.log 2>&1 &
# Status: ls queue/{pending,running,done,failed}; tail queue/logs/<job>.log.  Stop: touch queue/STOP
Q=/home/shehroz/sparse_llm/research/queue
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312
while true; do
  [ -f "$Q/STOP" ] && { echo "$(date) STOP file present, exiting"; exit 0; }
  job=$(ls "$Q"/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$job" ]; then sleep 60; continue; fi
  name=$(basename "$job" .sh)
  mv "$job" "$Q/running/$name.sh"
  echo "$(date) START $name" | tee -a "$Q/logs/runner.log"
  if bash "$Q/running/$name.sh" > "$Q/logs/$name.log" 2>&1; then
    mv "$Q/running/$name.sh" "$Q/done/$name.sh"; echo "$(date) DONE  $name" | tee -a "$Q/logs/runner.log"
  else
    mv "$Q/running/$name.sh" "$Q/failed/$name.sh"; echo "$(date) FAIL  $name (see logs/$name.log)" | tee -a "$Q/logs/runner.log"
  fi
done
