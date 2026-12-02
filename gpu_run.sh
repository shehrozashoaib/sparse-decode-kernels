#!/usr/bin/env bash
# Serialises GPU use between agents. Every benchmark/pruning/profiling command goes through this:
#     /home/shehroz/sparse_llm/research/gpu_run.sh <command...>
# Compilation does NOT need the lock. Hold it only for the GPU-touching step. Waits up to 4 h.
exec flock -w 14400 /home/shehroz/sparse_llm/research/.gpu.lock "$@"
