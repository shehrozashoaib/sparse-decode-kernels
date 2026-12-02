#!/usr/bin/env bash
# Runs the sweeps that are ready, one after the other (each holds the GPU lock only per shape/sparsity).
HERE=$(cd "$(dirname "$0")" && pwd)
"$HERE/cusparse/run.sh" > "$HERE/results/cusparse.log" 2>&1
"$HERE/sputnik/run.sh" > "$HERE/results/sputnik.log" 2>&1
"$HERE/cusparselt/run.sh" > "$HERE/results/cusparselt.log" 2>&1
"$HERE/ours/run.sh" > "$HERE/results/ours.log" 2>&1
echo chain done
