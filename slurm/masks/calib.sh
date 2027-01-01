#!/bin/bash
. ~/sparse-weights/env.sh; nvidia-smi -L; rc=0
for x in "llama2-7b-nm50 neuralmagic/Llama-2-7b-pruned50-retrained" "opt-6.7b facebook/opt-6.7b" "llama2-7b-nm70 neuralmagic/Llama-2-7b-pruned70-retrained"; do set -- $x
[ -f $D/work/$1/calib.pt ] || python wanda_prune.py calib $2 $D/work/$1 || rc=1; done; date; exit $rc
