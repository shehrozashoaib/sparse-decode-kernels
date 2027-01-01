#!/bin/bash
# usage: export.sh <tag> [nonzero pct]
. ~/sparse-weights/env.sh; X=; [ -n "$2" ] && X="--nonzero-method sparsegpt_retrained --nonzero-pct $2"
python wanda_prune.py export $D/work/$1 $1 $D/weights $X || exit 1; date
