#!/bin/bash
. ~/sparse-weights/env.sh; W=$D/weights; R=$S/..
for t in opt-6.7b llama2-7b-nm50; do python export_iso.py $D/work/$t $t $W --sparsities 55,65,75 --threads 12 || exit 1; done
python build_manifest.py $W && python $D/check.py $W/manifest_all.json $R/manifest_all.json 0.002 && python $D/check.py $W/manifest_iso.json $R/manifest_iso.json 0.005 && touch $W/READY_w; ls $W/READY_w; date
