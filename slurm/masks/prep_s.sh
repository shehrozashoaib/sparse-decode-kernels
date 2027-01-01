#!/bin/bash
. ~/sparse-weights/env.sh; W=$D/weights; R=$S/..
for t in llama2-7b-nm50 opt-6.7b; do ln -f $D/sgpt_$t/$t/*.mask.bin $W/$t/ || exit 1; done
python - <<'P' || exit 1
import json, os
D = os.path.expanduser("~/sparse-weights/"); m = []; ok = True
ref = {(r["model"], r["method"], round(r["sparsity_target"], 3)): r["ppl"] for r in map(json.loads, open(os.path.expanduser("~/sparse-decode-kernels/weights/ppl_results.jsonl")))}
for t in ("llama2-7b-nm50", "opt-6.7b"):
    m += json.load(open(D + f"sgpt_{t}/manifest_iso.json"))
    for r in map(json.loads, open(D + f"sgpt_{t}/ppl.jsonl")):
        p = ref.get((t, r["method"], round(r["sparsity_target"], 3))); print(t, r["method"], r["sparsity_target"], f"ppl {r['ppl']:.3f} recorded {p:.3f}"); ok &= abs(r["ppl"] / p - 1) < 0.02
json.dump(m, open(D + "weights/manifest_sgpt.json", "w"), indent=1); print("entries", len(m), "masks", sum(len(e["masks"]) for e in m)); raise SystemExit(not ok)
P
python $D/check.py $W/manifest_sgpt.json $R/manifest_iso.json 0.02 && touch $W/READY_s; ls $W/READY_s; date
