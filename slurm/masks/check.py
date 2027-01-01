"""Recreated masks against the statistics recorded in the repository's manifests. usage: check.py new.json ref.json tol"""
import json, sys
new, ref = (json.load(open(f)) for f in sys.argv[1:3]); tol = float(sys.argv[3])
key = lambda e, m: (e["model"].split(":")[0], e["layer"], m["method"], round(m["sparsity"], 3))
R = {key(e, m): m for e in ref for m in e["masks"]}; n = bad = exact = 0; worst = 0
for e in new:
    for m in e["masks"]:
        r = R.get(key(e, m))
        if r is None: continue
        n += 1; d = abs(m["sparsity_actual"] - r["sparsity_actual"]); same = d < 1e-4
        for f in ("col_nnz", "tile64_nnz", "row_nnz"):
            if f in m and f in r:
                x = abs(m[f]["std"] - r[f]["std"]) / max(r[f]["mean"], 1); d = max(d, x); same &= m[f] == r[f]
        exact += same; worst = max(worst, d); bad += d > tol
print(f"{n} masks compared, {exact} with identical statistics, worst difference {worst:.2e}, {bad} above {tol}"); sys.exit(bad > 0 or n == 0)
