"""Render the "Real weights" section of BASELINES.md from results/baselines_real.csv (+ synthetic baselines.csv for the
real-vs-iid gap). Writes BASELINES_REAL.md; merge_results.py appends it to BASELINES.md."""
import csv
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
real = list(csv.DictReader(open(os.path.join(RES, "baselines_real.csv"))))
syn = list(csv.DictReader(open(os.path.join(RES, "baselines.csv"))))

def f(x):
    try:
        return float(x)
    except Exception:
        return None

# synthetic lookup: (kernel, source, M, K, N, sp) -> us
syn_idx = {(r["kernel"], r["source"], int(r["M"]), int(r["K"]), int(r["N"]), int(r["sparsity"])): f(r["us_median"]) for r in syn
           if "INCORRECT" not in r["notes"] and "WRONG" not in r["notes"]}
# cuBLAS per (model, layer, N)
cublas = {}
for r in real:
    if r["kernel"] == "cublas_dense_fp16" and r["source"] == "official":
        cublas[(r["model"], r["layer"], int(r["N"]))] = f(r["us_median"])

KERNELS = [("Flash-LLM official", "flashllm", "official"), ("SpInfer official", "spinfer", "official"),
           ("GeneralSparse official", "generalsparse", "official"), ("MACKO-SpMV official (N=1)", "macko_spmv", "official"),
           ("DASP official (N=1, warm-L2 self-timed)", "dasp_fp16", "official"),
           ("Sputnik fp16", "sputnik_fp16", "official"), ("cuSPARSE CSR ALG3", "cusparse_csr_alg3", "official"),
           ("cuSPARSE SpMV", "cusparse_csr_spmv", "official"),
           ("cuSPARSELt 2:4 (best alg)", "cusparselt_24_best", "official"), ("CUTLASS 2:4", "cutlass_24", "official")]
groups = defaultdict(list)  # (model, method, sp, kernel, source, N) -> rows
for r in real:
    groups[(r["model"], r["method"], int(r["sparsity"]), r["kernel"], r["source"], int(r["N"]))].append(r)

out = ["\n# Real pruned weights (weights/manifest_all.json)\n",
       "Same cold-L2 protocol as above, on the exported layers of OPT-6.7B (blocks 0/16/31: q,k,v,out 4096x4096, fc1 16384x4096, "
       "fc2 4096x16384) and LLaMA-2-7B (neuralmagic pruned50-retrained; blocks 0/16/31: q,k,v,o, gate/up 11008x4096, down 4096x11008), "
       "masks from Wanda at 50-90% (per-output-row: every row has exactly the same nnz), the SparseGPT-retrained masks of the "
       "neuralmagic 50% and 70% checkpoints, and Wanda 2:4 for cuSPARSELt/CUTLASS. Cells: median over layers of the per-layer median "
       "latency (us) / median over layers of the speedup vs cuBLAS dense on the same layer. `!` = wrong result on at least one layer. "
       "Full rows: results/baselines_real.csv.\n"]

models = sorted({r["model"] for r in real})
def ok(r):
    return "INCORRECT" not in r["notes"] and "WRONG" not in r["notes"]
for model in models:
    combos = sorted({(r["method"], int(r["sparsity"])) for r in real if r["model"] == model and r["method"] and int(r["sparsity"]) > 0},
                    key=lambda x: (x[0], x[1]))
    for method, sp in combos:
        Ns = [8, 16, 32] if method.endswith("2of4") else [1, 2, 4, 8, 16, 32]
        shapes = sorted({(int(r["M"]), int(r["K"])) for r in real if r["model"] == model and r["method"] == method and int(r["sparsity"]) == sp},
                        key=lambda x: (x[0] * x[1], x))
        n_layers = {sh: len({r["layer"] for r in real if r["model"] == model and r["method"] == method and int(r["sparsity"]) == sp
                             and (int(r["M"]), int(r["K"])) == sh}) for sh in shapes}
        out.append(f"\n## {model}, {method} {sp}%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape\n")
        out.append("Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` "
                   "for SpInfer); `-` = unsupported N.\n")
        out.append("| kernel | shape | " + " | ".join(f"N={n}" for n in Ns) + " | layers |")
        out.append("|---|---|" + "---|" * (len(Ns) + 1))
        for sh in shapes:
            v = [cublas[(model, l, 8)] for (m, l, nn) in cublas if m == model and nn == 8 and
                 any(r["layer"] == l and (int(r["M"]), int(r["K"])) == sh for r in real if r["model"] == model)]
            cells = []
            for n in Ns:
                v = [cublas[(model, l, n)] for (m, l, nn) in cublas if m == model and nn == n and
                     any(r["layer"] == l and (int(r["M"]), int(r["K"])) == sh for r in real if r["model"] == model)]
                cells.append(f"{st.median(v):.1f}" if v else "-")
            out.append(f"| cuBLAS dense fp16 | {sh[0]}x{sh[1]} | " + " | ".join(cells) + f" | {n_layers[sh]} |")
            for label, k, src in KERNELS:
                cells = []
                for n in Ns:
                    rows = [r for r in groups.get((model, method, sp, k, src, n), []) if (int(r["M"]), int(r["K"])) == sh]
                    if not rows:
                        cells.append("-")
                        continue
                    good = [r for r in rows if ok(r)]
                    bad = len(rows) - len(good)
                    missing = n_layers[sh] - len(rows)
                    note = ""
                    if bad:
                        note += f" ({bad} wrong)"
                    if missing and k == "spinfer":
                        note += f" ({missing} crashed)"
                    if not good:
                        cells.append(f"all {len(rows)} wrong")
                        continue
                    us = st.median([f(r["us_median"]) for r in good])
                    sp_up = [cublas[(r["model"], r["layer"], n)] / f(r["us_median"]) for r in good if (r["model"], r["layer"], n) in cublas]
                    cells.append(f"{us:.1f} / {st.median(sp_up):.2f}x{note}" if sp_up else f"{us:.1f}{note}")
                if any(c != "-" for c in cells):
                    out.append(f"| {label} | {sh[0]}x{sh[1]} | " + " | ".join(cells) + f" | {n_layers[sh]} |")

# real vs synthetic gap: per (kernel, shape, sp, N) median real / synthetic
out.append("""
## Correctness on real masks

- **Official Flash-LLM** returned wrong results on every layer at 50% (Wanda and SparseGPT-retrained; same register-tile overflow
  as with iid masks), on the three 4096x4096 SparseGPT-retrained 70% layers of block 0 of the nm70 checkpoint, and on the
  **o_proj / out_proj layers at 60-90% Wanda** (LLaMA block 0 at 60-90%, block 31 at 60%; OPT blocks 0 and 16 at 60-90% / 60-80%).
  Those layers have the most uneven column occupancy (tile64-nnz CV 0.3-1.2 in weights/STATS.md, vs 0.02-0.09 elsewhere): some
  256x64 tiles hold more than the 8192 nonzeros the kernel can stage, and it silently drops the rest. Flagged rows are excluded
  from the medians above and counted as `(k wrong)`.
- **Official SpInfer** crashed (illegal memory access, every Split_K) on 12 of the 207 (layer, mask) cases: the same o_proj/out_proj
  layers at 50-80% and the block-0 q/k/v SparseGPT-retrained 50% layers, all with `max_nnz_intile` >= 3136 of 4096 in some 64x64
  tile (the densest tile of an iid 50% matrix has ~2240). Counted as `(k crashed)`.
- Sputnik, cuSPARSE and cuSPARSELt were correct everywhere.

## Real masks vs synthetic iid masks (same shape, sparsity, N): median over layers of us_real / us_iid

Reading: the tensor-core kernels (Flash-LLM, SpInfer) are within 1-3% of the iid numbers wherever they are correct, because their
cost is set by the nonzero count per 64-wide K-slab and Split-K balances the slabs; the row-oriented CUDA-core kernels move with the
row-nnz distribution: Wanda masks (exactly equal nnz per row, row-nnz CV = 0) make Sputnik 5-10% *faster* than iid (whose rows have a
Poisson spread) at 70-90%, while the SparseGPT-retrained masks (row-nnz CV 0.13-0.19, min..max 751..3126 of 4096 at 50%) make
Sputnik and cuSPARSE ALG3 1.2-1.5x *slower* than iid, since the longest rows set the warp time. Pairs where the iid reference itself
was incorrect (Flash-LLM at 50%) are omitted.
""")
out.append("| kernel | model | method | sparsity | " + " | ".join(f"N={n}" for n in [8, 16, 32]) + " |")
out.append("|---|---|---|---|---|---|---|")
for model in models:
    for method, sp in sorted({(r["method"], int(r["sparsity"])) for r in real if r["model"] == model and not r["method"].endswith("2of4")}):
        for label, k, src in [kk for kk in KERNELS if kk[1] in ("flashllm", "spinfer", "sputnik_fp16", "cusparse_csr_alg3", "generalsparse", "macko_spmv")]:
            cells = []
            for n in [8, 16, 32]:
                rows = groups.get((model, method, sp, k, src, n), [])
                ratios = []
                for r in rows:
                    if not ok(r):
                        continue
                    s_us = syn_idx.get((k, src, int(r["M"]), int(r["K"]), n, sp))
                    if s_us and f(r["us_median"]):
                        ratios.append(f(r["us_median"]) / s_us)
                cells.append(f"{st.median(ratios):.2f} ({min(ratios):.2f}-{max(ratios):.2f})" if ratios else "-")
            if any(c != "-" for c in cells):
                out.append(f"| {label} | {model} | {method} | {sp}% | " + " | ".join(cells) + " |")
open(os.path.join(HERE, "BASELINES_REAL.md"), "w").write("\n".join(out) + "\n")
print("BASELINES_REAL.md written")
