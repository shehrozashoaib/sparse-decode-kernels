"""Merge results/*.csv into results/baselines.csv and render BASELINES.md (one table per shape + ours-vs-official)."""
import csv
import glob
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PARTS = ["flashllm", "spinfer", "cusparse", "sputnik", "cusparselt", "ours", "newbase"]
rows = []
for p in PARTS:
    f = os.path.join(RES, p + ".csv")
    if os.path.exists(f):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
cols = ["kernel", "source", "M", "K", "N", "sparsity", "us_median", "us_p10", "us_p90", "format_bits_per_weight",
        "effective_GBps", "dense_equiv_GBps", "sm_clock_MHz", "notes"]
with open(os.path.join(RES, "baselines.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})

def num(x):
    try:
        return float(x)
    except Exception:
        return None

# index: (kernel, source, M, K, N, sp) -> row
idx = {}
for r in rows:
    idx[(r["kernel"], r["source"], int(r["M"]), int(r["K"]), int(r["N"]), int(r["sparsity"]))] = r
shapes = sorted({(int(r["M"]), int(r["K"])) for r in rows}, key=lambda s: (s[0] * s[1], s))
Ns = [1, 2, 4, 8, 16, 32]
SPS = [50, 60, 70, 80, 90]

def cell(r):
    if r is None:
        return "-"
    t = num(r["us_median"])
    s = f"{t:.1f}"
    if "INCORRECT" in r.get("notes", "") or "WRONG" in r.get("notes", ""):
        s += "!"
    return s

def cublas(M, K, N):
    r = idx.get(("cublas_dense_fp16", "official", M, K, N, 50))
    return r

KERNELS = [  # (label, kernel, source, sparsity-dependent?)
    ("cuBLAS dense fp16 (cublasGemmEx)", "cublas_dense_fp16", "official", False),
    ("cuBLAS dense fp16 (torch)", "cublas_dense_fp16", "torch", False),
    ("cuSPARSELt 2:4 (best alg)", "cusparselt_24_best", "official", False),
    ("cuSPARSELt 2:4 (default alg)", "cusparselt_24", "official", False),
    ("CUTLASS 2:4 (torch)", "cutlass_24", "official", False),
    ("Flash-LLM official (reorder)", "flashllm", "official", True),
    ("Flash-LLM official (no reorder)", "flashllm_noreorder", "official", True),
    ("Flash-LLM (SpInfer-bundled copy)", "flashllm_noreorder", "spinfer-bundled", True),
    ("Flash-LLM re-impl (ours)", "flashllm_reimpl", "ours", True),
    ("Flash-LLM re-impl + reorder (ours)", "flashllm_reimpl_reorder", "ours", True),
    ("SpInfer official", "spinfer", "official", True),
    ("GeneralSparse official (ATC'25, CUDA cores)", "generalsparse", "official", True),
    ("MACKO-SpMV official (N=1, CUDA cores)", "macko_spmv", "official", True),
    ("DASP official (N=1, TC; WARM-L2 self-timed)", "dasp_fp16", "official", True),
    ("bitmap (ours)", "bitmap", "ours", True),
    ("Sputnik fp16", "sputnik_fp16", "official", True),
    ("Sputnik fp32", "sputnik_fp32", "official", True),
    ("cuSPARSE CSR ALG3", "cusparse_csr_alg3", "official", True),
    ("cuSPARSE CSR ALG2", "cusparse_csr_alg2", "official", True),
    ("cuSPARSE CSR default/ALG1", "cusparse_csr_default", "official", True),
    ("cuSPARSE CSR SpMV (N=1)", "cusparse_csr_spmv", "official", True),
    ("dense GEMM (ours)", "dense_gemm", "ours", False),
]

out = []
out.append("# Baselines on RTX 4090 (sm_89, CUDA 12.4), cold L2\n")
out.append("All numbers: median latency in microseconds of one launch (>= 20 timed launches after warm-ups, every launch "
           "reading a different replica of the weights, >= 300 MB rotated; torch rows use a 256 MB read-flush instead). "
           "fp16 weights and activations, fp32 accumulation. Random weights with exactly the stated fraction of zeros at "
           "uniformly random positions (2:4 rows: magnitude 2:4, fixed 50%). `!` = the kernel returned a wrong result "
           "(see notes column / NOTES.md); `-` = not supported or not run. Full data with p10/p90, bits/weight, GB/s and "
           "SM clock: `results/baselines.csv`. Per-baseline build/patch notes: `<name>/NOTES.md`.\n")
out.append("Supported N: Flash-LLM and SpInfer dispatch only N in {8,16,32,64,128,k*128} (N = 1, 2, 4 unsupported); "
           "cuSPARSELt needs N % 8 == 0; Sputnik fp16 needs even N; our flash_bench reports N in {1, 8, 16, 32}.\n")

for (M, K) in shapes:
    out.append(f"\n## W = {M} x {K}  (dense fp16 = {M*K*2/1e6:.1f} MB)\n")
    # sparsity-independent kernels: one line each, columns = N
    out.append("| kernel (sparsity-independent) | " + " | ".join(f"N={n}" for n in Ns) + " |")
    out.append("|---|" + "---|" * len(Ns))
    for label, k, src, dep in KERNELS:
        if dep:
            continue
        cells = []
        for n in Ns:
            r = None
            for sp in (50, 0):
                r = r or idx.get((k, src, M, K, n, sp))
            cells.append(cell(r))
        if any(c != "-" for c in cells):
            out.append(f"| {label} | " + " | ".join(cells) + " |")
    for n in Ns:
        present = [(label, k, src) for label, k, src, dep in KERNELS if dep and any(idx.get((k, src, M, K, n, sp)) for sp in SPS)]
        if not present:
            continue
        cb = cublas(M, K, n)
        cbs = f" (cuBLAS dense: {cell(cb)} us)" if cb else ""
        out.append(f"\n**N = {n}**{cbs}: us at sparsity 50 / 60 / 70 / 80 / 90 %\n")
        out.append("| kernel | " + " | ".join(f"{sp}%" for sp in SPS) + " | bits/w @70% |")
        out.append("|---|" + "---|" * (len(SPS) + 1))
        for label, k, src in present:
            cells = [cell(idx.get((k, src, M, K, n, sp))) for sp in SPS]
            r70 = idx.get((k, src, M, K, n, 70))
            bw = f"{num(r70['format_bits_per_weight']):.2f}" if r70 and num(r70["format_bits_per_weight"]) else "-"
            out.append(f"| {label} | " + " | ".join(cells) + f" | {bw} |")

out.append("""
## Observations (RTX 4090, cold L2, random sparsity)

- **cuBLAS dense** is 100-101 us for the 90 MB LLaMA MLP shapes at N <= 16 (~900 GB/s, DRAM-bound), 114 us at N=32.
- **Official Flash-LLM** beats dense only from 60% sparsity on (63.5 us at 70%, 26.6 us at 90% for 4096x11008 N=8:
  710-850 GB/s of its 9.6-bit/weight format). At **50% it is both slower than cuBLAS and wrong** (register-tile
  overflow, see flash_llm/NOTES.md). N = 1, 2, 4 are not supported. Reordering makes no difference here.
- **SpInfer** is the strongest published kernel at 50-80% (61 / 44 / 37 us at 50 / 70 / 80% for 4096x11008 N=8, with a
  5.9-bit/weight format at 70%) but flattens at 90% (33.7 us, 2.65 bits/weight = only ~440 GB/s of format: it becomes
  compute/issue-bound, and Flash-LLM overtakes it at 90%).
- **Sputnik fp16** (CUDA cores) is 1.4x slower than Flash-LLM at 70% and never beats cuBLAS below 80%; it does support
  all N >= 2 with flat cost. **cuSPARSE CSR**: only ALG3 is usable for N >= 2 and its cost grows ~linearly with N
  (2x dense at N=8/70%); ALG_DEFAULT/ALG1 are 100-300x slower than dense (fp16 atomics). At N = 1 cuSPARSE SpMV is
  bandwidth-bound on 14.4 bits/weight (117 us at 70% vs 100 us dense).
- **cuSPARSELt 2:4** (best algorithm from the search) is 75-78 us for the 90 MB shapes at N in {8,16,32}: 1.3x over dense
  with a 9.0 bit/weight format (~650 GB/s); torch's default algorithm id is 1.5x slower than the searched one; the
  CUTLASS 2:4 path is slower than dense.
- **Our re-implementation vs official Flash-LLM** (table below): ours is 7% faster in the median (ratio 0.93), 10-25%
  faster at 4096x4096 and at 50-80% elsewhere, and 0-20% slower at 90% for the tall/wide shapes (where the official
  kernel's Split_K=8 and 2x larger M-tile hide latency better). So the Flash-LLM numbers measured so far in this program
  were slightly optimistic for Flash-LLM at <= 80% and slightly pessimistic at 90%; the bottleneck conclusions hold.
  Both our bitmap kernel and SpInfer's bitmap format are 5.8-5.9 bits/weight at 70%; SpInfer is faster than our bitmap
  kernel at 70-90% (43.9 vs 49 us, 33.7 vs 44 us) and equal at 50%.
""")

# ours vs official Flash-LLM
out.append("\n## Our Flash-LLM re-implementation vs the official kernel\n")
out.append("Ratio = ours / official (median us). < 1: ours faster. Official = `flashllm` (with reordering) at its best "
           "Split_K; ours = `flashllm_reimpl` (Tiled-CSL, BLOCKS_PER_SM=4). Both read the same random matrix.\n")
out.append("| shape | N | " + " | ".join(f"{sp}%" for sp in SPS) + " |")
out.append("|---|---|" + "---|" * len(SPS))
ratios = []
for (M, K) in shapes:
    for n in (8, 16, 32):
        cells = []
        for sp in SPS:
            o = idx.get(("flashllm_reimpl", "ours", M, K, n, sp))
            f = idx.get(("flashllm", "official", M, K, n, sp))
            if o and f and num(o["us_median"]) and num(f["us_median"]):
                rt = num(o["us_median"]) / num(f["us_median"])
                flag = "!" if "INCORRECT" in f.get("notes", "") else ""
                cells.append(f"{num(o['us_median']):.1f} / {num(f['us_median']):.1f}{flag} = {rt:.2f}")
                if not flag:
                    ratios.append(rt)
            else:
                cells.append("-")
        out.append(f"| {M}x{K} | {n} | " + " | ".join(cells) + " |")
if ratios:
    ratios.sort()
    out.append(f"\nOver {len(ratios)} (shape, N, sparsity) points with a correct official result: ours/official median "
               f"{ratios[len(ratios)//2]:.2f}, min {ratios[0]:.2f}, max {ratios[-1]:.2f}.")
real_md = os.path.join(HERE, "BASELINES_REAL.md")
if os.path.exists(real_md):
    out.append(open(real_md).read())
with open(os.path.join(HERE, "BASELINES.md"), "w") as fh:
    fh.write("\n".join(out) + "\n")
print(f"{len(rows)} rows -> results/baselines.csv; BASELINES.md written")
