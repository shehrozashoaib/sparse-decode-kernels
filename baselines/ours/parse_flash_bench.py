"""Parse one `flash_bench --synthetic M K sp` output (our Flash-LLM re-implementation) into baselines.csv rows.

flash_bench reports, per kernel and N in {1, 8, 16, 32}, the median of 5 trials of 20 CUDA-graph replays over all
replicas (>= 300 MB rotated), i.e. an average per launch; no per-launch distribution -> us_p10/us_p90 left empty.
usage: parse_flash_bench.py M K sparsity_pct sm_clock_MHz out.csv < flash_bench.log
"""
import os
import re
import sys

M, K, sp, clk, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
text = sys.stdin.read()
# kernel names appear in both the correctness table and the latency table; keep only the latency table for timings
lat = text[text.find("Latency of one pass"):] if "Latency of one pass" in text else ""
bits = {}
for name, key in (("dense fp16", "dense"), ("Tiled-CSL + reorder", "csl_ro"), ("Tiled-CSL", "csl"), ("bitmap", "bitmap")):
    m = re.search(r"^" + re.escape(name) + r"\s+([\d.]+)\s+([\d.]+)\s+(\d+)$", text, re.M)
    if m and key not in bits:
        bits[key] = (float(m.group(2)), int(m.group(3)))
rows = {"cuBLAS (dense)": ("cublas_dense_fp16", "ours-harness", "dense"),
        "ours: dense": ("dense_gemm", "ours", "dense"),
        "Tiled-CSL (Flash-LLM)": ("flashllm_reimpl", "ours", "csl"),
        "Tiled-CSL + reorder": ("flashllm_reimpl_reorder", "ours", "csl_ro"),
        "bitmap": ("bitmap", "ours", "bitmap")}
Ns = [1, 8, 16, 32]
header = ("kernel,source,M,K,N,sparsity,us_median,us_p10,us_p90,format_bits_per_weight,effective_GBps,"
          "dense_equiv_GBps,sm_clock_MHz,notes\n")
fresh = not os.path.exists(out) or os.path.getsize(out) == 0
with open(out, "a") as f:
    if fresh:
        f.write(header)
    for label, (kernel, source, fkey) in rows.items():
        m = re.search(r"^" + re.escape(label) + r"\s+(.*)$", lat, re.M)
        if not m or fkey not in bits:
            continue
        us = [float(v) for v in re.findall(r"([\d.]+)us", m.group(1))]
        bpw, reps = bits[fkey]
        fmt_bytes = bpw / 8 * M * K
        for N, t in zip(Ns, us):
            f.write(f"{kernel},{source},{M},{K},{N},{sp},{t:.1f},,,{bpw:.3f},{fmt_bytes / t / 1e3:.1f},{M * K * 2 / t / 1e3:.1f},{clk},"
                    f"graph-replay avg;median of 5x20;replicas={reps};BLOCKS_PER_SM={os.environ.get('BLOCKS_PER_SM', '4')}\n")
