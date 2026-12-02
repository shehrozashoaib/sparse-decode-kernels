# MACKO-SpMV (official) — baseline notes

Repo: https://github.com/vlejd/macko_spmv, commit 9e66123 (2026-01-24), cloned to `macko_spmv/`. Paper: Macko & Boza,
"MACKO-SpMV", arXiv 2511.13061 (Nov 2025). Format: CSR-like with fp16 values and 4-bit fixed-width column deltas (a gap of
more than 16 columns is bridged by an explicit zero entry); kernel: one warp per row, 8 entries per lane per step, split by
`__shfl` prefix sums of the deltas; fp16 output. N = 1 SpMV only (small-batch SpMM is the paper's stated future work).

## Build (no source patches)
The kernels and the CPU compressor are header-only (`src/macko_spmv/cuda/kernels.cuh`, `cpu_compressor.cuh`); the Python
package JIT-compiles them through torch. We do not use the Python package: `bench_macko.cu` includes those two headers and
launches `macko_spmv<true>` exactly as the repo's `c_benchmarking/benchmark.cu` does (grid UPDIV(M, 32), block (32, 32),
alpha 1, beta 0), after compressing with the repo's `compress_rows_cpu`. Built with nvcc 12.4 for sm_89 (`build.sh`).

## Protocol differences vs the repo's benchmark
The repo's benchmark also flushes L2 (2x L2 size memset) before each timed launch and reports min/mean; ours rotates >= 300 MB
of format replicas and reports median/p10/p90 of 50 launches, with the cuBLAS fp32-accumulate reference for correctness.

## Findings (synthetic iid, cold L2, N = 1; results/newbase.csv)
- Correct on all 25 synthetic cases (max_rel_err <= 4e-4). Format 10.0 / 6.0 / 2.46 bits/weight at 50 / 70 / 90% (the paper's
  1.25 x 16(1-s) + padding; padding entries are 0.3% at 70% and ~20% of nnz at 90% for K = 11008).
- 4096x4096: 27.3 / 18.1 / 11.3 us at 50 / 70 / 90% vs cuBLAS 40.7 (1.49x / 2.25x / 3.6x) and vs cold cuSPARSE SpMV 64 / 40 / 19.
  4096x11008: 64.5 / 40.9 / 20.4 us vs cuBLAS 100.1 (1.55x / 2.45x / 4.9x). It reaches 650-760 GB/s of its format at 50-70% and
  ~750 GB/s at 90%: the best N = 1 number of any baseline at every sparsity, and at N = 1 it beats SpInfer's N = 8 cost
  (26.6 / 20.4 / 16.1 us at 4096x4096) at <= 80%; SpInfer/Flash-LLM at N = 8 are faster only at 90%.
- The repo's own RTX 4090 results (c_benchmarking/results_16bit) are consistent with these (they flush L2 too).
- Real masks: run by queue/15_baselines_new.sh (rows in results/baselines_real.csv, kernel `macko_spmv`).
