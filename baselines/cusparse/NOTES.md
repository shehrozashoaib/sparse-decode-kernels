# cuSPARSE CSR SpMM — baseline notes

Not a third-party repo: `bench_cusparse.cu` is our harness around NVIDIA's cuSPARSE 12.3.1 (CUDA 12.4 toolkit, anaconda
base). CSR with int32 row offsets, int32 column indices, fp16 values (48 bits per nonzero + 4 bytes per row:
14.4 bits/weight at 70%). B = X as K x N column-major fp16, C = M x N column-major fp16, compute type fp32.

Algorithms timed: `CUSPARSE_SPMM_ALG_DEFAULT`, `CUSPARSE_SPMM_CSR_ALG1`, `CSR_ALG2`, `CSR_ALG3`
(`cusparseSpMM_preprocess` run once per replica, untimed), plus `cusparseSpMV` (ALG_DEFAULT) at N = 1.
Cold L2 by replicas (>= 300 MB), 50 launches, median/p10/p90.

## Harness pitfall found on the way (fixed)
A first version reused one set of `cusparseSpMatDescr_t`/`cusparseDnMatDescr_t` for all algorithms. At N = 1 and some
shapes (11008x4096 at 80%, 16384x4096 at 50/60/90%, 4096x16384 at 50-70%) every algorithm run *after* the first one
returned garbage (`mean_rel_err` = 1.0), ALG1/ALG2/SpMV taking 40 ms instead of 64 us; each algorithm alone was correct,
compute-sanitizer reported no errors, and a 64 MB workspace did not help. cuSPARSE evidently caches algorithm state in
the descriptors. The driver now creates fresh descriptors for every (algorithm, N); with that all rows are correct.
`CUSPARSE_ALGS=<names>` and `CUSPARSE_BIGBUF=1` remain as diagnostics; `cusparseSpMM_preprocess` is only called for ALG3.

## Findings
- N = 1: all algorithms ~40 us at 4096x4096/70% = cuBLAS-dense speed (bandwidth-bound on 14.4 bits/weight).
- N >= 2: ALG_DEFAULT (= ALG1) is catastrophic for skinny dense operands (1.26 ms at N=8, 4096x4096/70%; 11 ms at
  4096x11008/70%: fp16 atomics); ALG2 is 4x better, ALG3 is the only competitive one (57 us at N=8, 102 us at N=16 for
  4096x4096/70%; it scales almost linearly with N, i.e. it does not reuse A across the N columns). Use
  `cusparse_csr_alg3` as the cuSPARSE number; at N = 1 all algorithms (and SpMV) are equivalent and bandwidth-bound.
- ALG3 results differ from the reference at the 1e-5 level (fp32 output rounding), ALG1/2 at ~2e-3 (fp16 atomics).

## Real pruned weights
ALG3 (and SpMV at N = 1) correct on all 207 real cases; 1.0-1.1x the iid latency on Wanda masks, 1.1-1.5x on the SparseGPT-retrained
masks (row imbalance, as for Sputnik).
