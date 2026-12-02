# cuSPARSELt 2:4 / CUTLASS 2:4 / cuBLAS dense (torch) — baseline notes

`run_24.py` is adapted from `/home/shehroz/sparse_llm/profile/profile_24.py` (same product, same 2:4 magnitude pruning,
same 256 MB read-flush between launches) and writes rows in the common CSV format. torch 2.10+cu128 (env py312) ships its
own cuSPARSELt (`nvidia/cusparselt`, libcusparseLt.so.0) and the CUTLASS 2:4 kernels; the C++ drivers use the CUDA 12.4
toolkit instead, so cuBLAS appears twice in the results (source `official` from cublasGemmEx in bench_flashllm, source
`torch` from `W @ X`), which cross-checks the two harnesses (they agree within ~1 us).

- cuSPARSELt requires N % 8 == 0: rows for N in {8, 16, 32} only. `cusparselt_24` uses torch's default algorithm id,
  `cusparselt_24_best` the id returned by `torch._cslt_sparse_mm_search` (recorded in notes).
- `cutlass_24` is torch's CUTLASS 2:4 backend (`SparseSemiStructuredTensor._FORCE_CUTLASS`).
- Format: 2:4 packs 2 of 4 values + 2-bit metadata = 10 bits/weight (cuSPARSELt packed buffer), fixed 50% sparsity.
- Sparsity column is 50 for the 2:4 rows (0 for the dense torch cuBLAS rows).
