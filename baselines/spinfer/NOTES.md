# SpInfer (official) — baseline notes

Repo: https://github.com/HPMLL/SpInfer_EuroSys25, commit 2410ef7 (2025-04-02), cloned to `SpInfer/`.
Paper: Fan et al., "SpInfer: Leveraging Low-Level Sparsity for Efficient Large Language Model Inference on GPUs",
EuroSys'25. Format: TCA-BME (Tensor-Core-Aware Bitmap Encoding): 8x8 bitmaps (64 bits) + fp16 values, three-level
tile offsets (8x8 local / 16x64 median / 64x64 global). Kernel: `SpMM_SplitK_API_bitmap_v3` (tensor cores, Split-K),
derived from Flash-LLM's code base.

## What was changed in the official code
Nothing in the sources. `build/Makefile` already targets `SMS=89`; it was invoked with `CUDA_PATH=/home/shehroz/anaconda3`
and `INCLUDES=-I.../targets/x86_64-linux/include` because it hardcodes `/usr/local/cuda` (= CUDA 11.7 here).
The conda environment of the repo (`spinfer.yml`, gcc 7.3, CUDA 12.6) was not recreated; gcc 11.4 + nvcc 12.4 build it.

## What was NOT used
`kernel_benchmark/spmm_test.cu`: same warm-L2 methodology as Flash-LLM's (10000 back-to-back launches, one event pair,
A filled with 1.0), needs the sputnik/sparTA/cuSPARSELt third-party builds. Our driver `bench_spinfer.cu` links the
official `libSpMM_API.so` and calls the official `InitSparseMatrixA_bitmap(A, M, K, 8, 16, 64, 8, 64, 64, ...)` exactly
as `spmm_test.cu` does (same tile arguments, `max_nnz_intile` rounded up to a multiple of 64), then times
`SpMM_SplitK_API_bitmap_v3` with the cold-L2 protocol (replicas >= 300 MB, 50 launches, median/p10/p90), Split_K swept.

## SpInfer's bundled Flash-LLM
`kernel_benchmark/Flashllm_utils.cuh` is a header-only copy of Flash-LLM (namespace `flash_llm_utils`); SpInfer's
figure 10 compares against it with `InitSparseMatrixA_API_NoReorder`. The driver also times that copy (kernel
`flashllm_noreorder`, source `spinfer-bundled`) so the two Flash-LLM builds can be compared: they agree within ~1 us.

## Findings
- N support identical to Flash-LLM: {8, 16, 32, 64, 128} (N = 1, 2, 4 unsupported).
- Split_K: same batching arithmetic as Flash-LLM; an invalid value (e.g. K=4096, Split_K=12) is an **illegal memory
  access** here (Flash-LLM only returns garbage). Filtered by `splitk_valid`.
- Format size at random sparsity: 5.85 bits/weight at 70% (vs 9.6 for Tiled-CSL, 14.4 for CSR): 16 bits per nonzero + 1
  bit per weight + offsets.
- Correct at 50% (unlike Flash-LLM): the bitmap tiles have no fixed register budget per tile.

## Files
`build.sh` (library + driver), `run.sh` (sweep -> `../results/spinfer.csv`), `bench_spinfer.cu`.

## Real pruned weights (run_real.py, results/baselines_real.csv)
`--dense/--mask/--tag` as for the other drivers. SpInfer crashed with an illegal memory access (every Split_K; the process is then
unusable, so the whole (layer, mask) case is missing) on 12 of 207 real cases: the o_proj / out_proj layers at 50-80% and the
block-0 q/k/v SparseGPT-retrained 50% layers of LLaMA, all with `max_nnz_intile` >= 3136 (of 4096) in their densest 64x64 tile;
the iid 50% matrices it handled have ~2240. The kernel sizes its shared-memory value staging from `max_nnz_intile` and evidently has
a hard ceiling around 3000 nonzeros per 64x64 tile. Where it runs, real-mask latency equals the iid latency within 1-3%.
