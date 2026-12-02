# GeneralSparse (official) — baseline notes

Repo: https://github.com/Wangyaoyuu/GeneralSparse, commit 824d9a8 (2026-02-04), cloned to `GeneralSparse/`. Paper: Wang,
Guo, Xiao, Chen, Tan, "GeneralSparse: Bridging the Gap in SpMM for Pruned Large Language Model Inference on GPUs", USENIX
ATC'25. Offline code generator: for one sparse matrix and one dense width N it enumerates work divisions (thread / warp /
block rows, bitmap-marked row boundaries, interleaved storage) and reductions, generates a CUDA program per candidate
(`data_source/<id>/kernel_file.cu` + the reformatted arrays as files), compiles and runs each (10000 launches, warm L2) and
the fastest wins. CUDA cores, fp16 values, 16-bit column indices (`unsigned short`) + per-warp/thread metadata.

## Build / configuration (no source patches)
- `make token_test -j16 CXX="g++ -B/usr/bin"` (the anaconda `ld` on PATH cannot link against the system glibc).
- `global_config.json`: `ROOT_PATH_STR` and `spmv_header_file` point at this clone (the README asks for exactly this);
  `HALF=true`, `KERNAL_REPEAT_TIME`, `DENSE_MATRIX_SIZE` left as shipped. `token_test.cc` had the author's absolute log paths;
  replaced by the same global search/replace the README prescribes (log file names only).
- `cuda_code/make_kernel.sh` (the per-candidate compile script, copied into every candidate directory): `-arch=sm_80` ->
  `sm_89`, system host compiler, and the binary is produced as `a.out.real` while `a.out` is a 2-line shell wrapper that runs
  it through `gpu_run.sh`, so the generator's own GPU runs take the shared lock briefly instead of the whole generation.
- Toolchain: nvcc 12.4 (README says CUDA 12.1 / A100-V100). Python 3 standard library only for our scripts.

## Default search used
`./token_test <matrix.mtx> <N>`: the `main()` of token_test.cc runs 13 configurations (warp_bitmap, block_total,
block_bitmap, thread_total, thread_bit_map with (4,1), (4,2), (1,4) ... parameters) and reports the minimum; candidates are
selected by their own `perf_result`. Generation time (all compiles + warm runs) is recorded per matrix in the CSV notes.

## Cold-L2 re-timing of the winning candidate (`gs_coldify.py`)
The generated program's timing is 10000 back-to-back launches (warm L2). We edit only the GENERATED `main()` of the winning
candidate (never the kernel or the repo): the warm loop is replaced by 5 warm-ups + 50 launches each preceded by a 256 MB
read-flush and bracketed by CUDA events (median/p10/p90), the SM clock is sampled mid-loop, and the output (x = all ones,
as generated) is checked against per-row sums of the .mtx values. Format bytes = sum of the generated `cudaMalloc` sizes
excluding the dense x/y buffers. The edited file is `kernel_file_cold.cu` next to the original.

## Input
`make_mtx --values` writes our matrices (iid or dense*mask) as MatrixMarket "coordinate real general", row-major, which is
what `read_mtx_file` and the data loader expect.

## Findings so far (4096x4096 iid 90%, N = 8; the full grid runs from queue/15_baselines_new.sh)
- Generation: 29 candidate programs (compile ~15 s each; the GPU runs are short). One candidate self-reports 1.4 us/launch and
  19104 GFLOPS: a broken kernel that the generator itself would discard (GFLOPS_UP_BOUND = 10000); run_gs.py applies the same
  rule and additionally re-times candidates in warm-time order until one passes the cold-L2 correctness check.
- Best legitimate candidate, warm self-timed: 17.6 us (176.5 ms / 10000) vs SpInfer 16.1 us and Flash-LLM 13.3 us (both cold)
  and cuBLAS 40.7 us at that point; worst candidates 160+ us. First candidate's format: 3.5 bits/weight at 90% (16-bit values +
  16-bit column indices + bitmap/offset metadata, ~8% padding).
- N support: dispatch is generated per N; the paper uses 8/32/64. N = 1 and 4 are probed by the queue job.
