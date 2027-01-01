# Our Flash-LLM re-implementation (`flash_llm/flash_bench`, source in `flash_llm/` at the repo root) — notes

`run.sh` runs `./flash_bench --synthetic M K 0.<sp>` for the reference grid (BLOCKS_PER_SM=4, its default) and
`parse_flash_bench.py` turns the printed table into CSV rows (source `ours`): `flashllm_reimpl` (our Tiled-CSL kernel),
`flashllm_reimpl_reorder`, `bitmap` (our bitmap format), `dense_gemm` (our dense kernel) and `cublas_dense_fp16`
(source `ours-harness`). flash_bench reports N in {1, 8, 16, 32} and times CUDA-graph replays over all replicas
(>= 300 MB), median of 5 trials of 20 replays, so us_median is an average per launch and p10/p90 are empty.
Its synthetic matrix uses the same generator as `common/bench_common.h` (seed 1, N(0,0.02), uniformly random zeros), so
the official and re-implemented kernels see the same nonzero pattern. SM clock: median of nvidia-smi samples (0.5 s)
taken during the run.
