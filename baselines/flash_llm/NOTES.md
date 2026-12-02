# Flash-LLM (official) — baseline notes

Repo: https://github.com/AlibabaResearch/flash-LLM, commit 1d2828a (2023-09-22), cloned to `flash-LLM/`.
Paper: Xia et al., "Flash-LLM: Enabling Cost-Effective and Highly-Efficient Large Generative Model Inference with
Unstructured Sparsity", SC'23 / VLDB'24. Format: Tiled-CSL (fp16 value + 16-bit in-tile index = 32 bits per nonzero,
groups of 4, one int offset per 128x64 tile), kernel: Load-as-Sparse-Compute-as-Dense on tensor cores, Split-K.

## What was changed in the official code
Nothing in the sources. The library `build/libSpMM_API.so` is built by the official `build/Makefile` with three
command-line overrides (see `build.sh`):
- `SMS=89` (default 80): the only arch change.
- `CUDA_PATH=/home/shehroz/anaconda3` and `INCLUDES=-I.../targets/x86_64-linux/include`: the Makefile hardcodes
  `/usr/local/cuda`, which is CUDA 11.7 on this machine and cannot emit sm_89; nvcc 12.4 lives in the anaconda base.
All other flags are the official ones (`-maxrregcount=255 --use_fast_math`, c++11).

## What was NOT used and why
`kernel_benchmark/spmm_test.cu` (the official benchmark) was not built: it requires sputnik, sparTA and cuSPARSELt
headers to be present (hard `#define USE_*` at the top), and more importantly it times **10000 back-to-back launches on
the same buffers** with a single event pair: at our shapes the compressed matrix (3-34 MB) sits in the 4090's 72 MB L2,
so those numbers would be warm-L2 numbers. It also fills A with the constant 1.0 and B with 5 distinct values, so its
"TotalError" check is weak.

## Our driver (`bench_flashllm.cu`, harness only)
Calls the official `InitSparseMatrixA_API` (with the paper's ahead-of-time bank-conflict reordering -> kernel name
`flashllm`) and `InitSparseMatrixA_API_NoReorder` (`flashllm_noreorder`), uploads the compressed arrays R times so that
R * bytes >= 300 MB, and times one `SpMM_SplitK_API` call per event pair, rotating replicas (cold L2). 5 warm-ups,
50 timed launches, median/p10/p90; `--flush` switches to a 256 MB read-flush between launches instead. SM clock from
NVML mid-loop. Weights: N(0, 0.02) values, exactly sp% zeros at uniformly random positions (seed 1), activations
U(-1,1); correctness vs cuBLAS fp16/fp32-acc (`max|err| / max|ref| < 1e-2`).

Split_K is swept over {1,...,8,12,16} (valid ones only, see below) with a 10-launch pre-timing and the fastest is kept;
the official scripts hand-pick Split_K per shape, so this is the most favourable choice for the baseline. The chosen
value is in the CSV `notes` column.

## Findings about the kernel itself
- **N support**: `SpMM_SplitK_API` dispatches N in {8, 16, 32, 64, 128} or a multiple of 128 and returns an error
  otherwise. **N = 1, 2, 4 are not supported** (the N=8 path pads an 8-wide tile with MMA_N=16). Rows exist only for
  N in {8, 16, 32}.
- **50% sparsity gives wrong results**: every Split_K at 50% returns `max_rel_err` ~0.3-0.4 (the kernel keeps the
  nonzeros of a 256x64 tile in 64 registers/thread x 128 threads = 8192 slots = exactly 50% density; a uniformly random
  50%-sparse matrix exceeds that in half of its tiles and the extra nonzeros are silently dropped). The paper evaluates
  70-90%. The 50% rows in the CSV are **timed but flagged `INCORRECT_RESULT`** in `notes`; treat them as a lower bound
  on cost only.
- **Split_K validity**: K/64 tiles are split into ceil(T/Split_K)-tile batches and the last batch gets
  ceil(T/Split_K) - padding tiles; when padding >= ceil(T/Split_K) that is negative (e.g. K=4096, Split_K=12) and the
  kernel returns garbage. The driver filters those values (`splitk_valid` in `common/bench_common.h`).
- With Split_K = 1 the result is bit-identical to cuBLAS (fp32 accumulate, one rounding); with Split_K > 1 the partial
  sums are reduced in fp16 (`SplitK_Reduction`), max_rel_err ~5e-4.
- Reorder vs NoReorder: no measurable difference on the 4090 at these shapes (both within 1-3%).

## Files
- `build.sh` builds the library and the driver (no GPU needed). `run.sh` sweeps the 5 reference shapes x 5 sparsities x
  N in {8,16,32} and writes `../results/flashllm.csv` (cuBLAS dense rows at N in {1,2,4,8,16,32} once per shape).

## Real pruned weights (run_real.py, results/baselines_real.csv)
The driver takes `--dense <fp16 M x K> --mask <uint8 M x K> --tag model,layer,method`. On the Wanda / SparseGPT-retrained masks
of OPT-6.7B and LLaMA-2-7B the official kernel is wrong (a) on every layer at 50%, as with iid masks, (b) on the o_proj / out_proj
layers at 60-90% (LLaMA block 0 at 60-90% and block 31 at 60%; OPT block 0 at 60-90%, block 16 at 60-80%) and (c) on the block-0
q/k/v layers of the SparseGPT-retrained 70% checkpoint. These are the layers with the most uneven column occupancy (tile64-nnz CV
up to 1.2 in weights/STATS.md): a 256x64 tile with more than 8192 nonzeros overflows the register staging and the extra nonzeros are
dropped silently (no error code). Where it is correct, its latency on real masks is within 1-3% of the iid number for the same
shape and sparsity (format size and Split-K balance depend only on the nonzero count per K-slab).
