# Benchmark harness

One binary (`bench`) measures every kernel plugin on one weight matrix under the protocol in
`../PLAN.md` ("Measurement protocol"); `sweep.py` runs it over shapes x sparsities x kernels x N and plots.
All numbers in `results/` come from here, so comparisons are apples to apples.

## Build and run

```
make -C harness                      # compiles bench.cu + every plugin (no GPU lock needed)
cd harness
../gpu_run.sh ./bench --synthetic 4096 11008 0.7 --N 1,8,16,32            # random iid mask
../gpu_run.sh ./bench --synthetic 4096 11008 0.5 --pattern 24             # 2:4 mask (cuSPARSELt runs)
../gpu_run.sh ./bench --dense ../weights/<m>/<l>.dense.bin --mask ../weights/<m>/<l>.s70.mask.bin \
                      --M 4096 --K 11008 --model <m> --layer <l> --csv ../results/x.csv
./bench --list                                                            # registered plugins
python sweep.py --tag synth --synthetic 4096x11008 --sparsities 0.5,0.7,0.9 --N 1,8    # grid + plots
python sweep.py --tag llama --manifest ../weights/manifest.json                        # real weights
```
Options: `--kernels a,b` (cuBLAS is always timed as the speedup baseline, its row is emitted only if
selected or unfiltered), `--flush` (flush-buffer timing instead of replicas), `--iters 20 --warmup 5`,
`--replica-mb 300`, `--no-time` (correctness only), `--pattern iid|row|24|le2of4` (iid Bernoulli, row = exact
count per row, 24 = 2:4, le2of4 = iid then at most 2 kept per aligned group of 4 along K, dropping the
smallest |W| of each over-full group: the K2 "compressed 2:4" constraint at any sparsity), `--seed`. Env: `BLOCKS_PER_SM` (Flash-LLM kernels' split-K target, default 4),
`HARNESS_SKIP_ZERO=1` (diagnostic: leave the output memset of split-K kernels out of the timed region).

Output: CSV rows on stdout (and appended to `--csv`), a readable log on stderr. Columns:
`kernel, model, layer, M, K, N, sparsity_actual, bits_per_weight, us_median, us_p10, us_p90,
effective_GBps` (packed bytes / time), `dense_equiv_GBps` (M*K*2 / time), `speedup_vs_cublas, max_rel_err`
(max|err| / max|y_ref|), `mean_rel_err` (sum|err| / sum|y_ref|), `max_abs_err, sm_clock_MHz` (nvidia-smi
after warm-up), `sm_clock_after_MHz, pass` (max_rel_err < 1e-2), `mode` (replicas|flush), `replicas`,
`quant_rel_err` (lossy formats only, else 0: max|y(W_eff) - y(W)| / max|y(W)| where W_eff are the weights the
kernel effectively uses, see `effective_weights()` below; such kernels are checked against y(W_eff)).

## What the harness does (bench.cu)

1. Loads the dense fp16 W (M x K row-major) and the uint8 mask (1 = kept), or generates them; zeroes the
   pruned weights. Activations X: 32 x K fp16 ~ N(0,1) (rows >= N are padding every plugin may touch).
2. Reference: cuBLAS SGEMM on fp32 copies of the masked W and X, for all 32 tokens.
3. Per plugin: `pack()` once, run every N once, compare against the reference; then `pack()` more replicas
   until they span >= 300 MB (`--replica-mb`), capture [memset Y if `zero_y()`] + `launch()` for every
   replica into one CUDA graph, 5 warm-up graph launches, then >= 20 timed graph launches (CUDA events);
   the per-launch time is the graph time / replicas. `--flush` instead reads a 256 MB buffer (plain loads;
   streaming loads leave L2 partly warm) before each individually timed launch. On cuBLAS dense the two
   modes agree within 2%; flush mode adds ~2-3 us of fixed per-launch cost and has ~1 us timer
   quantisation, so use replicas (the default) for kernels under ~50 us.
4. Kernels that need a zeroed output (split-K with atomics) pay for the memset inside the timed region
   (~1 us at 4096 x 8 fp32); that is the honest cost of the scheme, and `HARNESS_SKIP_ZERO=1` shows it.

## Adding a kernel plugin

Copy `../kernels/_template/plugin.cu` to `../kernels/<idea>/plugin.cu` (the Makefile globs
`../kernels/*/plugin.cu`, skipping directories that start with `_`; baselines live in `plugins/`). A
plugin is one `Kernel` subclass registered with `REGISTER_KERNEL(Type)`; one file may register several
variants (see `plugins/flashllm/plugin.cu`). Headers next to plugin.cu are picked up as dependencies; add
`plugin.mk` in the directory to append `CFLAGS_H += ...` / `LIBS_H += ...` (extra include paths, libraries).

```cpp
struct Kernel {
  const char* name() const;                                        // CSV "kernel" column
  bool supports(int N) const;                                      // default true (N <= 32 in sweeps)
  bool supports_mask(const uint8_t* mask, int M, int K) const;     // default true; e.g. 2:4 only
  Packed pack(const half* W, const uint8_t* mask, int M, int K);   // host encode + upload; set p.bytes
  void prepare(Packed& p, int N);                                  // optional per-N setup, untimed
  void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s);  // the timed call
  void release(Packed& p);                                         // free p.state (p.dev is freed for you)
  bool zero_y() const;      // Y must be zeroed first (split-K atomics); the memset is timed
  bool y_half() const;      // writes fp16 Y (library limitation); the harness converts for checking
  bool graph_safe() const;  // false -> timed with direct launches instead of a CUDA graph
  bool effective_weights(const Packed& p, int M, int K, half* W_eff) const;  // lossy formats: the dequantised W
};
```
Conventions: `W[m*K + k]` fp16 with pruned entries already zero; `X[n*K + k]` fp16; `Y[n*M + m]` fp32
(`Y = X W^T`, i.e. Y^T is the column-major M x N matrix cuBLAS writes with ld = M). `Packed::bytes` is
the number of bytes the kernel reads per forward pass and drives `bits_per_weight` and `effective_GBps`;
count everything the kernel touches (values, indices, offsets), not the dense size. `launch()` must only
enqueue work on `s`: no sync, no allocation, no host-side work that depends on N (it is called once per
replica inside a graph capture). Put per-N library plans / workspaces in `prepare()` and `p.state`.
Helpers: `dev_upload(vec, p)` / `dev_alloc(bytes, p)` append to `p.dev`.

## Plugins shipped (plugins/)

| name | what | bits/w | notes |
|---|---|---|---|
| cublas_dense | cublasGemmEx fp16 in, fp32 acc/out | 16 | speedup baseline |
| flashllm_dense | our dense_gemm (flash_llm/kernels.cuh) | 16 | same pipeline as the two sparse ones |
| flashllm_tiledcsl[_reorder] | Flash-LLM Tiled-CSL, 32 b/nz | 32(1-s) | split-K, zero_y |
| flashllm_bitmap | 1 b/w mask + packed fp16 | 1+16(1-s) | split-K, zero_y |
| cusparse_csr | cusparseSpMM CSR fp16, fp32 out | 48(1-s) | best of ALG_DEFAULT/CSR_ALG1/2/3 per N (timed in prepare) |
| cusparselt_24 | cuSPARSELt 0.7.1 (torch pip pkg) | 9 | 2:4 masks only; fp16 out; alg search per N; N padded to 8 |

The Flash-LLM kernels are `#include`d from `../../flash_llm/kernels.cuh`, not copied.

## Tools

`sass_count.sh <binary> <kernel-name-substring> [-m]`: static SASS opcode histogram per kernel
(cuobjdump -sass; `-m` keeps modifiers). `sweep.py` writes `results/<tag>.csv` and
`results/<tag>_<model>_<layer>_us.png` (us vs sparsity, N=1 and N=8) and `_speedup.png` (kernel x
sparsity heatmap at N=8). The toolchain: anaconda's nvcc 12.4 with the system g++/ld (`HOSTCC` in the
Makefile; conda's toolchain cannot link cuSPARSELt), cuBLAS/cuSPARSE from anaconda's CUDA 12.4,
cuSPARSELt from the py312 env's `nvidia/cusparselt` package (skipped with a note if absent).

## Weights manifests (written by the weights agent, see weights/STATS.md)
`weights/manifest.json` is the default input: a list of `{model, layer, M, K, dense, masks:[{sparsity, path, method, pattern}]}` with
one mask per (layer, sparsity): the primary unstructured method (`wanda` for opt-1.3b/opt-6.7b/llama2-7b-nm50, `sparsegpt_retrained`
for the NeuralMagic checkpoints) at 50-90%, plus magnitude 2:4 under model `"<tag>:2of4"` (sparsity 0.5).
`weights/manifest_all.json` has every mask (constrained Wanda variants, magnitude per-layer/per-row, Wanda 2:4) with the model
field `"<tag>:<method>"` so CSV rows stay distinguishable. Per-model `weights/<tag>/manifest.json` carries the full statistics.
