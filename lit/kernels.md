# Sparse-matmul GPU kernels relevant to LLM decode with weight sparsity (2019-2026)

Written by the lit-kernels agent, 2026-11-24. Purpose: novelty screening. Every entry was checked against
its primary source (PDF read with pdftotext, GitHub API/README, or the venue page); items I could not open are
marked **unverified** and the snippet source is named. Local PDF/text copies: `tmp/lit_pdfs/`.

Conventions. s = fraction of zero weights. "bits/w" = stored bits per *original* (dense) weight for fp16 values
unless noted; dense fp16 = 16. "Expansion" = where the compressed weight stream is turned into tensor-core
operands. N = batch (number of token rows). Compute-unit names: CUDA cores (FMA/HFMA2), mma.sync (dense
tensor cores, PTX), mma.sp (2:4 sparse tensor cores), wgmma (Hopper warpgroup MMA), WMMA (C++ fragment API).

Correction to the task brief: Flash-LLM is **VLDB'24 (PVLDB 17(2))**, not SC'23. Samoyeds is **EuroSys'25**.
DFSS is **PPoPP'23**, not MLSys. Jigsaw is **ICPP'24**. Acc-SpMM is **PPoPP'25** (confirmed in the PDF header).

---------------------------------------------------------------------------------------------------------
## A. Unstructured weight sparsity for LLM inference on tensor cores (the direct competitors)

### A1. Flash-LLM (Xia et al.) - PVLDB 17(2) 2023 / VLDB'24
- URL: https://arxiv.org/abs/2309.10285 ; https://www.vldb.org/pvldb/vol17/p211-xia.pdf ; code https://github.com/AlibabaResearch/flash-llm (CUDA, 247 stars, last push 2023-09)
- Regime: unstructured 70-90% (evaluated 70/80/90), OPT-30B/66B/175B shapes, N = 8..32 (slower than cuBLAS when N grows large; Fig.12 at 80%).
- Format: **Tiled-CSL**. Tile = 128x64 (paper Alg.3). Per tile: `TileOffsets[int32]`; `NonZeros`: one 32-bit word per nonzero = fp16 value (high 16) + 16-bit location-in-tile (low 16). bits/w = 32(1-s) + 32/(128*64). At s=0.5 this is 16 bits/w, i.e. zero compression; at 0.8: 6.4; at 0.9: 3.2.
- Expansion: "Load-as-Sparse, Compute-as-Dense". `LDG.128` global -> **distributed registers** (`Reg[]`) -> `extract` stage scatters (value, loc) into a **zero-reset dense fp16 tile in shared memory** (STS) -> `ldmatrix` -> mma. Shared memory reset (`rst_smem`) and the dense-activation load (`ld_dense`) use `cp.async`. Ahead-of-time (offline) reordering of the NonZeros within each tile so the 32 scatter stores of a warp hit distinct banks.
- Compute: mma.sync m16n16k16 fp16 (code MMA_M=MMA_N=MMA_K=16; two m16n8k16), fp32 accumulate. TILE_K = 64, TILE_M = 16*4*BLOCK_ROW_WARPS (256 in default configs), TILE_N = 8..64 (N8 specialization).
- Batch regime: N >= 8 (tile N = 8/16/32/64). No N<8 path.
- Pipelining: two-level overlap (global->reg and reg->smem overlapped with mma via double-buffer), `cp.async` for dense X, **Split-K with a separate reduction kernel** (SplitK argument).
- Reported: kernel 2.9x over Sputnik, 1.5x over SparTA (avg); beats cuBLAS at 80-90% for small N; end-to-end 3.8x vs DeepSpeed, 3.6x vs FasterTransformer (OPT-66B/175B tokens/GPU-s). GPUs: A100-80GB (SXM).
- Build: CMake/`make -j` in `build/` inside an NVIDIA PyTorch 22.07 docker; `Init_FlashLLM.sh`; FasterTransformer integration via patch.
- Mechanism in one sentence: stream (value,16-bit-offset) pairs through registers, scatter them into a zeroed dense smem tile, then run dense tensor-core MMA.
- Measured here (orchestrator, profile/results): DRAM-bound at 50-70%, instruction-issue-bound at 90% (24.5M instructions, constant in sparsity).

### A2. SpInfer (Fan, Wang, Chu et al., HKUST) - EuroSys'25 (best paper per Lu et al. 2026)
- URL: https://www.cse.ust.hk/~weiwa/papers/eurosys25-fall-spinfer.pdf ; DOI 10.1145/3689031.3717481 ; code https://github.com/HPMLL/SpInfer_EuroSys25 (CUDA, 35 stars; artifact also on Zenodo 14946486)
- Regime: unstructured **30-70%** (their target: Wanda/SparseGPT-level ~50%), OPT-13B/30B/66B; kernel N = 8, 16, 32 (Fig.10); e2e batch 8/16/32.
- Format: **TCA-BME** (Tensor-Core-Aware Bitmap Encoding). Three levels: BitmapTile 8x8 -> one `uint64` bitmap (1 bit/w); TCTile 16x16 = 2x2 BitmapTiles stored column-major so that BT(0,0),(1,0),(0,1),(1,1) map to mma A-fragment registers Ra0..Ra3; GroupTile = TILE_M x 64 with a 32-bit `GTileOffset`. Values fp16 packed in BT order. Storage eq.(9): 4B*(N_GT+1) + 8B*N_BT + 2B*NNZ => **bits/w = 16(1-s) + 1 + 32/(TILE_M*64)**. CR>1 already at 30%.
- Expansion (**this is the key fact for us**): compressed GTile (bitmaps + packed values) is copied global->shared with `LDGSTS.128` (`cp.async`), **compressed**. Then **Shared Memory Bitmap Decoding (SMBD)**: each lane reads its BitmapTile's `uint64` from smem, computes `__popcll` of the whole bitmap (tile offset) plus a **MaskedPopCount** (`popc(b & ((1<<2*lane)-1))`) to find how many nonzeros precede its two elements, and loads its fp16 pair directly from the packed Values array in smem into its mma **A-fragment register** (a0 in phase I, a1 in phase II reusing the phase-I count; zero if bit clear). **No dense tile is ever materialized in smem.** X tile is loaded with `ldmatrix.x4` (LDSM.M88).
- Compute: mma.sync m16n8k16 fp16->fp32 (they micro-benchmarked m16n8k8 vs k16). Code: `TILE_K=64`, `TILE_M = 16*WARP_ROW_TENSORS*BLOCK_ROW_WARPS` (bitmap variants V1/V2/V3 with 1 or 4 row tensors per warp), `TILE_BITMAP_K = 8`.
- Pipelining: double buffer depth 2 for GTile and XTile with two separate `cp.async` commit groups; SMBD (CUDA-core popc/shift) interleaved with mma of the previous tile; CUTLASS-style **Split-K** with a reduction kernel.
- Reported: RTX 4090: avg 1.79x over cuBLAS, 1.56x over Flash-LLM, 1.67x over SparTA, 2.55x over Sputnik, 18.14x over cuSPARSE (N=8..32, 40-70%); A6000: 1.51x over cuBLAS; outperforms cuBLAS from 30% sparsity; e2e up to 1.58x over Flash-LLM (FasterTransformer integration). Ablation (Table 1): without SMBD the kernel is 333 ms vs 309 ms and issue-slot activity +76%; uses the fewest registers of all baselines (Fig.12).
- GPUs: RTX 4090 and A6000. Build: CMake (>=3.30), CUDA>=12.2, sm>=80; `make -j` in `build/` -> `libSpMM_API.so`.
- Mechanism in one sentence: 64-bit bitmaps per 8x8 block, cp.async the compressed tile into smem, and each lane popcounts its way to its two fp16 values straight into the mma A fragment.
- Measured here: occupancy-bound (2 blocks/SM) on the 4090 (orchestrator bottleneck table).

### A3. Coruscant (Joo, Hosseini, Hadidi, Asgari, UMD) - MICRO'25
- URL: https://dl.acm.org/doi/10.1145/3725843.3756065 (ACM full text not fetchable here); slides https://ramyadhadidi.github.io/files/Coruscant_MICRO.pdf (not fetchable); code https://github.com/dhjoo98/coruscant (CUDA, 11 stars) - **mechanism below read from the source**, numbers from search snippets (**unverified**).
- Regime: unstructured 30-70%, SpMM with N >= 8 (per Celty's description and the README example `./spmm_perf 7168 7168 8 50 8`).
- Format (from `SpMM_Kernel.cuh`): per 64-element **column segment** one `uint64` bitmap (bit = row within the 64-row tile), a 32-bit nonzero-offset per bitmap (`GlobalPTR_nnz`), fp16 values packed as `uint4`. bits/w = 16(1-s) + 1 + 0.5.
- Expansion: bitmaps + packed values are `LDG`-loaded into **registers** (`__popcll` gives the count), then a per-thread `__clzll` loop walks the set bits and **scatters values into a zero-initialized dense fp16 smem tile** (`SharedPTR[output_idx] = nz_values[j]`, stride 64 = TILE_K). Dense X via `cp.async` (ld_dense). i.e. Flash-LLM's structure with the 16-bit index replaced by a bitmap.
- Compute: mma.sync m16n16k16 (same TilingConfig as Flash-LLM: TILE_K=64, WARP_ROW_TENSORS=4). Split-K parameter.
- Hardware proposal: a Sparse Tensor Core extension that consumes the bitmap format directly (removes the decompression); Celty reports Celty-SIMT beats "Coruscant-STC" by 2.13x avg on single-user decoding.
- Reported (snippets, unverified): up to 1.48x over Flash-LLM at 70%, "up to 2x over cuBLAS"; Celty quotes Coruscant as slower than the NVIDIA 2:4 kernel even at 70%. GPU: sm>=8.0 (README).
- Mechanism in one sentence: Flash-LLM's load-as-sparse/compute-as-dense with a column-bitmap format and clz-driven scatter into the dense smem tile, plus a proposed STC that would read bitmaps natively.

### A4. Lu, Wang et al. (NUS/ZJU) "Accelerating GPU Inference of LLMs with Moderately Unstructured Sparse Weight Matrices" - DAC'26
- URL: https://arxiv.org/abs/2607.08786 ; code https://github.com/moui0/cudac (CUDA, 2 stars)
- Regime: unstructured 50-70% (target ~50-60%), OPT-30B/66B, N = 8/16/32 (decode); H100 only.
- Format: **three layers**. (i) Sparse-TC layer: a 2:4 extraction of the unstructured matrix, 2-bit/nnz metadata (hardware format). (ii) Slot-Filling layer: nonzeros exceeding 2 per 4-window are moved into empty 2:4 slots elsewhere (about 17.7% of nnz); positions encoded as **parallel differential distance (PDD)**: 16-bit first offset then 4-bit deltas (<=16, dummy points inserted when larger, 2.13% of nnz); (iii) Residual layer: CSR for what remains (<1%). bits/w roughly 9 (2:4 layer, see cuSPARSELt) + 0.177*8*(1-s)*... + CSR residual; the paper gives no closed form.
- Expansion: no dense reconstruction; CUDA cores decode PDD by per-thread sequential delta accumulation (parallel prefix across threads) and perform the CSR residual; **sparse tensor cores (`wgmma` sparse, 64x32 shape, tile 64x128)** consume the 2:4 layer. Dense X (<=10 MB for B=32, H=8K) is kept **L2-resident**; weight tiles streamed with async copies; two warp groups pipeline decode/TC.
- Compute: wgmma.sp (Hopper) + CUDA cores.
- Reported: kernel up to 1.64x over SpInfer, 1.82x/1.81x over SparTA/Flash-LLM, 5.29x over Sputnik; avg 1.47x over SpInfer at 60%; e2e up to 1.41x over Flash-LLM; "first to beat cuBLAS on HBM GPUs at ~50%". Slower in the prefill (large N) regime.
- Mechanism in one sentence: split an unstructured matrix into a 2:4 part for sparse tensor cores, a delta-coded "slot-filling" overflow decoded on CUDA cores, and a tiny CSR residual.

### A5. UnionSparse (Jiang, Gu et al., USTC) - IEEE TCAD 2026
- URL: https://arxiv.org/abs/2608.09291 ; code https://github.com/Victor-Alen/UnionSparse (Python/CUDA, 2 stars)
- Regime: **W4A4 (INT4 weights and activations)** + unstructured 30-70%, OPT-13B etc., small batch (B=2 profiling), edge GPUs Jetson AGX Orin and Jetson Thor.
- Format: **IE-BME** (Index-Efficient Bitmap Encoding): four quantized "payload areas" share one logical **union bitmap** (one activity bit per grouped position; a group is active if any of its 4 members is nonzero; inactive members inside an active group are stored as explicit zeros), plus bitmap-aware row reordering within tiles to reduce union-mask activity. Introduces the Payload-to-Metadata Ratio (PMR) metric: quantization shrinks payload but not metadata, so index traffic dominates at INT4.
- Expansion: **LSPD** (Low-bit Shared-Memory Parallel Decoding): compressed tile staged in smem by a **producer warp** (DW-PC, decoupled warp-specialized producer/consumer, `cp.async`), consumer warps compute `PopCount` per bitmap word + prefix sums + `MaskedPopCount` ("active-rank indexing"), gather the 4 area streams and pack them **directly into per-thread MMA register fragments** (zeros for inactive positions). Activations loaded straight to registers.
- Compute: integer tensor cores (mma, W4A4 -> INT32 accum -> FP16). Split-K not stated.
- Reported: 2.30x over Flash-LLM, 1.43x over SpInfer, 1.56x over CUTLASS INT4 TC GEMM, 3.46x over cuBLAS TC at 30-70% W4A4 on Orin.
- Mechanism in one sentence: amortize the bitmap over four 4-bit payload streams and decode with popcount/prefix sums straight into tensor-core fragments on a producer/consumer warp pipeline.

### A6. InferFast (title: "Bridging the Gap Between Unstructured LLM Sparsity and Practical GPU Throughput") - ICS'26
- URL: https://doi.org/10.1145/3797905.3800530 (ACM; pp. 502-514; not fetchable here). **Unverified beyond the ACM abstract snippet.**
- Mechanism (abstract): **Vectorized Bitmap Decoding (VBD)** - warp-level decoding of bitmap-encoded weights "within shared memory and registers", explicitly lowering register consumption vs methods that need many temporaries; double-buffered pipeline overlapping decoding, global fetch and TC compute. Numbers/GPUs: unknown. Treat as a 2026 competitor on the same mechanism as SpInfer.

### A7. SPDP / "Unified Static-Dynamic Pruning" (Kim, Lee, Do, SNU) - PVLDB 19(11) 2026
- URL: https://arxiv.org/abs/2607.21985 ; https://www.vldb.org/pvldb/vol19/p2950-kim.pdf ; code https://github.com/AIDASLab/SPDP (4 stars)
- Regime: unstructured static pruning (Wanda etc.) x dynamic activation sparsity (TEAL-style thresholding); decode N=1 (spMspV) and prefill; A10G and L4 GPUs.
- Format: **Tiled-CBC** (Tiled Column-wise Bitmap Compressed): statically pruned weights in **column-major micro-tiles** with bitmaps, aligned with activation (column) sparsity so whole weight columns can be skipped. bits/w ~ 16(1-s) + 1 + offsets.
- Expansion: decode kernel is **CUDA-core spMspV with HAD-SMBD** (Hybrid Activation-aware Dynamic Shared-Memory Bitmap Decoding): only fragments whose activation is nonzero are decoded in smem; no dense reconstruction. Same format feeds a **tensor-core SpMM** for prefill.
- Reported: 1.24x-1.37x avg (up to 2.51x) over SpInfer; 1.88x-2.11x avg over cuBLAS on A10G/L4; matches perplexity at up to 25% higher sparsity.
- Mechanism in one sentence: column-tiled bitmap format whose CUDA-core decode kernel skips weight columns for zero activations, with a tensor-core path for prefill.

### A8. Celty (Yin, Panda, Yale) - ICCAD'26
- URL: https://arxiv.org/abs/2608.01536 ; DOI 10.1145/3831252.3833936 ; code: footnote in paper (not checked).
- Regime: dual sparsity (unstructured weights + runtime activation sparsity, "x% dual-sparsity" = x% each), **single-user decoding N=1 (SpMSpV)**; RTX A5000 (A100/H100 mentioned).
- Format: **RLC-CSC** - compressed sparse column with 4-bit run-length codes (one code per nonzero, strict one-to-one with values); ~63% compression efficiency at 50% on 4096x4096 (bits/w ~ 20(1-s) + column pointers); comparable to bitmap (Fig.3).
- Expansion: no reconstruction. For each nonzero activation, the warp vector-loads the column's values+RLC codes, reconstructs row indices by an **intra-warp prefix sum over run lengths**, and **scatter-accumulates partial products into a shared-memory output buffer** (bank conflicts identified as the main software cost). Hardware proposal: a pipelined RLC decoder in the SIMT core + conflict-free partial-product buffers.
- Compute: CUDA cores (FMA).
- Reported: kernel 2.8x over cuBLAS, 2.4x over Flash-LLM at 70% dual sparsity; with the Sparse SIMT core 5.3x over cuBLAS and 2.8x over Coruscant-STC.
- Mechanism in one sentence: column-oriented run-length format so a zero activation skips a whole weight column and the kernel scatter-accumulates on CUDA cores.

### A9. Endor (Joo, Hadidi, Feizi, Asgari, UMD) - arXiv 2024 (offloaded inference)
- URL: https://arxiv.org/abs/2406.11674 (no code found)
- Regime: unstructured 50% (Wanda), OPT-66B / Llama2-70B offloaded from SSD/CPU to an RTX 4080 16 GB.
- Format: nonzero values + 1-bit **row-major bitmap** of the whole matrix; bits/w = 16(1-s)+1 (56% of dense at 50%). Compatible with INT8 (62%).
- Expansion: a separate GPU **decompression kernel** rebuilds the **dense matrix in global memory** (Alg.2: sequential placement of values at set bits per row), then dense GEMM. The target is PCIe/SSD bandwidth, not SM-side decode.
- Reported: 1.70x (OPT-66B) / 1.78x (Llama2-70B) vs HF Accelerate offloading; 2.25x/2.37x with direct SSD->GPU.
- Mechanism in one sentence: bitmap-compress weights to halve PCIe/SSD traffic and decompress to dense on the GPU before a dense GEMM.

### A10. SparTA (Zheng et al., MSR/Tsinghua) - OSDI'22
- URL: https://www.usenix.org/conference/osdi22/presentation/zheng-ningxin ; PDF https://www.usenix.net/system/files/osdi22-zheng-ningxin.pdf ; code https://github.com/microsoft/SparTA (166 stars)
- Regime: any; the LLM-relevant plan is the **decomposition of an unstructured matrix into a 2:4 part (cuSPARSELt on sparse tensor cores) plus a residual unstructured part (Sputnik on CUDA cores)**, or into 32x32 block-sparse (BlockSparse kernel) + residual (Sputnik). TeSA abstraction propagates sparsity attributes; specialization generates kernels per pattern.
- Expansion: none (two library kernels + add). Compute: mma.sp (via cuSPARSELt) + CUDA cores.
- Reported: 1.7x-8.4x avg over seven sparse baselines (model-level), up to 1.7x over Sputnik at 70% on their matmul study. GPUs: RTX 2080 Ti, A100, T4.
- Mechanism in one sentence: decompose an unstructured tensor into a hardware-friendly structured part and an unstructured residual, run each with its best library kernel, and sum.

### A11. Sputnik (Gale, Zaharia, Young, Elsen) - SC'20
- URL: https://arxiv.org/abs/2006.10901 ; code https://github.com/google-research/sputnik (C++/CUDA, 289 stars)
- Regime: unstructured 70-98% DL matrices (Transformer/ResNet/MobileNet, DLMC dataset), fp32 and fp16; any N (1D tiling over output).
- Format: **CSR** (row offsets + column indices + values; int16 index variant for fp16). bits/w ~ 32(1-s) (fp16/int16) or 48(1-s) (fp32/int32).
- Expansion: none - **gather**: for each sparse row the warp/subwarp loads (value, col) pairs with vector loads and gathers the matching rows of the dense B. Tricks: **1-D tiling + subwarp tiling**, **ROMA (reverse-offset memory alignment)** so misaligned CSR rows can use 128-bit loads, **row-swizzle load balancing** (sort rows by nnz, decoupled from the parallelization), residue handling by predication.
- Compute: CUDA cores (FMA/HFMA2). GPU: V100.
- Reported: 3.58x/2.19x over cuSPARSE for SpMM/SDDMM; 1.2-2.1x e2e; beats cuBLAS-TC only above ~90% (Flash-LLM Fig.).
- Mechanism in one sentence: CSR SpMM on CUDA cores with vectorised, alignment-fixed loads and row swizzling, i.e. gather-based, no reconstruction.

### A12. SparseRT (Ziheng Wang) - PACT'20
- URL: https://arxiv.org/abs/2008.11849
- Regime: unstructured 90-95% inference; weights known at compile time so a **code generator bakes the sparse weight pattern into PTX** (unrolled loops, no index loads); load balancing across thread blocks; fp32 CUDA cores; V100; 3.4x (90%) / 5.4x (95%) over dense. Relevant as the extreme of "no index traffic at all" (index cost moved to instruction stream).

---------------------------------------------------------------------------------------------------------
## B. Structured / semi-structured (N:M, vector, block) sparsity on (sparse) tensor cores

### B1. cuSPARSELt (NVIDIA) - library, 2021-2026 (v0.10)
- URL: https://docs.nvidia.com/cuda/cusparselt/index.html ; blog https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/
- 50% structured sparsity (2:4 for fp16/bf16/tf32/int8/fp8; FP4 on Blackwell uses a pairwise 4:8 pattern per Qin 2026), SpMMA matmul only (**no SpMV**), prune+compress APIs, Split-K, autotuning search, sm 8.0-12.1. Metadata: two 2-bit indices per 4 elements (fp16) => **bits/w = 16*0.5 + 1 = 9** (Sparse-Marlin README confirms layout). Grid utilization problem measured here: 32 CTAs on 128 SMs for our shapes.
- Mechanism: hardware mma.sp selects B rows via metadata; weight must be the LHS (row) operand.

### B2. CUTLASS 2:4 examples - library
- URL: https://github.com/NVIDIA/cutlass/tree/main/examples : `15_ampere_sparse_tensorop_gemm`, `62_hopper_sparse_gemm`, `80/83/84_blackwell_*sparse_gemm`, `43_ell_block_sparse_gemm` (Blocked-ELL on dense TC). Open-source reference for mma.sp fragment/metadata layouts (`SparseGemm`, `reorder_meta`).

### B3. cuSPARSE CSR SpMM and Blocked-ELL SpMM (NVIDIA) - library
- URL: https://docs.nvidia.com/cuda/cusparse/ ; blog https://developer.nvidia.com/blog/accelerating-matrix-multiplication-with-block-sparse-format-and-nvidia-tensor-cores
- CSR SpMM on CUDA cores (18x slower than SpInfer at LLM sparsities); **Blocked-ELL** (fixed number of dense blocks per block-row, block column index array) runs on tensor cores since CUDA 11.4. No bitmap/unstructured TC path.

### B4. Marlin + Sparse-Marlin (Frantar, Castro, Chen, Hoefler, Alistarh) - PPoPP'25 (arXiv 2408.11743)
- URL: https://arxiv.org/abs/2408.11743 ; code https://github.com/IST-DASLab/marlin (1182 stars), https://github.com/IST-DASLab/Sparse-Marlin (102 stars; CUDA>=11.8, sm 8.0/8.6/8.9, PyTorch ext.)
- Regime: **2:4 + 4-bit weights (W4A16)**, N up to 16-32 near-ideal, "memory-bound even at fairly large N". GPUs: A10, RTX 3090 (README), A100.
- Format: INT4 nonzeros packed 8 per 32-bit word (N/8 x K/2), 2:4 metadata 2 bits per nonzero, group scales fp16 per 128. **bits/w = (2*4 + 2*2)/4 + 16/128 = 3.125.** Offline reshuffle of each 64x16 tile so every thread loads 128-bit contiguous chunks and the mma.sp fragment layout needs no shuffles.
- Expansion: dequant INT4->fp16 in registers with `lop3`/`prmt` tricks (dense Marlin), metadata loaded along the GMEM->SMEM->RF pipeline; problem reformulated as **B^T A^T so the weight is the LHS of mma.sp**; A transposed on the fly via `ldmatrix.trans`.
- Compute: **mma.sp m16n8k32 fp16 -> fp32** (Marlin dense: mma.sync m16n8k16). Pipelining: 4-stage `cp.async` double buffering, **striped (stream-K-like) partitioning** over SMs with a global reduction, L2-aware ordering.
- Reported: Sparse-Marlin up to 65% over dense Marlin, ~5.3x over fp16 cuBLAS up to N=32 (README), e2e 3.2x in vLLM at batch 16. vLLM removed Marlin-2:4 (PR #32688, 2026-01) and cuSPARSELt 2:4 (PR #36799, 2026-03) per Qin 2026 (**unverified PR numbers**).
- Mechanism in one sentence: 4-bit 2:4 weights streamed as a compressed stream and dequantized into mma.sp fragments with offline-shuffled layouts and stream-K-style scheduling.

### B5. VENOM / Spatha (Castro, Ivanov, Andrade, Ben-Nun, Fraguela, Hoefler) - SC'23
- URL: https://arxiv.org/abs/2310.02065 ; DOI 10.1145/3581784.3607087 ; code https://github.com/UDC-GAC/venom (63 stars; template library + Python)
- Regime: **V:N:M** = block of V rows x M columns, keep 4 columns per block (vector-wise), then 2:4 inside (N:M, N=2). Sparsity = 1 - 2/M (2:8 = 75%, 2:16 = 87.5%, 2:32 = 93.75%). Evaluated on BERT/GPT-3 shapes; RTX 3090 (and A100 claims in follow-ups).
- Format: values (R x K/M x 2), m-indices 2-bit (R x K/M x 2), **column-loc** (R/V x K/M x 4): which 4 of M columns each block kept. bits/w ~ 36/M + 32/(V*M) (fp16, assuming 1-byte column ids). V = 64 or 128 typical.
- Expansion: none; column-loc prefetched to smem, used to **gather the selected rows of the dense B** into smem (two-level prefetch), A tile and m-indices to RF, then **mma.sp m16n8k32**. cp.async pipelining with `batchSize` depth; 128-bit stores for C.
- Reported: up to 37x over cuBLAS (2:32 on large sizes), 1.38x over cuSPARSELt at 2:4, GEMM time reduced 11x at 2:32 on LLM shapes. Second-order (OBS-style) pruning for V:N:M included.
- Mechanism in one sentence: add a vector-wise column-selection layer on top of hardware 2:4 so arbitrary 2:M ratios run on sparse tensor cores by gathering activation rows.

### B6. Samoyeds (Wu, Gu, Shi, Yao, Guan, SJTU) - EuroSys'25
- URL: https://arxiv.org/abs/2503.10725 ; code https://github.com/LancerLab/Samoyeds (0 stars, mirror of guqiqi/Samoyeds)
- Regime: MoE expert weights with **2:4 + vector-wise (V sub-rows kept per block)** and activation-side column sparsity (routing) encoded by a selection array SEL; A100 (also RTX 4070/4090 numbers).
- Format: data matrix (compressed 2:4 values), indices matrix (which sub-rows kept), 2-bit metadata; activation side: SEL column list (transposed packing so skipped rows are contiguous).
- Expansion: none; cp.async -> smem -> `ldmatrix` -> **mma.sp**; metadata loaded directly to registers; output remap when the tiling window crosses sub-rows handled with intermediate registers and a register shuffle (`Shuffle C Register`).
- Reported: up to 1.99x over VENOM, 18.76x over Sputnik (kernel), 1.58x model-level, 4.41x larger batch.
- Mechanism in one sentence: a dual-side (weight 2:4+vector, activation column-select) format with a single mma.sp kernel that fuses the MoE permutation.

### B7. nmSPARSE (Lin, Cao et al., MSR) - MLSys'23
- URL: https://proceedings.mlsys.org/paper_files/paper/2023/hash/a10deb4d5227a8ea307ea8ff3cb712f4-Abstract-mlsys2023.html ; PDF https://www.microsoft.com/en-us/research/uploads/prod/2023/05/N_M_Sparse_kernels__MLSys23.pdf ; code in https://github.com/microsoft/SparTA (nmsparse)
- Regime: general N:M at element-wise (EW), vector-wise (VW) and block-wise (BW) granularity; **SpMV and SpMM** (explicitly motivated by cuSPARSELt lacking SpMV); A100.
- Format: condensed representation per N:M group (values + small indices, log2(M) bits per nnz); the balance of N:M is used to make per-thread work uniform and to arrange **conflict-free shared-memory gathers of the activation**.
- Compute: CUDA cores for EW-N:M; tensor cores for BW-N:M (and VW with alignment). Reported up to 5.2x (SpMV) / 6.0x (SpMM) over the fastest baseline.
- Mechanism in one sentence: exploit the balanced nnz of N:M to give every thread equal work and bank-conflict-free gathers of x in shared memory.

### B8. NM-SpMM (Ma et al., SIAT/Tencent) - arXiv 2025 (2503.01253)
- URL: https://arxiv.org/abs/2503.01253 ; code https://github.com/M-H482/NM-SpMM
- General vector-based N:M (any ratio) **on CUDA cores (FMA)**, hierarchical blocking (SM/warp/thread tiles sized from a performance model), sparsity-aware memory layout and pipeline; 2.1x over nmSPARSE, 1.4-6.3x over cuBLAS (A100).

### B9. SparseDecoding (Wang et al.) - arXiv 2026 (2610.12327)
- URL: https://arxiv.org/abs/2610.12327 ; project page https://wang-qitong.github.io/SparseDecoding
- Regime: **N:M at 50% with M <= 32, batch-one decoding (SpMV)**; A100.
- Format: values + **32-bit bitmask words** (1 bit per input column); because the pattern is 50% N:M with M | 32, each 32-bit word has exactly 16 set bits -> **fixed-step traversal**, uniform work per thread. bits/w = 9.
- Finding: 2:4 sparse tensor-core kernels (cuSPARSELt) give 1.31-1.46x in prefill but **0.85x in decode** on A100 (Llama-3-8B). Their CUDA-core SpMV gives up to 1.48x e2e decode speedup.
- Mechanism in one sentence: N:M pruning so a bitmask SpMV can traverse every row in the same number of steps on CUDA cores.

### B10. SlideSparse (Shao, Hao et al., PKU/MSR) - arXiv 2026 (2603.05232)
- URL: https://arxiv.org/abs/2603.05232
- (2N-2):2N patterns (4:6, 6:8, 8:10) decomposed offline into N-1 overlapping 2:4-compliant windows ("Sliding Window Decomposition") run with **cuSPARSELt**; "Activation Lifting" fuses the required activation duplication into per-token quantization. Speedup bounded by N/(N-1) (1.33x at 6:8) and only in the compute-bound regime; SpenseGPT reports ~1.04x at decode on B200. GPUs: A100, H100, B200, RTX 4090, RTX 5080, DGX Spark; FP4/INT8/FP8/BF16/FP16.

### B11. SpenseGPT / Spense (Lee, Hwang, Rajbhandari, Snowflake) - arXiv 2026 (2606.10445)
- URL: https://arxiv.org/abs/2606.10445
- Hybrid format: a contiguous **2:4 region + a dense region** per weight matrix (no custom kernel: cuSPARSELt + cuBLAS); one-shot pruning picks the dense rows/columns. 1.2x e2e decode on B200 FP8 (Qwen3-32B, Seed-OSS-36B).

### B12. PATCH / STOICC (Hourri, Mozaffari, Dehnavi, Toronto) - NeurIPS 2026 (arXiv 2509.23410)
- URL: https://arxiv.org/abs/2509.23410 ; code https://github.com/Paramathic/patch ; STOICC docs https://paramathic.github.io/stoicc-docs/pages/patch.html (**kernel details unverified**)
- **Tile-level hybrid sparsity**: each weight tile is learned to be dense or 2:4 (Gumbel-softmax mask, frozen weights), 0-50% global sparsity; executed by the STOICC tile-level sparse kernel; 1.18-1.38x e2e over dense on A6000 (LLaMA-2 7B).

### B13. SLiM (Mozaffari, Yazdanbakhsh, Dehnavi) - ICML 2025
- URL: https://arxiv.org/abs/2410.09615 ; code https://github.com/Paramathic/slim (39 stars)
- 2:4 + 4-bit + low-rank adapters; kernel path = **Sparse-Marlin** for the sparse-quantized part; 3.8x/4.3x layer-wise on RTX 3060/A100 vs fp16 dense (nominal bits ignore 2:4 metadata; Qin 2026 notes 4-bit+2:4 costs 3.1 bits/w).

### B14. STBLLM (Dong et al.) - ICLR 2025
- URL: https://proceedings.iclr.cc/paper_files/paper/2025/file/ff997469ac66cf893c4183efeb22212a-Paper-Conference.pdf ; code https://github.com/pprp/STBLLM
- Structured binarization: **1-bit weights with 2:4 (N:M) sparsity**; custom CUDA kernel on Ampere/Ada sparse tensor cores; 263.45 TFLOPS at seq 8192 on RTX 4090 (79.7% of 2:4 peak), 17.85x over ABQ-LLM 2-bit (compute-bound regime, not decode).

### B15. Channel permutations for N:M (Pool, Yu, NVIDIA) - NeurIPS 2021
- URL: https://proceedings.neurips.cc/paper/2021/hash/6e8404c3b93a9527c8db241a1846599a-Abstract.html ; code apex/contrib/sparsity (ASP)
- Offline input-channel permutation (applied to the producer layer's output so no runtime cost) to improve 2:4 accuracy. Follow-ups: **HiNM gyro-permutation** (Yu, Yi, Lee, Shin, arXiv 2407.20496: hierarchical N:M = column-vector sparsity then row-wise N:M, with a GPU kernel that permutes layers independently at runtime) and Learnable Permutation (arXiv 2601.22980).

### B16. Jigsaw (Zhang, Liu, Yang, Feng, Yang, Liu, Luan, Qian, Beihang) - ICPP'24
- URL: https://dl.acm.org/doi/10.1145/3673038.3673108 (pp. 1124-1134). **Only the abstract and third-party descriptions were accessible.**
- "Multi-granularity sparsity reorder" that **reorders columns of an unstructured (DLMC) matrix so vectors become 2:4-compliant**, a reorder-aware hierarchical storage format and kernel on sparse tensor cores; builds on VENOM; speedup over cuBLAS claimed. Batch regime and numbers unverified.

### B17. MP-SpMM "Bridging the Gap between Unstructured SpMM and Structured Sparse Tensor Cores" (Dong, Shen, Jiang, ... Jin, HUST) - SC'25
- URL: https://dl.acm.org/doi/10.1145/3712285.3759849 (pp. 645-660); artifact https://zenodo.org/records/16933452 (CGCL-codes/MP-SpMM, CUDA). **Numbers unverified.**
- **Matching-and-padding** (maximum-matching inspired) converts general sparse matrices into 2:4 or 1:2 structured blocks for mma.sp, with a storage format for coalesced access; general SpMM (SuiteSparse/graph style), not LLM decode.

### B18. Shfl-BW (Huang et al., UCSB/Alibaba) - DAC'22
- URL: https://arxiv.org/abs/2203.05016
- **Shuffled block-wise sparsity**: row and column permutations + block sparsity so pruned Transformer weights run on tensor-core block-sparse kernels; 1.81/4.18/1.90x on V100/T4/A100 at 75% (GEMM 2048x128x2048 style).

### B19. vectorSparse (Chen, Qu, Liu, Ding, Xie) - SC'21
- URL: https://sc21.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap323.html ; code https://github.com/apuaaChen/vectorSparse
- Column-vector sparse encoding (1-D blocks 2x1/4x1/8x1) with "1D octet tiling" on tensor cores; 1.71-7.19x over cuSPARSE; beats cuBLAS HGEMM only above ~70% (8x1) / ~90% (4x1).

### B20. Magicube (Li, Osawa, Hoefler) - SC'22 (best paper finalist)
- URL: https://arxiv.org/abs/2209.06979 ; code https://github.com/ParCIS/Magicube (91 stars)
- **SR-BCRS** (strided row-major block CRS) for 1-D vector blocks (8x1/4x1/2x1) of **int8/int4** values; low-precision `mma` m8n8k16 (int8) / m8n8k32 (int4), mixed precision; A100; 1.44x over cuSPARSE, 1.43x over vectorSparse, 1.43x e2e over dense fp16 Transformer inference.

### B21. DFSS (Chen, Quan, Qu, Liu, Ding, Xie) - PPoPP'23
- URL: https://arxiv.org/abs/2203.00091 ; code https://github.com/apuaaChen/DFSS
- Dynamic **2:4 (and 1:2) attention**: fused SDDMM that computes QK^T, prunes to 2:4 and writes the compressed format + metadata in one pass, then mma.sp; 1.27-1.89x over dense attention.

### B22. Haziza et al. (Meta) "Accelerating Transformer Inference and Training with 2:4 Activation Sparsity" - ICLR'25 workshop (arXiv 2503.16672)
- URL: https://arxiv.org/abs/2503.16672
- Squared-ReLU FFN activations (84-98% sparse) pruned token-wise to 2:4, FP8 mma.sp on H100: 1.5-1.7x matmul, 1.3x FFN; compute-bound regime only (prefill/large batch).

### B23. HieraSparse (NTU) - arXiv 2026 (2604.16864)
- URL: https://arxiv.org/abs/2604.16864 ; code https://github.com/psl-ntu/HieraSparse
- Hierarchical semi-structured (N:M) **KV-cache** attention on sparse tensor cores via TileLang `mma.sp.m16n8k32`; 1.71x decode / 1.34x prefill attention speedup; reports Mustafar's bitmap kernel slower than dense in its setup.

### B24. Mustafar (Joo, Hosseini, Hadidi, Asgari) - NeurIPS 2025
- URL: https://arxiv.org/abs/2505.22913 ; code https://github.com/dhjoo98/mustafar
- Unstructured (per-token magnitude) **KV-cache** pruning to 70% with a bitmap format and a batched-SpMV attention kernel operating on the compressed cache; 2.23x throughput claimed (contested by HieraSparse).

---------------------------------------------------------------------------------------------------------
## C. General SpMM/SpMV on tensor cores (graph/scientific regime, >90% sparse) - mechanisms reusable for weights

### C1. TC-GNN (Wang, Feng, Wang, Huang, Ding) - USENIX ATC'23
- URL: https://arxiv.org/abs/2112.02052 ; code https://github.com/YukeWang96/TC-GNN_ATC23
- **Sparse Graph Translation (SGT)**: within each 16-row window, condense the nonzero columns into dense 16x8 TC blocks (remap column ids); TCF format (block partitions, remapped column ids, 32-bit); WMMA tf32 m16n16k8; A100; 1.70x over DGL.

### C2. DTC-SpMM (Fan, Wang, Chu) - ASPLOS'24
- URL: https://cse.hkust.edu.hk/~weiwa/papers/dtc-spmm-asplos24.pdf ; code https://github.com/HPMLL/DTC-SpMM_ASPLOS24 (per paper)
- **ME-TCF**: TCF with **8-bit intra-block column indices** (one 8-bit array instead of three 32-bit arrays); LSH-based row-similarity reordering; "strict-load" async pipeline; mma.sync m16n8k8 tf32 / m16n8k16 fp16 with 16x1 vectors; RTX 4090/3090; measures #IMAD/#HMMA ratio as the decode-overhead metric.

### C3. FlashSparse (Shi, Li, Xu, Fu, Wang, Wu, BUPT) - PPoPP'25
- URL: https://arxiv.org/abs/2412.11007 ; code https://github.com/ParCIS/FlashSparse (42 stars)
- **Swap-and-transpose**: compute C^T = B^T A^T so the sparse operand sits on the **n = 8 side** of m16n8k8/m16n8k16, shrinking the nonzero vector granularity from 16x1 to **8x1** (43% fewer MMAs on graph matrices); **ME-BCRS** format; coalesced column-index-driven B loads; H100/RTX 4090; 5.5x over DTC-SpMM, 3.22x over RoDe (geomean).

### C4. Acc-SpMM (Zhao, Li et al., CNIC CAS) - PPoPP'25
- URL: https://arxiv.org/abs/2501.09251 (code not located)
- **BitTCF**: a fixed `uint64` bitmap per TC block (on top of ME-TCF) for the nnz positions, data-affinity (BFS-community) reordering, multi-level pipeline, adaptive sparsity-aware load balancing; RTX 4090 2.52x avg (5.11x max) over cuSPARSE; A800, H100.

### C5. SMaT (Okanovic, Kwasniewski, Sylos Labini, Besta, Vella, Hoefler) - SC'24
- URL: https://arxiv.org/abs/2408.11551 ; artifact https://zenodo.org/records/13305901 (GitHub PatrikOkanovic/smat not resolvable via API)
- CSR -> **BCSR with 16x16 (MMA-shaped) blocks**, **row permutation** to reduce the number of nonzero blocks (up to 2.5x; column permutation judged not worth it), low-level `mma.sync` m16n8k16; A100; beats cuBLAS from ~78% sparsity on some matrices, 2.6x avg (125x max) over DASP/cuSPARSE/Magicube; includes an empirical BCSR SpMV performance model.

### C6. DASP (Lu, Liu) - SC'23
- URL: https://doi.org/10.1145/3581784.3607051 ; code https://github.com/SuperScientificSoftwareLaboratory/DASP (29 stars)
- **SpMV on MMA units**: rows classified long/medium/short, each packed into MMA-shaped blocks with a different strategy; fp64 and fp16; A100/H800; fp16 avg 1.70x/1.75x over cuSPARSE (up to 26-66x). Counter-point: Zhang et al. 2025 ("Can Tensor Cores Benefit Memory-Bound Kernels? (No!)", arXiv 2502.16851) derive a 1.33x ceiling for TC over CUDA cores on memory-bound fp64 kernels incl. SpMV.

### C7. RoDe (Pang, Fei, Qu, Zhang, Li, Tsinghua) - PPoPP'24
- URL: https://ppopp24.sigplan.org/details/PPoPP-2024-papers/4/ (no code found)
- CSR; each row split into a **regular part (fixed-size chunks) and a residual part**, optimized separately, load balancing + fine-grained pipelining on CUDA cores; 1.45x/1.49x geomean (SpMM/SDDMM) over SOTA on SuiteSparse.

### C8. HC-SpMM (2412.08902) and RSH-SpMM (2603.08734) - hybrid CUDA/Tensor-core routing
- HC-SpMM routes row groups to CUDA cores or TCs by a nnz/nonzero-column intensity metric (1.33x avg on graphs). RSH-SpMM (USTC, 2026) uses an **RS-Tile** representation with **bitmaps + `__popcll` prefix counts to assemble MMA fragments in registers** for TC-friendly rows and a CUDA path for irregular rows; 1.27-6.13x over SOTA. (RSH-SpMM is the second independent appearance of "bitmap -> popc -> fragment registers" after SpInfer.)

### C9. AsyncSparse (2604.17834) - Hopper features for SpMM
- URL: https://arxiv.org/abs/2604.17834
- TMA + warp specialization + **WGMMA** producer/consumer pipelines; BCSR for structured, Window-CSR for irregular sparsity. Not applicable to sm_89 (no TMA) but defines the Hopper baseline.

### C10. SPLAT (Khan et al., UIUC) - OOPSLA'25 (arXiv 2407.16847)
- URL: https://arxiv.org/abs/2407.16847
- **ACSR** (affine-compressed sparse row): O(rows) metadata for regular sparse-attention patterns (each row's nonzeros are an affine function), code-generated R-SDDMM/R-SpMM; A100; 2.05x/4.05x over Triton/TVM hand kernels. Attention masks only; not weight sparsity.

### C11. Compilers: SparseTIR (ASPLOS'23), TACO GPU scheduling (OOPSLA'20), Insum (2025)
- SparseTIR https://arxiv.org/abs/2207.04606, code https://github.com/uwsampl/SparseTIR (145 stars): composable formats + schedules in TVM; 1.20-2.34x over vendor libs on GNN ops; TC via decomposition (used by DTC-SpMM as baseline).
- TACO https://github.com/tensor-compiler/taco (1379 stars); Senanayake et al. OOPSLA'20 iteration-space transformations for GPUs (https://arxiv.org/abs/2001.00532).
- Insum (Won, Ahrens, Emer, Amarasinghe; https://arxiv.org/abs/2510.17505): format-conscious **indirect einsums** lowered via torch.compile to Triton; 1.20x over Sputnik on unstructured SpMM with one line of code.
- None generates bitmap-to-fragment decode; all are gather/CSR/BSR/ELL style.

---------------------------------------------------------------------------------------------------------
## D. Sparse-outlier + quantized kernels (sparsity used for a tiny set of outliers)

### D1. SqueezeLLM (Kim et al., Berkeley) - ICML'24
- URL: https://arxiv.org/abs/2306.07629
- 3/4-bit non-uniform LUT dense kernel + **fp16 outliers (0.45%) in CSR**, SpMV with a **balanced hybrid kernel** (~10 nonzeros per thread regardless of row) launched together with the dense kernel; A6000; up to 2.3x over fp16 (single-batch). Mechanism: dense-and-sparse decomposition W = D + S.

### D2. SpQR (Dettmers et al.) - ICLR'24
- URL: https://arxiv.org/abs/2306.03078 ; code https://github.com/Vahe1994/SpQR
- 3-4 bit bilevel quantization + unstructured outliers in CSR-like layout costing ~32 bits per outlier; custom GPU decode kernel loads an outlier slice into smem and each thread checks its rows; ~20-30% faster than fp16 at batch 1.

### D3. "Fast and Efficient 2-bit LLM Inference on GPU" (Jin et al.) - ICCAD'24 (arXiv 2311.16442)
- URL: https://arxiv.org/abs/2311.16442
- 2/4/16-bit intra-matrix mixed precision, 0.2-0.5% **sparse outliers via cuSPARSE CSR SpMV** (~0.06-0.15 extra bits/w, ~20% slowdown at 0.5%), asynchronous dequantization; RTX 3090; 1.74x e2e Llama2-7B.

---------------------------------------------------------------------------------------------------------
## E. Activation-sparsity GEMV kernels (gather-based, N = 1, no weight reconstruction)

- **Deja Vu** (Liu et al., ICML'23, https://arxiv.org/abs/2310.17157): contextual sparsity, Triton sparse GEMV gathering the predicted MLP neurons / heads.
- **TEAL** (Liu et al., ICLR'25, https://arxiv.org/abs/2408.14690): training-free activation thresholding; improved Triton GEMV (fused masking, better memory access) over the Deja Vu kernel; 1.53x/1.8x decode at 40/50% on A6000/A100.
- **PowerInfer** (Song, Mi, Xie, Chen, SOSP'24, https://arxiv.org/abs/2312.12456): hot/cold neuron split across GPU/CPU with neuron-aware vector operators (no dense conversion); RTX 4090.
- **Sakana/NVIDIA "Sparser, Faster, Lighter"** (Cetin et al., ICML 2026, https://arxiv.org/abs/2603.23198; code github.com/SakanaAI/sparser-faster-llms): **TwELL (Tile-wise ELLPACK)** built inside the matmul kernel; fused up/down FFN kernel with one warp per row using only active gate entries; hybrid capped-sparse + dense-overflow for training (CUDA cores for sparse, TCs for overflow); H100; up to 30% inference throughput at >95% activation sparsity.
- **SpQt** (arXiv 2511.04477) zigzag sparse GEMV for llama.cpp quantized weights (Apple GPUs, 0.17-0.72x at 50%); **metalSPARSE** (arXiv 2611.14545) 2:4 GEMV on Apple Silicon (87.5 GB/s). Not NVIDIA; listed for completeness.
- Neural Magic **nm-vllm `sparse_w16a16`** (https://github.com/neuralmagic/nm-vllm, 2024): unstructured 50% fp16 weight-sparsity kernels via the closed `nm-magic-wand` library; internals **unverified**.

---------------------------------------------------------------------------------------------------------
## F. Analysis / modelling papers relevant to kernel design
- Instruction Roofline for GPUs (Ding, Williams, PMBS'19, https://www.dcs.warwick.ac.uk/pmbs/pmbs19/PMBS19/pres/paper2.pdf): warp-instructions per transaction. Not yet applied to sparse-format decode in any paper found; SpInfer reports issue-slot utilization, DTC-SpMM #IMAD/#HMMA.
- Sparsity Roofline (Shinn et al., 2023, https://arxiv.org/abs/2310.00496): accuracy-sparsity-speedup model; FLOPs do not predict runtime for unstructured formats.
- "Can Tensor Cores Benefit Memory-Bound Kernels? (No!)" (Zhang et al., 2025, https://arxiv.org/abs/2502.16851): 1.33x theoretical cap for TC on memory-bound fp64 kernels (STREAM, SpMV, stencil).
- "Is 2:4 Sparsity Still Worth It?" (Qin, 2026, https://arxiv.org/abs/2610.28947; code github.com/PuppyQ08/24_quant_compare): equal-bit comparison with metadata counted on L40S/H100/RTX PRO 6000; at the quantization floor 2:4 gives 1.3-1.7x on linear layers; Blackwell sparse FP4 is pairwise 4:8; vLLM/LLM-Compressor dropped 2:4 in 2026.
- Maximov et al. (ACL 2026 industry, https://arxiv.org/abs/2507.03052): 8:16 patterns, 0.875 vs 0.75 bits/element metadata; no kernel.
- DECA (Gerogiannis et al., MICRO'25, https://iacoma.cs.uiuc.edu/iacoma-papers/micro25_4.pdf): "Roof-Surface" 3-D roofline (memory x vector x matrix units) for de-sparsify/dequantize on CPUs; near-core decompression accelerator; the vector-unit decode budget argument is the CPU analogue of our 1.2 warp-instr/byte budget.
- Survey: "Sparse Computations in Deep Learning Inference" (2025, https://arxiv.org/abs/2512.02550).
- Hardware STC proposals (not software): RM-STC (MICRO'23, 10.1145/3613424.3623775), VEGETA (HPCA'23), HighLight (MICRO'23), TB-STC (HPCA'25, transposable block-wise N:M), Coruscant-STC, Celty Sparse SIMT.
