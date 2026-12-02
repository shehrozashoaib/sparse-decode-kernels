# Adversarial novelty review of K1 "RowGather" (CUDA-core gather SpMM, lane = weight row, 1 b/w bitmap + fp16 stream, x register-resident via SHFL or k-major in smem, N = 1..32)

Reviewer agent: novelty-review-K1, 2026-11-25. Brief: find prior art that sinks ideas/K1_rowgather.md, looking where
lit/OCCUPIED.md (M4, gap G3), lit/kernels.md and the K1 idea document did not: general SpMM/SpMV literature (not only
LLM papers), vendor and inference-engine code, 2025-26 preprints, other GPU vendors, dispatch practice. Sources:
WebSearch (standard + extended), arXiv API (export.arxiv.org, https), arXiv HTML full texts, pdftotext on PDFs fetched by
curl (USENIX ATC'25 GeneralSparse, HPDC'18 RS-SpMM, Yang/Buluc/Owens 2018, OpenAI 2511.13653), Sourcegraph stream API.
Unreachable: Semantic Scholar API (429 on every call), the SSpMM TPDS'25 PDF (connection reset twice), ACM DL (403, as
before). Sourcegraph's global index returned a single hit even for `__popc file:\.cu$`, so the code-search negative
results below are weak evidence. GitHub code search needs auth (`gh` not logged in).

What K1 claims (ideas/K1_rowgather.md "Severity check"): (i) N = 2..32 unstructured gather on CUDA cores with
register-resident x via shuffles and an fp16 value stream analysed against the instruction budget, (ii) the measured
crossover vs tensor-core bitmap decode, (iii) the quantified imbalance cost of unstructured vs balanced masks. The
idea document's own prior-art list stops at Sputnik, SparseDecoding, SPDP, Celty, nmSPARSE, SpInfer, Flash-LLM.

## 1. Every candidate examined (URL, verdict, exact overlapping element)

Verdict key: KILLS = anticipates a claimed delta; PARTIAL = shares a load-bearing element; UNRELATED = checked, no overlap.

### A. CUDA-core sparse kernels for pruned LLM weights at small N (the regime K1 claims)
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 1 | **GeneralSparse** (Wang, Guo, Xiao, Chen, Tan; ICT/CAS), USENIX ATC'25, pp. 417-432; code github.com/Wangyaoyuu/GeneralSparse | https://www.usenix.org/conference/atc25/presentation/wang-yaoyu (PDF read in full via curl) | **KILLS claim (i) at N = 8** | Code-generated **CUDA-core SpMM for pruned LLM weight matrices** (Wanda/SparseGPT/magnitude/random, 50-90%), fp16, **batch size N = 8 / 32 / 64**, A100 and V100. Division abstraction: "dense matrix is divided into 1 column for thread (thread column = 1) and **each thread processes one row of sparse matrix**"; adjacent threads form thread-groups over dense columns ("threads load the same non-zero elements in sparse matrix but different columns of dense matrix"), i.e. lane = sparse row with x columns spread over a thread group is one of its enumerated allocations. Reductions: THREAD_TOTAL (MAD in registers), WARP_TOTAL ("warp-level shuffle instruction and registers"), BLOCK_TOTAL (smem); a "BITMAP" here marks row boundaries for segmented reduction (not an index format). Format adjustments: sort, pad, interleave, vector loads (CSR-derived; indices at full width). Cost model picks allocation + reduction offline per matrix. Results: "1.84/1.57/1.30x at 8 batch size on A100 over Sputnik, sparTA and Flash-LLM (2.24/1.37/1.31x at 32 and 3.37/1.27/1.38x at 64)"; "the performance bottleneck is limited by the memory access rather than the computing power" vs tensor cores. Does NOT: use a bitmap index (16-32 b/nnz), hold x in registers across the warp, evaluate N < 8, report instruction counts, or report a CUDA-core vs TC crossover in N. lit/OCCUPIED.md M4 says "N = 2..32 unstructured on CUDA cores is unoccupied": **wrong at N = 8 and 32**; lit/patterns.md lists GeneralSparse by abstract only. |
| 2 | **MACKO-SpMV** (Macko, Boza; Comenius Univ.), arXiv 2511.13061, Nov 2025; code github.com/vlejd/macko_spmv | https://arxiv.org/html/2511.13061 | **KILLS "N = 1 CUDA-core SpMV for 30-90% pruned LLM weights on an RTX 4090"** (PARTIAL for N >= 2) | CSR with **4-bit fixed-width delta column codes** (padding zeros for gaps > 16) + fp16 values: ~1.25 x 16(1-s) + padding b/w (10 b/w at 50%, vs K1's 9.04). Kernel: split-K GEMV adapted from CUTLASS, **one warp per row**, 8 elements per thread per step, deltas shared with `__shfl_sync`, column indices rebuilt by a **5-level `__shfl_up_sync` warp prefix sum** (same primitive as K1's popcount scan), ROMA alignment, V read from global (caching listed as future work). RTX 2080S / 3090 / **4090**; LLaMA-2/3, OPT, Qwen2, Mixtral shapes; 0-95% sparsity. 1.2-1.5x over cuBLAS at 50% fp16 (K1 at N = 1, 50%: 1.6x on 4096x11008), 1.9-2.6x over Sputnik, 2.2-2.5x over DASP, Sputnik wins at 95%; end-to-end Llama2-7B Wanda-50% 1.48x. "MACKO does not put any constraints on the number of non zeros in each row." Small-batch SpMM is its stated future work. Not in lit/ at all. |
| 3 | **EC-SpMV** (Lin, Sun, Lu, Sun; USTC), arXiv 2507.12205, Jul 2025 | https://arxiv.org/html/2507.12205v1 | PARTIAL (N = 1) | Hierarchical block extraction + EC-CSR (per-warp-sub-block base index + 4/8-bit deltas, padded: 30% padding at 90% with 4-bit), **warp per block, lane per column sub-block, x read from global, partial sums in registers, warp reduction + atomicAdd, double-buffered prefetch, row-swizzle balancing**; CUDA cores; fp16/fp32; RTX 3080Ti/3090/4090; SparseGPT 70-90% LLaMA-2/OPT 7-70B; 2.43x geo-mean over DASP (fp16), 55% less storage than CSR; llama.cpp e2e +10-15%. Batch 1 only. In lit/patterns.md by one line; not in kernels.md/OCCUPIED.md. |
| 4 | SparseDecoding (Wang et al.), arXiv 2610.12327 | https://arxiv.org/html/2610.12327 | PARTIAL | 32-bit bitmask words, fixed-step loop ("a bit-scan operation finds the least significant set bit ... and that bit is then cleared" = K1's FLO/clear loop), **Triton**, x not staged in smem (".ca loads, L1/L2 reuse"), autotuned split-K + atomicAdd, N:M only, N = 1, A100; cuSPARSELt 0.85x at decode. Already cited by K1; note the kernel is Triton and the traversal primitive is identical to K1's. |
| 5 | SPDP (Kim, Lee, Do), PVLDB 19(11) 2026 | https://arxiv.org/html/2607.21985v2 | PARTIAL | Column-major 256x1 tiles with four uint64 bitmaps; CUDA-core spMspV; **MaskedPopcount rank** (`__popcll`) per lane; XTile cp.async'd to smem, "the decoded WTile and the XTile, both kept in registers"; split-K to a reduction workspace; predicate registers for inactive columns; N = 1 ("Batched DP is listed as future work"); A10G/L4; 1.24-1.37x over SpInfer. Already cited by K1. |
| 6 | Celty (Yin, Panda), ICCAD'26 | https://arxiv.org/abs/2608.01536 | PARTIAL | RLC-CSC, warp prefix sum over run lengths, scatter-accumulate into smem; N = 1. Already cited. |
| 7 | Lu et al., DAC'26 (2:4 + slot filling + CSR residual) | https://arxiv.org/html/2607.08786 | PARTIAL (baseline family) | Residual CSR layer on CUDA cores; "metadata decoding is processed by the slower CUDA cores, excessive decoding complexity can become a major bottleneck" = an instruction-budget argument in prose; H100, N = 16/32, 50-70%. |
| 8 | nmSPARSE (MLSys'23) / NM-SpMM (2503.01253) | https://proceedings.mlsys.org/paper_files/paper/2023/hash/a10deb4d5227a8ea307ea8ff3cb712f4-Abstract-mlsys2023.html | PARTIAL | EW-N:M SpMV/SpMM on CUDA cores with conflict-free smem gathers of x (the smem-x variant of K1 exists here, under a balance constraint). Already cited. |
| 9 | Sputnik (SC'20) | https://arxiv.org/abs/2006.10901 | PARTIAL | CSR gather SpMM, CUDA cores, ROMA, row swizzle, subwarp tiling. **Correction to the idea document**: Sputnik is not "tuned for N >= 64"; its heuristic "select[s] the n-dimension tile size to be N, rounded up to a power of 2, up to a maximum of 64", so N = 1..32 is a first-class case (K1 measured it at N = 2 and found it 2.4-4.1x slower, which is the real argument). |
| 10 | SparseRT (PACT'20) | https://arxiv.org/abs/2008.11849 | UNRELATED | Pattern baked into PTX; fp32; 90-95%. |
| 11 | OpenAI "Weight-sparse transformers have interpretable circuits" (Gao et al.), arXiv 2511.13653, Appendix on kernels; code github.com/openai/circuit_sparsity | https://arxiv.org/abs/2511.13653 | PARTIAL (framing) | "Option 1: CUDA Core GEMMs ... CUDA cores have no tiling requirements and can thus efficiently operate on sparse data, though they are much slower. We find that CUDA core GEMMs are more efficient than their Tensor Core counterparts at sub-1% sparsity levels" (i.e. density < 1%, training regime, H100). A reviewer will quote this against any CUDA-core claim; K1 must answer that at decode (bytes-bound, N <= 8) the comparison inverts, and show it. |
| 12 | SparAMX (Intel), arXiv 2502.12444 | https://arxiv.org/html/2502.12444v1 | UNRELATED (CPU) | Unstructured sparse decode on AMX CPUs. Cite only as evidence that "unstructured decode on non-tensor units" is a live topic. |

### B. Register-resident operand + shuffle in SpMM/SpMV (mechanism (b) of the brief)
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 13 | **RS-SpMM, "Efficient Sparse-Matrix Multi-Vector Product on GPUs"** (Hong, Sukumaran-Rajam, ..., Sadayappan), HPDC'18 | https://par.nsf.gov/servlets/purl/10126672 (PDF read) | PARTIAL (**the "Register Shuffle" name is taken**) | The dense multi-vector input is a "[K]" block with **K = 8, 32, 128, 512**; "the threads in a warp are spread across K" (lane = dense column n), the sparse row's (index, value) pairs are loaded 32 at a time into one register per lane and **broadcast with `__shfl(index_buf, mod)` / `__shfl(value_buf, mod)`**; each lane multiplies by its own column of the input (held in smem for heavy rows, global for light rows); partial sums in registers; `atomicAdd` into the output; thread coarsening along K halves the shuffles. This is the **transpose of K1** (K1: lane = sparse row, shuffles x; RS-SpMM: lane = dense column, shuffles the sparse entries). Both put the warp's exchange on SHFL and keep accumulators in registers. The "lane over N" orientation is what K1's smem variant and SpInfer's TC path do implicitly. SuiteSparse, fp32/fp64, P100. |
| 14 | Yang, Buluc, Owens, "Design Principles for Sparse Matrix Multiplication on the GPU", Euro-Par'18 | https://arxiv.org/abs/1803.08601 (PDF read) | PARTIAL | Row-split SpMM: warp per row, "a round of 32 broadcasts (using the 'shuffle' warp intrinsic shfl) by each thread to inform all other threads" of (col_ind, valA), lanes own B columns, coalesced B loads; register-cost analysis ("32x the number of registers"); ILP vs TLP discussion; merge-based variant. Same orientation as #13. |
| 15 | Ben-Sasson, Hamilis, Silberstein, Tromer, "Fast Multiplication in Binary Fields on GPUs via Register Cache", ICS'16 (+ NVIDIA dev blog) | https://developer.nvidia.com/blog/register-cache-warp-cuda | PARTIAL (mechanism name) | "Register cache": a virtual per-warp cache built on `shfl` to replace shared memory for inputs. K1's register-resident x fetched by SHFL is a register cache in exactly this sense. Not applied to sparse matrices there. K1 must use the term and cite it. |
| 16 | SSpMM (TPDS 2025, Xue et al.?) | https://xuezy-mmi.github.io/files/2025-TPDS-SSpMM.pdf (unreachable, search snippet only) | UNVERIFIED PARTIAL | Search snippet: tensor-core SpMM "also proposes a Register Shuffle Method", 2-2.8x over prior SpMM on four TC generations, 2703 DLMC matrices x 7 sparsities. If its register shuffle moves B fragments between lanes, it is the TC analogue of K1's x shuffle. Owner should read. |
| 17 | GE-SpMM (SC'20) | https://arxiv.org/abs/2007.03179 | UNRELATED | Coalesced Row Caching puts the **sparse** row in smem, B from global; warp merging; GNN N >= 32. |
| 18 | DA-SpMM (Dai et al.), DAC'22 | https://arxiv.org/abs/2202.08556 | PARTIAL (dispatch framing) | Data-aware selection among SpMM designs (row-major vs ..., N-loop vs K-loop) with **N swept from 2 to 128**; "when N becomes larger, DA-SpMM prefers to select RM for N-loop and SR for K-loop". N-dependent algorithm selection for SpMM is published (graphs, fp32). |
| 19 | Bell & Garland CSR-scalar / CSR-vector (SC'09); Merge-based SpMV (SC'16); CSR5 (ICS'15); LightSpMV; SELL-C-sigma (Kreutzer 2014); MERBIT (2605.07391) | https://arxiv.org/abs/2605.07391 | UNRELATED (regime) | Classic N = 1 scientific SpMV: thread-per-row is CSR-scalar, warp-per-row is CSR-vector; SELL-C-sigma sorts rows into slices of C for SIMD. K1's "lane = row within a 32-row slab, trip = max popcount" is a sliced-ELLPACK-like work distribution over a bitmap stream; say so. No LLM/bitmap/fp16 work found under these names (search (a) terms "SELL-C-sigma LLM", "CSR5 LLM", "merge-based LLM": nothing). |

### C. k-major activation layout in shared memory / SpMM as batched SpMV (mechanism (c))
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 20 | nmSPARSE (#8) | as above | PARTIAL | x gathered from smem with conflict-free layout for EW-N:M SpMM; K1's "_xsmem" variant minus the balance guarantee. |
| 21 | RS-SpMM (#13), Yang et al. (#14) | as above | PARTIAL | Multi-vector SpMM with the dense block in smem indexed by the shuffled column index: the "SpMM as batched SpMV with vector loads of B" structure, 2018. |
| 22 | SPDP (#5) | as above | PARTIAL | XTile cp.async'd to smem then registers (N = 1). |
| 23 | Batched SpMM for GCNs (1903.11409), cuTeSpMM (2504.06443) | https://arxiv.org/abs/1903.11409 | UNRELATED | Many small SpMMs / TC general SpMM. |
No paper was found that stores x k-major as N-vectors read with LDS.64/128 per nonzero for small N on LLM weights; but given #13/#14/#20 this is a layout choice, not a mechanism.

### D. CUDA-core vs tensor-core crossover in N / dispatch by N (brief items (d) and (5))
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 24 | Coruscant (MICRO'25), Fig. 24b | https://dl.acm.org/doi/10.1145/3725843.3756065 | PARTIAL | Latency crossover of its TC bitmap kernel vs cuBLAS at N ~ 64 (30%) and ~128 (50-70%) (search snippet; full text 403). A sparse-vs-dense crossover in N, not CUDA-core-vs-TC. |
| 25 | UnionSparse (TCAD 2026) | https://arxiv.org/html/2608.09291v1 | PARTIAL | Decode-width sweep **N in {1,2,4,8,16,32}** vs SpInfer/Flash-LLM/cuBLAS/cuSPARSE/Sputnik/SparTA: advantage "remains high at N=16, and then narrows at N=32, where dense Tensor-Core kernels benefit more from regular dataflow"; W4A4 int TCs, Orin/Thor. The N-sweep methodology K1 uses is published for sparse decode kernels. |
| 26 | metalSPARSE (Awasthi), arXiv 2611.14545 (Apple) | https://arxiv.org/html/2611.14545v1 | PARTIAL (**dangerous framing**) | 2:4 GEMV with **batch tiers**: "At B<=3 the grid is one 32-lane simdgroup per (row, batch item)" with "no threadgroup memory and no barrier", B = 4-7 transposed x, B = 8 simdgroup_matrix, "**Above B=8 the GEMV tiers lose to a GEMM**"; "sparsity converts to time at 98% of its byte ceiling"; zero-skipping gives only 1.14x "operand delivery, not arithmetic, is the limit". A measured small-N tiering of a sparse decode GEMV against a byte roofline exists (another vendor, 2:4, 9 b/w). |
| 27 | llama.cpp CUDA `MMVQ_MAX_BATCH_SIZE = 8` (CUDA-core vector kernel vs MMQ tensor-core int8 path) and PR #23227 per-quant thresholds on AMD | https://github.com/ggml-org/llama.cpp/pull/23227 | PARTIAL (dispatch is standard practice) | Production inference engines already dispatch CUDA-core GEMV at N <= 8 and tensor-core GEMM above, with the threshold depending on dequant cost per row ("the per-row GEMV cost is dominated by dequantisation"). K1's "N <= 8 CUDA-core gather" boundary is the same number for the same reason (per-row decode cost on the non-TC pipes). |
| 28 | ReSET (NVFP4), arXiv 2606.13233, appendix | https://arxiv.org/pdf/2606.13233 | PARTIAL | "For M=1,2, the CUDA-core small-M kernel is always used because it is faster in this regime. For intermediate sizes, the runtime selects between the two kernels based on measured latency for each (M, shape) pair ... fixed at graph-capture time." Shape-aware CUDA-core/TC dispatch for quantized decode, 2026. |
| 29 | tinygemm (any4, 2507.04610) | https://arxiv.org/pdf/2507.04610 | PARTIAL (counter-evidence) | Claims tensor cores still beat scalar paths at M = 1 for int4 dense GEMV. Reviewers may cite it against K1; K1's answer is the 1 b/w index decode that TCs cannot consume at N <= 4 without 50-87% n-waste (OCCUPIED M2(b)). |
| 30 | HC-SpMM (2412.08902), RSH-SpMM (2603.08734), RoDe, DASP | https://arxiv.org/abs/2412.08902 | PARTIAL | Route rows/tiles between CUDA cores and tensor cores by local density (graphs). Dispatch by density exists; dispatch by N with a budget model does not. |
| 31 | "Can Tensor Cores Benefit Memory-Bound Kernels? No!" (2502.16851) | https://arxiv.org/abs/2502.16851 | PARTIAL | 1.33x TC cap on memory-bound SpMV; supports K1's N = 1 argument, so K1 cannot claim the insight. |
| 32 | Sakana/NVIDIA "Sparser, Faster, Lighter" (TwELL), ICML 2026 | https://arxiv.org/html/2603.23198v2 | PARTIAL (same gather structure, activation sparsity) | Fused FFN "launched on a grid made of single warp CTAs each processing a different row", active indices "distributed across lanes with warp shuffles", per-lane half multiplies + warp reductions (CUDA cores) for the sparse path, dense TC path for overflow rows: a **hybrid CUDA-core-sparse / TC-dense dispatch at ICML**. Activation, not weight, sparsity; H100. |

### E. Other vendors (brief item (e))
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 33 | metalSPARSE (#26) | as above | PARTIAL | See D. |
| 34 | SpQt, "Practical activation sparsity for quantized LLMs on personal devices", arXiv 2511.04477 (Metal + CUDA) | https://arxiv.org/html/2511.04477 | PARTIAL (structure) | Zigzag layout: "a SIMD group of 32 lanes forms four 8-lane groups, each of which decodes one 256-weight block ... keeps 32 running sums, one per row, in registers"; SIMD shuffles combine sums; float atomics; equal-work slices of the active-column list. Lane-owns-rows-with-register-accumulators GEMV on Apple and NVIDIA, activation sparsity only, weights dense. |
| 35 | Zubair & Bauinger, "Performance Optimization of Deep Learning Sparse Matrix Kernels on Intel Max Series GPU", arXiv 2311.00368 | https://arxiv.org/abs/2311.00368 | UNRELATED | ESIMD SYCL SpMM/SDDMM vs oneMKL and Sputnik-class CUDA on V100; DLMC regime. |
| 36 | AMD ROCm / MI300 sparse GEMV for pruned LLM weights | (searched: "AMD ROCm unstructured sparse weight GEMV", "sparse GEMV MI300X") | UNRELATED | Nothing found beyond llama.cpp's MFMA MMVQ thresholds (#27). |

### F. Activation-sparsity gather kernels (same gather structure, different sparsity)
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 37 | TEAL (ICLR'25), Deja Vu (ICML'23), La RoSA, Prox, FloE | https://arxiv.org/abs/2408.14690 | PARTIAL | Triton/CUDA column-gather GEMV skipping zero activations; fp16 atomics; N = 1. |
| 38 | PowerInfer (SOSP'24) | https://arxiv.org/abs/2312.12456 | PARTIAL | "Neuron-aware" row/column sparse operators in llama.cpp (4,200 lines C++/CUDA), RTX 4090; N = 1. |
| 39 | SparseInfer (2411.12692) | https://arxiv.org/abs/2411.12692 | PARTIAL | Sparse GEMV with a per-row skip flag, one warp per row; N = 1. |
| 40 | Mustafar (NeurIPS'25) | https://arxiv.org/html/2505.22913v2 | UNRELATED (kernel) | Bitmap KV cache, but "load-as-compressed, compute-as-dense" on tensor cores (Coruscant style); below dense at batch 1. |

### G. Libraries, engines, code search
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 41 | nm-vllm `sparse_w16a16` / nm-magic-wand (Neural Magic, 2024) | https://github.com/neuralmagic/nm-vllm | UNVERIFIED | Closed kernels; Lu et al. describe it as "extending the bitmask expansion concept to matrices ... decompressed sparse submatrices processed by tensor cores" (TC path, not gather). Repo archived; nothing to cite as a gather kernel. |
| 42 | DeepSparse / SparseML GPU | (searched) | UNRELATED | CPU engine; no GPU unstructured kernels found. |
| 43 | vLLM / llama.cpp unstructured-sparse weight PRs | (searched) | UNRELATED | None found; llama.cpp has activation-sparse forks (PowerInfer, SpQt) only. |
| 44 | SparseTIR (ASPLOS'23), TACO, SparseDitto (2608.05033, agentic codegen for SpMV/SpMM/SpGEMM) | https://www.alphaxiv.org/abs/2608.05033 | UNRELATED | Compilers; GeneralSparse beats SparseTIR 1.21-1.34x at N = 8-64 (its Table). |
| 45 | Sourcegraph `.cu` searches: `__popc gemv`, `bitmask spmv`, `__ffs __shfl_sync spmv`, `gemv bitmap half __popc`, `__clz __shfl_sync sparse half` | https://sourcegraph.com/search | UNRELATED (weak) | 0 hits each, but the index also returned a single hit for `__popc file:\.cu$`, so this is not evidence of absence. SPDP (github.com/AIDASLab/SPDP), MACKO (vlejd/macko_spmv), GeneralSparse, cudac (moui0/cudac), Sputnik are the public CUDA-core sparse LLM kernels to diff against by hand. |

### H. ICML / NeurIPS / ICLR 2024-2026 systems-track papers with "sparse" + "decode"/"GEMV"
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 46 | TEAL (ICLR'25), Sakana TwELL (ICML'26), Mustafar (NeurIPS'25), SLiM (ICML'25), STBLLM (ICLR'25), PATCH (NeurIPS'26), SparseRL (ICLR'26 oral, Wang et al. ICT/CAS: RL-generated sparse CUDA kernels) | https://iclr.cc/media/iclr-2026/Slides/10009121.pdf | UNRELATED to PARTIAL | None is a CUDA-core gather kernel for static unstructured weights at N = 2..32. SparseRL (same group as GeneralSparse) shows the group is active on sparse CUDA generation; expect a follow-up. No ML-venue paper found with "sparse decode GEMV" as its kernel contribution; the kernel papers live at ATC/EuroSys/VLDB/ICCAD/DAC/MICRO/arXiv. |

Not found anywhere: (1) a 1 b/w bitmap gather SpMM on CUDA cores evaluated at N = 2, 4, 16 on real pruned LLM weights;
(2) the orientation lane = weight row with x column-distributed over lanes and fetched by SHFL from lane k (the exact
transpose of RS-SpMM/Yang 2018); (3) a measured MIO/shuffle-pipe cost model locating the CUDA-core-to-TC crossover in N
for sparse weights; (4) the imbalance cost of real Wanda/SparseGPT masks for a row-per-lane gather. Items (2)-(4) survive;
item (1) survives only at N in {2, 4, 16} because GeneralSparse covers N = 8 and 32 with 16-32 b/nnz indices.

## 2. The three most dangerous works and what K1 must claim to stay distinct

**(A) GeneralSparse, USENIX ATC'25 (+ its public code).** Same thesis ("pruned LLM weights, unstructured, SpMM on CUDA
cores beats Sputnik/SparTA/Flash-LLM at decode batch sizes"), same baselines, N = 8 is its headline point, fp16, A100,
one of its enumerated mappings is thread = sparse row with the dense columns spread across a thread group, and its
reductions use warp shuffles. A reviewer who knows ATC will write "GeneralSparse already does CUDA-core SpMM at N = 8 for
pruned LLMs with a cost model; what is new?". Distinct claim K1 must make, in these words: GeneralSparse streams CSR-class
indices (16-32 b/nnz after sort/pad/interleave, so >= 50% more bytes than the fp16 values at 50%) and reads the dense
operand from global/L1 per nonzero; K1 streams a 1 b/w bitmap (9.04 / 5.84 / 2.64 b/w at 50/70/90%, the same bytes as the
tensor-core bitmap kernels) and keeps the k-slice of x in the warp's registers, so its per-nonzero cost is O(N) SHFL +
O(N) FFMA + 6 scalar instructions and the kernel is DRAM-bound at N <= 8 at every sparsity, which GeneralSparse never
shows (no instruction or byte accounting). K1 must (1) run GeneralSparse as a baseline on the 4090 (code is public,
sm_80 -> sm_89) at N = 8 and 32 on the same real masks, (2) report bits/weight side by side, (3) say that
GeneralSparse occupies N = 8/32 and that K1's N = 1-4 and N = 16 points plus the crossover are the additions. Without
(1) the paper is rejected on baselines alone.

**(B) MACKO-SpMV (arXiv Nov 2025) with EC-SpMV, SparseDecoding, SPDP, Celty behind it.** The N = 1 niche is not
"occupied by three 2026 papers" (idea doc) but by five, two of them on the RTX 4090 with LLaMA/OPT shapes, and MACKO
already reports 1.2-1.5x over cuBLAS at 50% fp16 with no mask constraint, 1.9-2.6x over Sputnik and 2.2-2.5x over
DASP, i.e. the same ranking K1 reports at N = 1. MACKO's kernel also uses a 5-level `__shfl_up_sync` warp prefix sum
(over deltas, where K1's is over popcounts) and split-K GEMV. A reviewer will say K1 at N = 1 is MACKO with a bitmap
instead of 4-bit deltas. Distinct claim: K1's N = 1 result is a sanity point, not a contribution; the format comparison
(1 b/w bitmap with FLO traversal, no padding entries, vs 4 b/nnz deltas with zero padding: K1 is 10% fewer bytes at
50%, 2.64 vs ~3.3 b/w at 90%) must be stated, MACKO must be run as a baseline at N = 1 on the same layers (public code,
4090), and the paper must not present any N = 1 number as new. EC-SpMV (block extraction) and MACKO both cite DASP and
Sputnik; K1 should add DASP to the N = 1 baseline table or explain why not.

**(C) RS-SpMM (HPDC'18) + Yang/Buluc/Owens (Euro-Par'18) + Ben-Sasson et al. "register cache" (ICS'16) + SpInfer/
SparseDecoding bitmaps.** Every mechanism element of K1 is in print: shuffle-based exchange of one operand inside the
warp while the other is lane-private in registers (RS-SpMM broadcasts the sparse (index,value) pair, lanes own dense
columns, accumulators in registers, atomicAdd epilogue, thread coarsening to halve shuffles); the term "register
shuffle method" is RS-SpMM's; "register cache via shfl replacing shared memory" is Ben-Sasson's; 32-bit row bitmask
words with bit-scan-and-clear traversal are SparseDecoding's; popcount-prefix placement of values from a cp.async-staged
compressed tile is SpInfer's; split-K with atomics is everyone's. What K1 did is choose the other orientation (lane =
sparse row, shuffle x from lane k) so that the trip count is the warp-max popcount and the output needs no scatter, and
it measured the shuffle pipe (0.5 SHFL per SM-cycle) as the binding resource. Distinct claim: K1 is "the RS-SpMM
orientation transposed for the regime where N < 32 and the sparse operand is a 1 b/w bitmap", and the contribution is
the measured consequence (DRAM-bound at N <= 8, MIO-bound from N = 16, crossover to TC bitmap decode at N = 16 for
>= 70% and N = 8 for 50% on real masks), not the shuffle mechanism. K1 must cite RS-SpMM and Yang et al. by name in the
mechanism paragraph and must not use "register shuffle" as a new term.

## 3. Overall verdict

As a standalone kernel K1 is (c), a re-implementation-adjacent re-orientation: CUDA-core gather SpMM for pruned LLM
weights at N = 8/32 exists (GeneralSparse, ATC'25), at N = 1 exists five times over (MACKO, EC-SpMV, SparseDecoding,
SPDP, Celty), shuffle-based register-resident operands in SpMM exist (RS-SpMM, Yang 2018, register cache), bitmap +
popcount/bit-scan traversal exists (SpInfer, SparseDecoding, SPDP), and N-dependent CUDA-core/TC dispatch is production
practice (llama.cpp MMVQ <= 8, ReSET, metalSPARSE tiers, DA-SpMM). The measured content that no one has published is
real but narrow: (i) the N = 2, 4, 16 points and the crossover against tensor-core bitmap decode on real Wanda/SparseGPT
masks at 50-90% (N = 16 at >= 70%, N = 8 at 50%); (ii) the MIO-pipe (shuffle) budget model with measured constants
showing the gather is bound by x delivery, not issue, from N = 16 regardless of x placement (registers or smem), and
that the 64-column even/odd bitmap exists to cut the popcount scan; (iii) lane utilisation 73/63/45% (iid), 46% at 90%
on Wanda, and the row-imbalance cost (+3% at N = 1, +8% at N = 8 on SparseGPT q/k). With those three measured against
GeneralSparse and MACKO as baselines the verdict is (b), a new combination with a measured gap, and the gap is small:
1 b/w vs 16-32 b/nnz indices (bytes), N < 8 coverage, and the crossover number. If the paper sentence is "a new
CUDA-core SpMM kernel for sparse LLM decode" it is rejected on GeneralSparse + MACKO; if it is "where, in N and
sparsity, a 1 b/w bitmap gather on CUDA cores beats tensor-core bitmap decode on real masks, and why (shuffle pipe)",
it is defensible as one section. It is not (a).

## 4. What K1 may NOT claim
1. First CUDA-core SpMM/gather kernel for unstructured pruned LLM weights in the decode regime (GeneralSparse ATC'25 at N = 8/32/64; Sputnik SC'20 at any N).
2. First CUDA-core SpMV (N = 1) for 30-90% pruned LLM weights, or first such kernel on an RTX 4090 (MACKO, EC-SpMV on 4090; SparseDecoding, SPDP, Celty).
3. Beating cuBLAS, Sputnik, cuSPARSE or DASP at N = 1 as a finding (MACKO: 1.2-1.5x / 1.9-2.6x / 2.8-13x / 2.2-2.5x; EC-SpMV 2.43x over DASP).
4. The shuffle-based exchange of one SpMM operand within a warp with the other operand lane-private in registers, or the names "register shuffle" / "register cache" (RS-SpMM HPDC'18; Yang/Buluc/Owens 2018; Ben-Sasson et al. ICS'16).
5. Bit-scan-and-clear traversal of a 32-bit row bitmask word (SparseDecoding), popcount-prefix placement of compressed values (SpInfer, SPDP MaskedPopcount), warp prefix sums for index reconstruction (MACKO, Celty, Yang 2018).
6. 1 b/w bitmap as a format (Endor, SpInfer, Coruscant, SPDP, SparseDecoding, Mustafar: OCCUPIED M13).
7. cp.async streaming of the compressed operand, split-K with atomics, row-slab tiling, warp-independent blocks (OCCUPIED M6/M7; MACKO and SparseDecoding use split-K + atomicAdd).
8. x in shared memory with conflict-free layout for CUDA-core SpMM (nmSPARSE; RS-SpMM heavy-row path).
9. Row swizzle / sorting for balance (Sputnik; EC-SpMV; GeneralSparse sort) - K1 does none and must say the imbalance is paid, not fixed.
10. That tensor cores lose to CUDA cores for memory-bound sparse decode in general (the "No!" paper, SparseDecoding's 0.85x, OpenAI's "sub-1% density" remark are the published positions; K1 adds only the N/sparsity map for one format on one GPU).
11. N-dependent dispatch between a CUDA-core path and a tensor-core path as an idea (llama.cpp MMVQ_MAX_BATCH_SIZE = 8; ReSET M = 1,2 rule; metalSPARSE B <= 3 / <= 8 / GEMM tiers; DA-SpMM N = 2..128; Sakana hybrid; HC-/RSH-SpMM by density).
12. Any statement that Sputnik is "tuned for N >= 64" (its n-tile heuristic covers N = 1..64); the honest statement is "Sputnik supports N = 1..32 and is 2.4-4.1x slower than K1 there because of 16-bit indices and L1 gathers".
13. Novelty of the N-sweep methodology (UnionSparse sweeps N = 1..32 against the same baselines).
14. That the smem k-major x variant is new (nmSPARSE, RS-SpMM, SPDP all stage x in smem); it is a measured variant.
15. Anything about N = 32: K1 loses to the TC bitmap kernel everywhere and to GeneralSparse presumably; it is a negative result and must be reported as one.
16. Portability claims to Apple/AMD (metalSPARSE and SpQt already have lane-owns-rows GEMV tiers on Apple).

## 5. Standalone kernel vs component of a dispatch

The dispatch framing is the only one that survives review, but it must be stated carefully, because dispatch by N is
itself standard practice (item 11 above) and OCCUPIED.md M12 already records per-tile path selection as occupied in
general. The defensible sentence is: "For unstructured 50-90% fp16 weights at decode, a 1 b/w bitmap format admits two
decoders of the same bytes: a CUDA-core gather (K1) and a tensor-core fragment decode (SpInfer-class / K2 when the mask
is <= 2:4 constrained). We give the instruction/MIO budget that predicts which one is DRAM-bound at each (N, sparsity),
verify it on real masks on an RTX 4090 (crossover N = 16 at >= 70%, N = 8 at 50%), and show that neither alone covers
N = 1..32." In that framing K1 is one of two decoders of a shared format, the model is the contribution, and
GeneralSparse / MACKO / SpInfer / cuSPARSELt / cuBLAS are the baselines at every N. Three conditions: (1) GeneralSparse
and MACKO are run as baselines (both public; GeneralSparse's cost model needs its code generator at sm_89, MACKO runs on
a 4090 as published); (2) the model is shown to predict the crossover before it is measured (RANKING predicted >= 32,
measurement gave 16 because SHFL is 0.5/SM-cycle: report that miss and the corrected model); (3) the paper does not
call the dispatch idea new, only the budget rule and the measured table. A standalone "K1 kernel" paper would be
compared sentence by sentence with GeneralSparse and MACKO and would not survive.

## Open items for the owner
- Build and run GeneralSparse (github.com/Wangyaoyuu/GeneralSparse, needs its code generator; A100/V100 sm_80 in the README) on the 4090 at N = 8/32 with the harness masks; this is now the mandatory CUDA-core baseline. Note that SparseRL (ICLR'26 oral, same group) suggests a successor is coming.
- Run MACKO-SpMV (github.com/vlejd/macko_spmv) at N = 1 on the same layers; add DASP (SC'23) to the N = 1 table or state why not.
- Read SSpMM (TPDS 2025, Xue et al.; PDF unreachable here) to see what its "Register Shuffle Method" shuffles.
- Read GeneralSparse section 3.2 (format adjustment) to quote its bits per nonzero; the ATC PDF gives sort/pad/interleave but no bit count.
- Fix ideas/K1_rowgather.md: Sputnik tile heuristic (not "N >= 64"); add GeneralSparse, MACKO, EC-SpMV, RS-SpMM, Yang 2018, register cache, metalSPARSE tiers, llama.cpp MMVQ threshold to the prior-art list; update lit/OCCUPIED.md M4 ("N = 2..32 unoccupied" -> "N = 8/32 occupied by GeneralSparse with CSR-class indices; N = 2, 4, 16 and 1 b/w bitmap gather open") and add a row for N-dependent dispatch.
- Semantic Scholar was rate-limited for the whole session; the venue status of MACKO and EC-SpMV (arXiv only as of this check) should be re-checked before submission.
