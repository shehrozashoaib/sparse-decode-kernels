# Adversarial novelty review of K2 "Comp24" (<= 2-of-4, 1 + 16(1-s) b/w, metadata synthesised in registers for mma.sp)

Reviewer agent: novelty-review-K2, 2026-11-25. Brief: find prior art that sinks ideas/K2_comp24.md, looking where
lit/OCCUPIED.md, lit/PATTERN_GAPS.md, lit/kernels.md and lit/patterns.md did not (patents, hardware papers, library
source code, 2025-26 venues, Blackwell 4:8). Sources: WebSearch (standard + extended), arXiv API, Semantic Scholar
API, Google Patents xhr, Sourcegraph code search, arXiv HTML/PDF full texts where reachable. ACM DL (MP-SpMM,
Jigsaw, InferFast, RELL-STC) returned 403: abstracts via Semantic Scholar only; MP-SpMM's full text was NOT read.

## 1. Every candidate examined (URL, verdict, exact overlapping element)

Verdict key: KILLS = anticipates the claimed delta; PARTIAL = shares a load-bearing element; UNRELATED = checked, no overlap.

### GPU kernels on sparse tensor cores
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 1 | Lu et al., "Accelerating GPU Inference of LLMs with Moderately Unstructured Sparse Weight Matrices", DAC'26 | https://arxiv.org/html/2607.08786 | PARTIAL (closest kernel) | 2:4 "Sparse-TC layer" on wgmma.sp + a compact code (PDD 4-bit deltas, 16-bit base) decoded on chip + CSR residual. Read in full: the 2:4 layer keeps "two non-zero values from every four consecutive weights" and its own Limitations section says "most regions require zero padding while few contain surplus non-zeros"; metadata is the native 2-bit format "without extra decoding". So: stored AT 50% density, metadata stored verbatim, 50-70% only, H100, N = 16/32, decode of the PDD code is per-thread serial (Alg. 1) and targets CUDA-core slot filling, not tensor-core metadata. Does NOT store below 50% and does NOT derive mma metadata from a code. |
| 2 | MP-SpMM, "Bridging the Gap between Unstructured SpMM and Structured Sparse Tensor Cores", SC'25 (Dong et al.) | https://dl.acm.org/doi/10.1145/3712285.3759849 | PARTIAL (abstract only) | "Matching and Padding ... transforms general sparse matrices into structured sparsity", "novel storage format", SpTCs "limited to strict 2:4 or 1:2". By construction every window is padded to 2:4 / 1:2 density; general SpMM (DTC-SpMM, RoDe baselines), no pruning, no LLM, no decode. Full text unread (403): the "novel storage format" could in principle compress padded windows; low probability, but a reviewer may know. |
| 3 | VENOM / Spatha, SC'23 | https://arxiv.org/abs/2310.02065 | PARTIAL | V:N:M: prune M-4 of M columns per V-row block, then 2:4; standard 2-bit metadata stored; >50% only via whole column vectors; large-N SpMM. |
| 4 | Sparse-Marlin, PPoPP'25 | https://arxiv.org/abs/2408.11743 | PARTIAL | Compressed 2:4 + INT4 dequantised in registers into mma.sp m16n8k32 fragments; metadata is a separate pre-computed 2-bit buffer (`const int4* meta` in marlin_24_cuda_kernel.cu); decode regime N <= 32; fixed 50%. |
| 5 | Samoyeds, EuroSys'25 | https://arxiv.org/abs/2503.10725 | PARTIAL | (N,M,V) format + standard 2-bit metadata, mma.sp, MoE; fixed density. |
| 6 | Jigsaw, ICPP'24 | https://dl.acm.org/doi/10.1145/3673038.3673108 | PARTIAL | Column reordering into 2:4 + "reorder-aware storage format"; metadata generated per tile offline; vector sparsity, DLMC. |
| 7 | SlideSparse, 2026 | https://arxiv.org/abs/2603.05232 | UNRELATED | (2N-2):2N via overlapping 2:4 windows on cuSPARSELt; less sparse than 2:4. |
| 8 | SpenseGPT, 2026 | https://arxiv.org/abs/2606.10445 | UNRELATED | 2:4 region + dense region; cuSPARSELt. |
| 9 | PATCH / STOICC, NeurIPS'26 | https://arxiv.org/abs/2509.23410 | UNRELATED | Learned dense-vs-2:4 tiles. |
| 10 | TASD, MLSys'25 | https://arxiv.org/abs/2403.07953 | UNRELATED | Approximates unstructured by a series of 2:4 terms. |
| 11 | DFSS, "Dynamic N:M Fine-grained Structured Sparse Attention", PPoPP'23 | https://arxiv.org/abs/2203.00091 | PARTIAL | **Generates mma.sp metadata at run time in registers** ("put the 4-bit metadata to the correct position of a int16 register with bit shift ... share these int16 registers cross threads with warp shuffle, and concatenate them with bitwise OR") from the dense score matrix, fused into SDDMM. Exactly 2:4 / 1:2, 50%; metadata derived from dense data, not from a compressed index stream. |
| 12 | HieraSparse, 2026 (KV attention) | https://arxiv.org/html/2604.16864 | PARTIAL | Compression kernel "selects the non-zero elements into registers, then generates the 2-bit metadata by checking the position of non-zero elements in each group"; stored as values + 2-bit metadata padded to int16 + block index map; exactly 2:4 inside sparse blocks; L40S. Metadata generated once at compression, from dense data. |
| 13 | SPIDER (stencil on SpTC), 2025 | https://arxiv.org/html/2506.22035v3 | PARTIAL | "Concatenate metadata matrices for multiple MMA instructions" and "specify the active set of eight threads through a sparsity selector": the same selector-0/selector-1 trick K2 uses to build one metadata word per lane per tile. Metadata precomputed offline; exactly 50%. |
| 14 | SparStencil, 2025 | https://arxiv.org/abs/2506.22969 | UNRELATED | Stencil-to-2:4 transform. |
| 15 | GNN N:M graph reordering (SOGRE), PPoPP'25 | https://dl.acm.org/doi/10.1145/3710848.3710881 | UNRELATED | Lossless reordering of graphs into V:N:M for SpTC; pads to the pattern. |
| 16 | STBLLM, ICLR'25 | https://arxiv.org/html/2408.01803 | PARTIAL | "6-bit encoding scheme for each group of 2:4 sparse 1-bit values ... four bits for indexing and two bits for physical value"; per-group code + SpTC kernel; but fixed 2:4 density in the kernel (N:8 mixed ratios only in the accuracy study). A per-group pattern code feeding STC exists. |
| 17 | Realizable N:M / MD-SpMM, 2026 | https://arxiv.org/html/2607.12505v2 | PARTIAL | "decode-friendly packed representation (B_pack) that jointly encodes nonzero values and their positions" per M=8 window, decoded during load into "fixed MMA-compatible dense tiles" (dense mma, not mma.sp); per-layer N:8 at 50/75/87.5%; A100/4090; ViTs. Compressed N:M operand + on-chip decode is there; tensor-core metadata is not. |
| 18 | metalSPARSE, 2026 (Apple GPU) | https://arxiv.org/abs/2611.14545 | PARTIAL | "packed 2:4 format (two fp16 values and four bits of metadata per block)" streamed and "expand[ed] in registers" in a decode GEMV; no sparse tensor cores, fixed 50%. "Compressed 2:4 expanded in registers for decode" is published, on another vendor. |
| 19 | SparseDecoding, 2026 | https://arxiv.org/abs/2610.12327 | PARTIAL | N:M (M <= 32) stored as 32-bit **bitmask words** (the mask IS the index, as in K2's occupancy nibble), fixed-step traversal, CUDA-core SpMV, N = 1; measures cuSPARSELt at 0.85x in decode. |
| 20 | nmSPARSE, MLSys'23 / NM-SpMM, 2025 | https://proceedings.mlsys.org/paper_files/paper/2023/hash/a10deb4d5227a8ea307ea8ff3cb712f4-Abstract-mlsys2023.html | PARTIAL | EW-N:M ("at most N in M") kernels on CUDA cores. |
| 21 | SpInfer, EuroSys'25 | https://www.cse.ust.hk/~weiwa/papers/eurosys25-fall-spinfer.pdf | PARTIAL | Bitmap + popc prefix directly into mma A-fragments from a cp.async-staged compressed tile. K2's value path is this, with mma.sp instead of mma. |
| 22 | InferFast, ICS'26 | https://doi.org/10.1145/3797905.3800530 | PARTIAL | "Compact Dual Position Tensor Core Bitmap Encoding (CDP-TCBE)", "vectorized bitmap decoding", dense tensor cores, 30-90%, A800/H800, 2.01x over dense GEMM at kernel level. A second bitmap-to-tensor-core format with a decode-cost argument; not mma.sp. |
| 23 | Coruscant, MICRO'25 | https://dl.acm.org/doi/10.1145/3725843.3756065 | UNRELATED (kernel) | Column bitmaps, clz-scatter into dense smem, dense mma; proposed bitmap-native STC hardware. |
| 24 | TileSpMM, ICPP'26; Libra 2025; FlashSparse PPoPP'25; Acc-SpMM PPoPP'25; DTC-SpMM ASPLOS'24 | https://dl.acm.org/doi/10.1145/3832810.3832918 , https://arxiv.org/abs/2506.22714 | UNRELATED | Dense-TC general SpMM. |
| 25 | "Is 2:4 Sparsity Still Worth It?", Qin 2026 | https://arxiv.org/abs/2610.28947 | PARTIAL (framing) | Equal-bits accounting (2:4 fp16 = 9 b/w); documents Blackwell sparse FP4 as "a paired 4:8 pattern" verified on sm_120 with cuSPARSELt 0.8.1; vLLM removed Marlin-24 in 2026. No software stores 4:8 below padded density. |
| 26 | SharQ, 2026 | https://arxiv.org/abs/2606.26587 | UNRELATED | Uses hardware 4:8 FP4 at native density on RTX 5090. |
| 27 | Hardware-native joint sparse-quant MoE, 2026 | https://arxiv.org/abs/2610.02241 | UNRELATED (abstract) | SpTC grouped GEMM on B200; pattern not stated. |

### Library / compiler source code (the "obvious to a practitioner" test)
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 28 | PyTorch `torch/sparse/_semi_structured_conversions.py` | https://github.com/pytorch/pytorch/blob/main/torch/sparse/_semi_structured_conversions.py | PARTIAL | Computes the 2-bit indices from the 4 occupancy flags by a **boolean formula** (`bit0 = ~m0 & m1; bit1 = ~m0 & ~m1; bit2 = m0&m1 | ~m0&~m1 | m3; bit3 = ~m0&m1 | ~m1`), with explicit handling of groups having fewer than two nonzeros (all-zero -> 0b1110; "encodings ... limited to (0b0100, 0b1110) in order to produce valid encodings for 1:2 sparsity"). This is K2's "code nibble -> metadata nibble" map, as a host-side dense-tensor conversion. K2's bit-sliced 8-nibble SWAR evaluation of it in-kernel is an implementation detail, not a new map. |
| 29 | TileLang `examples/gemm_sp` / docs | https://tilelang.com/_sources/deeplearning_operators/matmul_sparse.md.txt | PARTIAL | Offline compressor; the 1-nonzero-group "move value to slot, index the empty slot" workaround appears in its compressor (search snippet; doc text itself only says E is "indexing information"). |
| 30 | NVIDIA forum "In mma.sp, what is Ti of metadata?" | https://forums.developer.nvidia.com/t/in-mma-sp-what-is-ti-of-metadata/270976 | UNRELATED | Lane ownership of metadata (m16n8k16 one lane in four, m16n8k32 two in four): K2's verified mapping is public knowledge. |
| 31 | WizardsForgeGames/sparsemma; Marlin-24 kernel; CUTLASS `mma_sparse_sm80.h` (Sourcegraph: 15 repos use `mma.sp.sync.aligned.m16n8k32`) | https://github.com/WizardsForgeGames/sparsemma | UNRELATED | All take precomputed metadata; no public kernel found that popcounts a code stream into metadata (Sourcegraph `__popc mma.sp`: 0 hits). |

### Hardware / architecture papers (software analogue question)
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 32 | Sparse Systolic Tensor Array (VDBB), 2020; S2TA, HPCA'22 | https://arxiv.org/abs/2009.02381 , https://arxiv.org/abs/2107.07983 | PARTIAL | Density-Bound Block: "a block cannot contain more than NNZ non-zeros"; storage = packed nonzeros + "positional index bitmask"; **"any blocks that have less than NNZ non-zero elements will include one or more zeros in the compressed form"** (padded, 8*NNZ + BZ bits); "The proprietary Nvidia A100 GPU implements fixed 2/4 W-DBB". VDBB = per-layer variable bound, still padded. K2 differs by NOT padding under-full blocks. |
| 33 | HighLight (HSS), MICRO'23 | https://arxiv.org/html/2305.12718v2 | PARTIAL (dangerous framing) | Rank pattern "mandates (at most) G elements to be nonzero within a block of H"; hierarchical compression: "each nonzero value carries a CP [offset coordinate] to indicate its position in its block of H0 values", non-empty blocks carry a rank-1 CP, rank-1 skipping distributes "only non-empty Rank1 blocks". K2's mask = HSS with one rank (<= 2:4) executed on stock hardware; HighLight's format lists only nonzeros with coordinates (no padding implied). Hardware simulation only; no GPU. |
| 34 | NVIDIA patent US12608612B2 (Wu, Tsai, Muralidharan, Emer; priority 2021-08-24), "Pruning and accelerating neural networks with hierarchical fine-grained structured sparsity" | https://patents.google.com/patent/US12608612B2/en | PARTIAL | "at most Gl out of Hl elements can be non-empty"; level-1 "bitmask of four bits ... whether each multi-element is empty"; "a processing element, such as a sparse tensor core that supports the 2:4 structured sparsity pattern"; GPU embodiment. Claims cover pruning + processing with disabled units, not a software format on existing GPUs. |
| 35 | NVIDIA patent US11392829B1 (Pool, Venkatesh, Albericio, Choquette, ...; priority 2018-05-02), "Managing data sparsity for neural networks" | https://patents.google.com/patent/US11392829B1/en | PARTIAL | Defines the pattern as "out of every set of M elements of a matrix, at most N of them can have non-zero values"; "the sparsity may be greater than the hardware support for acceleration in some embodiments, which can allow for partial decompression of the sparse matrices before processing"; A operand "with a bit-vector for zero/non-zero information". Claims: processors doing MMA on matrices "constrained by a minimum percentage of zero values". The idea "store sparser than the hardware pattern, decompress partially before the MMA" is written down by NVIDIA in 2018, one sentence, no mechanism. |
| 36 | NVIDIA patent US20200342632A1 / CN111860757B (Frumkin, Pool, Albericio; 2019-04-29), "Efficient matrix format suitable for neural networks" | https://patents.google.com/patent/US20200342632A1/en | PARTIAL | Compressed stream of nonzeros + bitmask; "the bitmask is pre-processed into a function S indicating number of non-zeros"; claim 6: column sums of the shifted bitmask, prefix sum, coordinates; "generates a dense matrix and metadata" from compressed data + mask (claim 8); claim 2: sparsity > 0.5; "may be applied on matrices with 4:8 sparsity". Bitmask -> prefix sums -> metadata at load time is claimed, in a diagonal layout, producing a dense matrix. |
| 37 | VEGETA, HPCA'23 | https://arxiv.org/abs/2302.08687 | PARTIAL | Flexible N:M matrix engine for CPUs where "different rows could have different N values between 0 and 4". |
| 38 | TSTC (ICCAD'23), TB-STC (HPCA'25), RM-STC, Dual-side STC (ISCA'21), Coruscant-STC, RELL-STC (SIGMETRICS'26), Uni-STC (HPCA'26, unverified) | https://arxiv.org/abs/2105.09564 , https://dl.acm.org/doi/abs/10.1145/3805648 | UNRELATED (hardware) | Two-level / bitmap / ELL-based STC extensions; TB-STC has an "adaptive codec ... on-the-fly format conversion" (PDF unreachable, 503). Cite as motivation only. |
| 39 | Intel patents US11977885B2 / US12405787B2 (structured sparsity in systolic arrays), US12287843B2 (bitmask sparse multiply instructions), US20250199812A1 (matrix compress/decompress instructions), US12130885B2 (emulating fine-grained sparsity) | https://patents.google.com/patent/US11977885 | UNRELATED to verified extent | Metadata-driven operand selection in systolic arrays; compress/decompress with bitmasks. US12130885 ("emulating fine-grained sparsity") could not be read (503); title is suggestive, content unverified. |
| 40 | FLOW / FlexCiM (2025), "Motivating next-gen accelerators with flexible N:M activation sparsity" (2025) | https://arxiv.org/abs/2504.14365 , https://arxiv.org/abs/2509.22166 | UNRELATED | Per-layer N:M choice for CIM / future hardware; note FlexCiM's remark that N:8 needs 3-bit indices (K2's 1 b/w code is below that). |

### Pruning-side and misc
| # | Work | URL | Verdict | Overlapping element |
|---|---|---|---|---|
| 41 | Pool & Yu, NeurIPS'21 (Sec. 5) | https://arxiv.org/abs/2104.08378 | PARTIAL | Permutation makes unstructured layers "transparently transformed" into 2:4 (i.e. <= 2 per 4 holds); executed at 2:4 density. |
| 42 | MSP (2503.11164), DLP (2505.23807), LoSA (2502.14816), DominoSearch | https://arxiv.org/abs/2503.11164 | UNRELATED | Per-layer mixed N:M; no per-group variable count. |
| 43 | S^3 Structured Sparsity Specification, 2026 | https://arxiv.org/abs/2604.11315 | UNRELATED | Pattern algebra; no kernel. |
| 44 | "Sparse Computations in Deep Learning Inference" survey, 2025 | https://arxiv.org/abs/2512.02550 | UNRELATED | Survey; counts 2:4 index as 1 bit per original element. |

Not found anywhere (after the above plus arXiv API queries `"sparse tensor core" AND unstructured`, `"4:8" AND sparsity`,
`"variable N:M" OR "flexible N:M" OR ...`, `"N:M" AND "tensor core" AND kernel`, all 2019-2026): a GPU kernel that
(i) stores a <= N:M operand with under-full groups unpadded and (ii) synthesises the mma.sp metadata operand from
that compressed index at run time. Sourcegraph: no public code popcounts into mma.sp metadata. No software for
Blackwell 4:8 FP4 below padded density was found (the pair structure makes the K2 trick directly applicable: code
nibble over 4 pairs, <= 2 pairs set).

## 2. The three most dangerous works and what K2 must claim to stay distinct

**(A) Lu et al., DAC'26 (and MP-SpMM SC'25 as its SpMM twin).** Same thesis sentence ("make sparse tensor cores run
weights that are not 2:4"), same decomposition vocabulary, a compact code decoded on chip, a storage-cost figure, SpInfer
as the baseline. A reviewer who skims will say "DAC'26 did this on H100". Distinct claim K2 must make, in these words:
Lu's Sparse-TC layer is stored AT 2:4 density ("most regions require zero padding", their Sec. 6) with the native 2-bit
metadata stored verbatim, and its code (PDD) is decoded serially per thread to place CUDA-core slot fillers; K2 stores
the <= 2:4 layer BELOW 2:4 density (1 + 16(1-s) b/w: 2.6 b/w at 90% vs 9), has no residual and no slot filling because
the pruner is constrained, and synthesises the mma.sp metadata operand itself from a 1 b/w code with a warp-parallel
prefix. Regime: 70-90% (Lu: 50-70%), N = 1..32 (Lu: 16/32), sm_89 mma.sp (Lu: Hopper wgmma). Against MP-SpMM: their
windows are padded to 2:4/1:2 (9 b/w per covered element) and the targets are SuiteSparse SpMM at N = 32/128; K2 must
show the bytes saved, not just the mechanism. K2 must also cite that Lu's own limitation section names the padding
problem K2 removes.

**(B) The NVIDIA line: patents US11392829B1 (2018), US20200342632A1 (2019), US12608612B2 (2021) + HighLight (MICRO'23)
+ VDBB/S2TA.** Together they contain, in prose: the "at most N of M" definition; "sparsity may be greater than the
hardware support ... partial decompression before processing"; a bitmask pre-processed by prefix sums into coordinates
and "metadata" at load time; a hierarchical pattern where "at most G of H" blocks are non-empty with a per-block bitmask
and a sparse tensor core as the processing element; and the explicit statement that DBB hardware pads under-full
blocks. None is a GPU kernel and none reports numbers on stock hardware, but a reviewer with an architecture background
will say the format is HSS with one rank, and NVIDIA wrote the "store sparser, expand before the MMA" sentence in
2018. Distinct claim: K2 is the first software realisation on unmodified GPUs of a one-rank <= 2:4 pattern stored
without padding, with the metadata operand built on the fly, and the contribution is the measured instruction-budget
result (decode is free at 70-80%, ALU/shared-path bound at 90%) and the bits/weight-vs-speed table, not the format
concept. K2 must cite HighLight and US12608612B2 when it says "deficit groups are free", and must not claim the
"<= N:M" idea or "unpadded storage" as inventions. (Patent exposure is a separate question for the owner, not a
novelty issue; the review notes it exists.)

**(C) SpInfer (EuroSys'25) + PyTorch `_semi_structured_conversions.py` + DFSS (PPoPP'23) + SPIDER.** The value path
(cp.async compressed tile, popc prefix, gather into A-fragments) is SpInfer's; the occupancy-flags -> 2-bit-index
boolean map with the <2-nonzero cases is in PyTorch's converter (host side); runtime metadata construction in
registers with shifts + shuffles is DFSS; the selector trick packing two k32 steps' metadata per lane is SPIDER's.
A kernels reviewer will call K2 "SpInfer's SMBD with mma.sp instead of mma, plus the PyTorch metadata formula
evaluated in-kernel". Distinct claim: the combination (and the fact that it changes the bytes read, 1 + 16(1-s) vs
SpInfer's 1 + 16(1-s) + per-tile headers at the same bits but half the tensor-core issue, and vs Lu's 9 b/w layer)
plus the measured consequence; the bit-sliced SWAR map and PRMT zero-fill are engineering and must be labelled so.
K2 must cite DFSS and PyTorch for "metadata from flags" and SPIDER for the selector packing.

## 3. Overall verdict

The delta is (b): a new combination with a measured gap, not a new mechanism. Every component is published: sparse
tensor cores for non-2:4 weights (SparTA -> VENOM -> MP-SpMM -> Lu), "at most N of M" as the pattern definition
(NVIDIA's own patents, HighLight, VEGETA, nmSPARSE), bitmask-as-index with popcount prefix into fragments (SpInfer,
SparseDecoding), occupancy -> 2-bit metadata boolean map including under-full groups (PyTorch, TileLang), runtime
metadata assembly in registers (DFSS, HieraSparse), selector packing (SPIDER), register expansion of packed 2:4 in
decode GEMV (metalSPARSE, Sparse-Marlin), unpadded hierarchical storage with per-block non-empty bits (HighLight,
US12608612B2), and the one-sentence idea of storing sparser than the hardware pattern and partially decompressing
before the MMA (US11392829B1). What no paper or code does is put them together so that a <= 2:4 operand is stored at
1 + 16(1-s) b/w and fed to mma.sp with the metadata operand computed from the 1 b/w code, and measure it in the decode
regime on LLM weights against the format roofline; the measured gap (1.3-1.6x over the best Flash-LLM-style baseline
at 70-90%, 2.6 vs 9 b/w at 90%, decode within 3-13% of the byte roofline, cuSPARSELt beaten at 2:4) is real and is
the paper. If the paper's claim sentence is "sparse tensor cores for high-sparsity LLM decode" it will be rejected as
re-implementation (c) of Lu/MP-SpMM; if it is "the 2:4 hardware is used as a 1 b/w-indexed sparse format whose padding
is removed, with the decode cost measured against the DRAM-byte budget", it is defensible as (b). It is not (a).

## 4. What K2 may NOT claim
1. First use of sparse tensor cores for unstructured / >50% sparse weights (SparTA'22, VENOM'23, Jigsaw'24, MP-SpMM'25, Lu'26).
2. Invention of the "at most N of M" / variable-count-per-group mask family (NVIDIA US11392829B1 defines N:M as "at most N"; HighLight HSS; VEGETA rows with N in 0..4; nmSPARSE EW-N:M; Pool & Yu Sec. 5 produce such masks).
3. The idea of storing an N:M operand sparser than the hardware pattern and expanding before the MMA (US11392829B1, one sentence; HighLight's CP format; NVIDIA US20200342632A1 bitmask -> prefix sums -> metadata at load time).
4. Bitmap + popcount prefix placing values into mma A-fragments from a cp.async-staged compressed tile (SpInfer SMBD; UnionSparse; RSH-SpMM; InferFast).
5. The occupancy-nibble -> 2-bit-index map, including the handling of 0- and 1-nonzero groups by pointing the empty slot at a zero (PyTorch `_semi_structured_conversions.py`, TileLang compressor); K2 may claim only its bit-sliced in-kernel evaluation, as engineering.
6. Runtime construction of mma.sp metadata in registers with shifts/shuffles (DFSS'23; HieraSparse'26).
7. Packing two MMAs' metadata per lane and selecting with the sparsity selector (SPIDER'25).
8. Streaming a compressed 2:4 operand and expanding it in registers for decode (Sparse-Marlin on NVIDIA; metalSPARSE on Apple).
9. First sub-9 b/w format for 2:4-structured data (Sparse-Marlin 3.125 b/w with INT4; STBLLM 6-bit codes per group).
10. Fixed-step / branch-free traversal from a mask with bounded popcount (SparseDecoding'26; nmSPARSE balance).
11. Any pruning-quality result for the <= 2:4 mask at 70-90% (weights agent's measurement; the mask family's accuracy is partly known from nmSPARSE/SR-STE, and HighLight/VDBB report CNN accuracy for at-most patterns).
12. "First decode-regime (N <= 32) sparse-tensor-core kernel" (Sparse-Marlin; SparseDecoding measured cuSPARSELt at decode).
13. Novelty of split-K / many-block grids, cp.async double buffering, 64x128 tiles (M6/M7 in OCCUPIED.md).
14. That Blackwell 4:8 is covered: no 4:8 software was found, but K2 has not built or measured it; it may be stated as a direct extension (code nibble over pairs), nothing more.
15. Freedom from NVIDIA patent claims (US11392829B1 claim 1 reads on MMA over matrices "constrained by a minimum percentage of zero values"); not a novelty matter, but the paper should not imply the format is unencumbered.

## Open items for the owner
- Read MP-SpMM's full text (SC'25, ACM DL) to confirm its "novel storage format" pads every window; the abstract implies it but the kernel section was not reachable.
- Read Lu et al. Fig. 3 (storage cost at 50%) to quote their bytes against K2's at the same sparsity.
- TB-STC (HPCA'25) "adaptive codec, on-the-fly format conversion" and Intel US12130885B2 "Emulating fine-grained sparsity" were unreachable (503); both titles suggest bitmask -> N:M conversion in hardware; check before submission.
