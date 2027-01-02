# Research journal (append-only; newest at the bottom)

Protocol: every agent appends `## [YYYY-MM-DD HH:MM] <agent-name>: <title>` followed by what was done,
the numbers that matter, file paths, and open questions. Negative results are written up with the same
care as positive ones. Never edit or delete earlier entries. Use `date '+%Y-%m-%d %H:%M'`.

## [2026-11-24] orchestrator: program started
Measured bottleneck map (profile/results/bottleneck_table.md) shows: dense -> DRAM; Flash-LLM Tiled-CSL
-> DRAM at 50-70%, instruction-issue bound at 90% (24.5M instructions, constant in sparsity); bitmap ->
occupancy (2 blocks/SM); cuSPARSELt 2:4 -> parallelism (grid 32 on 128 SMs) + tensor pipe. Wave 1 agents
launched: lit-kernels, lit-patterns, baselines, weights, harness, design-space.

## [2026-11-24 22:51] harness: common benchmark harness built and validated
Built `harness/` (bench.cu + plugin.h + Makefile + sweep.py + sass_count.sh + README.md) and the first
plugins: cublas_dense, flashllm_dense / flashllm_tiledcsl / flashllm_tiledcsl_reorder / flashllm_bitmap
(#include of ../flash_llm/kernels.cuh, not a copy), cusparse_csr, cusparselt_24 (cuSPARSELt 0.7.1 from the
py312 torch package; links only with the system g++/ld, conda's toolchain lacks log2f@GLIBC_2.27).
Plugin = one `Kernel` subclass in kernels/<name>/plugin.cu (template in kernels/_template), found by Makefile
glob. Protocol: cuBLAS-fp32 reference, pass if max|err| < 1e-2 max|y|; replicas >= 300 MB in one CUDA graph,
5 warm-ups, 20 timed passes, median/p10/p90; --flush alternative; nvidia-smi SM clock per row.

Validation (results/harness_validation.csv; synthetic iid 4096x11008, N=8, us): cuBLAS 98.8 (predictions.md
99), ours dense 101.1 (100), Tiled-CSL 98.7 / 59.9 / 29.6 at 50/70/90% (97/59/27), bitmap 61.6 / 52.2 / 47.3
(59/49/44), cuSPARSELt 2:4 72.3 (73, alg 3 split-K 4). All within 10%; the +4..9% on the non-DRAM-bound
cells (90% Tiled-CSL, bitmap) is ~1 us of output memset now inside the timed region (HARNESS_SKIP_ZERO=1:
28.6 / 46.5 us) plus the SM clock: nvidia-smi reported 2535 MHz throughout vs ~2.7 GHz assumed in
predictions.md; DRAM-bound cells are unaffected. cuSPARSE CSR SpMM: 146 us at N=1 (SpMV path, 926 GB/s of
a 24 bit/w format) but 236-883 us at N=8..32 (best of its four CSR algorithms = ALG3); at 90% it is 33 us
at N=1. All kernels pass correctness at every N (cuSPARSELt max_rel 2.8e-4 from its fp16 output).
Flush mode vs replicas on cuBLAS: 100.4 vs 98.8 us (1.5%), N=32 111 vs 111. First flush version used
__ldcs loads and left L2 partly warm (bitmap 49 vs 62 us); fixed with plain loads (now 64.6 vs 61.6).
Flush mode costs ~2-3 us fixed per launch and quantises at ~1 us, so replicas are the default.
Open: real-weight manifest schema (sweep.py load_manifest guesses one; adjust when weights/ lands);
the 2535 MHz clock should be checked by the owner (power/thermal cap or another process?).

## [2026-11-24 22:56] lit-patterns: literature map of hardware-aware sparsity patterns (2017-2026)
Done: lit/patterns.md (about 60 works; 45+ verified from PDF/abstract, rest marked P/U), lit/PATTERN_GAPS.md
(20 occupied constraints x accuracy/kernel/who; 7 gaps with confidence), 80 lines appended to lit/LIT_INDEX.md.
PDF text dumps kept in tmp/lit_pdfs/ (pdftotext) for later citation checks.
Numbers that matter:
- 2:4 vs unstructured 50% on LLaMA-7B costs +3.8..+4.3 WikiText2 PPL one-shot (SparseGPT 11.00/Wanda 11.53 vs
  7.22/7.26); 4:8 costs +1.3; the balance constraint itself (N:M with M=32) is free at <=75% on BERT (nmSPARSE
  Table 2/3) and costs ~4 F1 at 90%. No LLaMA/OPT numbers exist for <=N-of-M masks above 50%.
- cuSPARSELt 2:4 at decode is 0.85-0.87x of dense (SparseDecoding Fig.1b, A100); bitmask N:M SpMV on CUDA
  cores gets 1.34-1.48x; Sparse-MARLIN (2:4+INT4) 2.8-3.9x TPOT on A6000. Equal-bits framing (Qin 2026): a
  pattern must be compared at equal bits/weight including metadata.
- >50% on mma.sp today requires either column-vector pre-pruning (VENOM/HiNM/Jigsaw) or padding/decomposition
  (SparTA, TASD, MP-SpMM SC'25, Lu et al. DAC'26 slot filling) or new hardware (Coruscant MICRO'25).
Gaps (details in PATTERN_GAPS.md): (G1) at-most-2-of-4 element-wise mask at 60-90% with compressed underfull
groups decoded to mma.sp metadata, co-designed with Wanda: no kernel found; closest Pool&Yu'21 Sec.5 (keeps 2:4
density), MP-SpMM (general SpMM, padding), nmSPARSE/SparseDecoding (CUDA cores). (G2) per-tile nnz cap for
bitmap/Tiled-CSL tensor-core kernels on LLMs: none; closest Balanced Sparsity'19, Uniform Sparsity MLSys'23,
nmSPARSE M=32, UnionSparse'26 (post-hoc reorder). (G3) index-entropy-aware pruning: none.
Open questions / caveats: Coruscant (MICRO'25) and Castro PACT'22 full texts not retrieved (ACM 403) -> numbers
partially verified; Cannistraci 1:4 preprint unverified; Jigsaw numbers not retrieved. Semantic Scholar API
rate-limited during this run. The weights/ agent should produce Wanda masks under G1/G2 constraints so the
accuracy cost can be measured before any kernel is written (PLAN rule 2).

## [2026-11-24 22:57] lit-kernels: kernel literature map written (lit/kernels.md, lit/OCCUPIED.md, lit/LIT_INDEX.md)
Covered ~70 works (2019-2026) with primary-source checks: 45 PDFs read via pdftotext (copies in tmp/lit_pdfs/),
GitHub repos checked via the API (SpInfer, Flash-LLM, Coruscant, Sparse-Marlin source/README read), arXiv API and
venue pages for the rest. Items whose full text was not reachable (ACM-only: Coruscant paper, InferFast ICS'26,
Jigsaw ICPP'24, MP-SpMM SC'25) are marked unverified in all three files.
Key facts: Flash-LLM is VLDB'24 (PVLDB 17) not SC'23; Tiled-CSL = 32 bits/nnz (no compression at 50%).
SpInfer = 16(1-s)+1 bits/w; its SMBD cp.asyncs the COMPRESSED 8x8-bitmap tile into smem and each lane uses
popc + masked-popc to load its two fp16 directly into the mma A-fragment registers (no dense smem tile).
Coruscant (MICRO'25, source read) = Flash-LLM structure with 64x1 column bitmaps and a clz-loop scatter into a
zeroed smem tile. Lu et al. DAC'26 = 2:4 layer on Hopper wgmma.sp + 4-bit-delta "slot filling" on CUDA cores +
CSR residual; 1.64x over SpInfer at N=16/32 on H100. Three 2026 decode (N=1) papers (SPDP VLDB'26, Celty ICCAD'26,
SparseDecoding) go back to CUDA-core SpMV with bitmaps/RLC and beat SpInfer at N=1.
Occupied (see OCCUPIED.md M1-M20): smem dense-tile reconstruction; bitmap->popc->fragment registers;
2:4 decomposition of unstructured (SparTA/Lu/MP-SpMM/Jigsaw); gather SpMV at N=1; split-K; cp.async of
compressed stream; bitmap formats of every granularity; 2:4+4bit; delta/RLC indices; per-tile hybrid routing.
Gaps I can substantiate: (G1) register-only bitmap decode without smem staging and with shfl redistribution;
(G2) any TC path at N<=4 (SpInfer/Coruscant start at N=8); (G3) unstructured gather on CUDA cores for N=2..32 with
a measured crossover vs TC decode; (G4) FlashSparse-style weight-on-n=8-side formulation for decode (N<=16 on the
m side); (G5) residual-free 2:4 cover of unstructured weights via per-tile column permutation applied as a gather
on x, on sm_89 mma.sp (closest: Jigsaw, MP-SpMM, Lu); (G6) instruction-roofline-driven format design (no GPU
paper does this; the 1.2 warp-instr/byte budget measured here is new); (G7) W4A16 unstructured on fp16 TCs
(UnionSparse is W4A4 on Orin) - outside PLAN scope.
Open questions: InferFast (ICS'26) numbers and exact VBD mechanism unknown (ACM paywall); Jigsaw's batch regime
unknown; whether Lu et al.'s slot-filling idea has an Ampere/Ada port (their code targets Hopper wgmma).
Files: lit/kernels.md (320 lines), lit/OCCUPIED.md, lit/LIT_INDEX.md. No GPU work done.

## [2026-11-24 22:59] design-space: decode budgets, 13 mechanisms, ranking, 4 candidate kernels
Files: ideas/BUDGETS.md, ideas/MECHANISMS.md, ideas/RANKING.md, ideas/budgets.py (budget tables),
ideas/model_candidates.py (static per-mechanism bounds + Level-3 tile programs for 4 candidates, imports
profile/sparse_model.py unmodified; ~3 min to run). No GPU work. No novelty check (lit agent's job).
Budgets (per 64x64 tile at 957 GB/s, bitmap format): 50%: 4612 B, T=1376 SM-cycles, 5502 issue / 2751
int / 172 HMMA / 1527 L1 wf; 70%: 2974 B, T=887, 3548 / 1774 / 111 / 984; 90%: 1335 B, T=398, 1593 / 796 /
50 / 442. Rooflines 53.1 / 34.2 / 15.4 us (practical 56.4 / 36.4 / 16.3) vs measured best 65 / 57 / 33.
Little's law: 1636 B in flight per SM (unloaded) = 3.2 warp-level cp.async; never the real constraint,
the duty cycle of load issue vs decode is (BUDGETS §4).
Findings: (1) index coding (Rice/entropy) saves 0% at 50-70% and <= 16% at 90%: values dominate.
(2) Dense expansion + mma is tensor-bound at N=32 and 90% (64 HMMA = 512 SM-cycles > 398): mma.sp is
mandatory there. (3) The int pipe (0.60 int-instr/byte), not raw issue, binds register decode: bitmap ->
fragment expansion is 1.2x over at 90%. (4) Gather SpMM on CUDA cores with x register-resident (SHFL) is
the only mechanism 3x under every budget at 90%, N <= 8; x in smem is L1-wavefront-bound (9.6 wf per random
LDS.128). (5) Compressed 2:4 (<= 2 of 4, bitmap-sized codes = mma.sp metadata, values packed) keeps the
bitmap byte count and is DRAM-bound at every N in both estimates. (6) fp16 sparsity cannot beat dense int4
(25 us) below 78% sparsity; bitmap + int4 values gives 19 / 14.5 / 9.8 us rooflines.
Level-3 predictions (N=8, 50/70/90): K1 RowGather (M2-SHFL+M11+M12) 50.7 / 33.7 / 16.8 us; K2 Comp24-RegMMA
(M3+M6) 52.3 / 35.1 / 17.8 (N=32: 52.6 / 35.3 / 20.6); K3 BitFrag (M1+M6, 8 blk/SM) 50.6 / 35.0 / 19.5;
K4 RowGather-int4 21.5 / 14.8 / 8.6. K0 "2:4 done right" 57.8 vs cuSPARSELt 87. Expect measured ~1.06x
(model streams at the full 957).
Open questions for the owner / other agents: POPC/FLO pipe (ALU 2-cycle or XU 8-cycle?) and SHFL
throughput -> add to pipes.cu; mma.sp m16n8k32 fragment/metadata lane mapping (PTX ISA) before K2;
accuracy of <= 2-of-4 pruning at 80-90% and of n:64 row-tile balance (weights agent); real-mask tile-density
spread (decides whether the hybrid M5 matters).

## [2026-11-24 23:09] baselines: official Flash-LLM, SpInfer, Sputnik, cuSPARSE, cuSPARSELt built for sm_89 and measured cold-L2
What: cloned and built the official repos under baselines/ (flash_llm/flash-LLM @1d2828a, spinfer/SpInfer @2410ef7,
sputnik/sputnik @bbf5840), each with build.sh / run.sh / NOTES.md, and wrote cold-L2 drivers (harness only, calling the
repos' own reformatting tools and kernels) under baselines/<name>/bench_*.cu with a shared baselines/common/bench_common.h
(random matrix with exactly sp% zeros, >= 300 MB of weight replicas rotated, 5 warm-ups + 50 timed launches, median/p10/p90,
NVML SM clock mid-loop, cuBLAS fp32-acc reference). cuSPARSE CSR (ALG default/1/2/3 + SpMV) and cuSPARSELt/CUTLASS 2:4
(torch, adapted from profile/profile_24.py) are ours as harnesses. Grid: M x K in {4096x4096, 11008x4096, 4096x11008,
16384x4096, 4096x16384}, sparsity {50..90}%, N {1,2,4,8,16,32} where supported. Results: baselines/results/baselines.csv
(1800 rows), readable tables and the ours-vs-official comparison in baselines/BASELINES.md.
Patches to third-party code: none to any source file. Flash-LLM/SpInfer: SMS=89 + CUDA 12.4 path on the make command line
(/usr/local/cuda is 11.7 here). Sputnik: cmake/Dependencies.cmake links shared cudart/cublas/cusparse instead of the
*_static archives that this toolkit lacks; glog from anaconda; system binutils forced (-B/usr/bin).
Key numbers (4096x11008, N=8, us; cuBLAS dense 100.6): Flash-LLM official 106.1(wrong)/63.5/26.6 at 50/70/90%; SpInfer
61.4/43.9/33.7; Sputnik fp16 150.5/91.1/33.8; cuSPARSE ALG3 227/138/57; cuSPARSELt 2:4 (searched alg) 78.0.
Findings worth remembering:
- Official Flash-LLM returns WRONG results at 50% sparsity on every shape (the 256x64 tile holds at most 8192 nonzeros in
  registers = exactly 50% density; random 50% overflows half the tiles; max_rel_err 0.3-0.6). Rows are timed and flagged
  INCORRECT_RESULT. It also does not support N = 1, 2, 4 (neither does SpInfer). Invalid Split_K values (padding >= tiles
  per batch, e.g. K=4096 with Split_K=12) give garbage (Flash-LLM) or an illegal memory access (SpInfer); filtered.
- The official benchmarks (spmm_test.cu in both repos) time 10000 back-to-back launches on one buffer set = warm L2 at
  these sizes, with A = all-ones; not used.
- Our Flash-LLM re-implementation (flash_llm/flash_bench, Tiled-CSL, BLOCKS_PER_SM=4) vs official at its best Split_K,
  60 correct points: ours/official median 0.93 (min 0.75 at 4096x4096/80%, max 1.20 at 4096x16384/90% N=16). Ours is
  faster at <= 80% on every shape and 0-20% slower at 90% for the 90-134 MB shapes. The official kernel is therefore not a
  faster target than what we had measured; the bottleneck map stands. Official = SpInfer-bundled copy within 1 us.
- SpInfer is the real bar at 50-80% (its TCA-BME format is 5.85 bits/weight at 70% vs 9.61 for Tiled-CSL) but it flattens
  at 90% (33.7 us = 444 GB/s of format) where Flash-LLM (26.6 us) passes it: SpInfer becomes issue-bound, as our bitmap
  kernel does (our bitmap 49/44 us at 70/90%).
- cuSPARSE: fresh descriptors are needed per algorithm (state cached in descriptors otherwise gave wrong N=1 results);
  ALG_DEFAULT/ALG1 are 100-300x slower than dense for N >= 2 (fp16 atomics); only ALG3 is usable and it scales ~linearly
  with N. cuSPARSELt 2:4: 1.3x over dense at N in {8,16,32} with the searched algorithm; torch's default alg id is 1.5x
  slower; CUTLASS 2:4 slower than dense.
Open: N = 1..4 baselines exist only for cuBLAS, Sputnik (N>=2 fp16, fp32 at N=1), cuSPARSE and ours; a fair decode-batch
comparison against Flash-LLM/SpInfer at N < 8 would have to pad N to 8 (their N=8 path costs the same as N=16).

## [2026-11-25 16:14] microbench: the four unmeasured RTX 4090 constants (issue costs, loaded latency, smem, cp.async)
Files: microbench/{issue,loaded_latency,smem,cpasync}.cu, sass_loop.py (loop-body opcode histogram from
cuobjdump), run_with_clock.sh, RESULTS.md, logs/; prev/ holds the earlier pipes/latency2/bandwidth sources.
Method: 1 block/SM, 4-16 warps, 128-way unrolled inline PTX verified in SASS, clock64 median over SMs; SM
clock 2535 MHz (nvidia-smi; clock64/elapsed agree). GPU lock held < 1 min per binary (4 runs).
Issue cost (cycles per warp-instr per scheduler, throughput / latency): POPC, FLO, BREV = 8 / 17 (XU, not
ALU); PRMT, LOP3, IMAD, IADD3, SHF = 2 / 4; SHFL.IDX, SHFL.BFLY = 8 / 27 (= 0.5 shuffles per SM-cycle);
HFMA2 2 / 4; FFMA 1 / 4; FADD 1; fp16->fp32 cvt = HADD2.F32 at 2 (one fp32 per lane per instr; half2 unpack
= 2 of them); F2FP pack <= 4; HMMA.16816 f32-acc 32, f16-acc 16; HMMA.SP.16832 (mma.sp m16n8k32) f32-acc 32,
f16-acc 16 -> sparse tensor core = 2x K at equal issue cost, GeForce half rate applies to f32 accumulation
only, dense and sparse alike. ptxas inserts a NOP between back-to-back dependent HMMAs.
Loaded DRAM latency (256 MB chase, disjoint segments, concurrent streaming kernel): 242 ns / 614 cyc unloaded;
+4% @25%, +8% @50%, +25% @83%, 1.7x @96%, 2.2x (529 ns, 1341 cyc) @99% of 957 GB/s; past the knee it is
queueing: in-flight bytes / BW (8 KB/SM -> 1.0 us, 16 KB -> 2.0 us, 32 KB -> 2.4 us).
Shared memory (SM cycles per warp-instr): LDS.32 2.0 (64 B/cyc), LDS.64 2.0 (128 B/cyc), LDS.128 4.0
(128 B/cyc); 2-way: 2.0 / 4.0 / 8.0; random 4 KB: 3.5 / 6.0 / 10.2; STS same (STS.128 cf 4.6). MIO floor:
every shared/shuffle warp-instr >= 2 SM-cycles. Peak smem 128 B/cycle/SM.
cp.async (1 block/SM, 300 MB rotating): 956 GB/s reached with 4 warps at D=3 x 16 B/thread (6 KB/SM in
flight); 4 KB -> 914-940, 2 KB -> 804 GB/s; batch (issue stage, wait all) = pipelined at equal depth.
Budget changes (BUDGETS.md top note, RESULTS.md last section): popc-based bitmap decode = 64% of the 90% T
on POPC alone (K3 -> pessimistic ~25 us branch; replace per-nonzero POPC by PRMT/LOP3/table or amortise);
K1 SHFL fraction doubles (N=32 shuffle-bound at 70-90%, N<=8 still < 0.4); shared traffic budget 38 B per
DRAM byte at 64/128-bit, 19 B at 32-bit (not 42); depth rule = keep 4-6 KB/SM in flight (3-4.5 tiles at
90% bitmap, 1 block/SM); mma.sp halves the tensor cost of dense-expansion mechanisms at N=32, 90%.
Caveats: unloaded latency 242 ns here vs 219 ns in the Nov-16 run (method/memory-clock state); nvidia-smi
at 100 ms could not sample the three sub-second runs (clock from clock64/elapsed instead); SHFL and LDS
measured with 1 block/SM so "per SMSP 8" and "per SM 0.5/cycle" are indistinguishable (both fit).
Open: F2FP exact cost (bounded <= 4); LDG issue floor (probably the same 2-cycle MIO floor; not measured);
ldmatrix cost; whether the MIO floor is shared between LDS and SHFL when mixed (relevant to K1/K2).

## [2026-11-25 16:40] K1-rowgather: K1 implemented, correct on every pattern, first timings (kernels/K1_rowgather/)
Idea doc ideas/K1_rowgather.md (prior art: Sputnik, SparseDecoding, SPDP, Celty, nmSPARSE; deltas stated). Plugin
kernels/K1_rowgather/plugin.cu: gather SpMM on CUDA cores, lane = weight row, warp = (32 rows, split-K slice),
cp.async chunk stream (row bitmaps + packed fp16 values, 1 + 16(1-s) + ~0.05 b/w) into a per-warp smem ring,
x k-tile register-resident as fp16x2 token pairs fetched by SHFL, FLO bit-walk, fp32 FFMA, atomics epilogue; no
__syncthreads. Variants: _xf32 (fp32 shuffles), _xsmem (x k-major in smem, LDS.128). Harness additions
(additive): bench.cu `--pattern tile` (exact n per 32-column segment = M11 balance), sweep.py reads the
weights/manifest.json schema (+ --layers/--methods filters).
Correct: 9 (iid/row/tile x 50/70/90) x N = 1..32 x 3 variants, max_rel 2-5e-7 (fp32-exact).
First timings 4096x11008 iid, us (v2 = 64-col tiles): N=1: 65.5 / 42.1 / 21.4 at 50/70/90 (harness bests:
bitmap 61.7 / 52.3 / 47.4, Tiled-CSL 98.3 / 59.9 / 29.6, cuBLAS 97.8); N=8: 80.0 / 46.9 / 23.5 (v1 32-col
tiles: 75.9 / 55.1 / 30.9; SpInfer official 61.4 / 43.9 / 33.7); N=32: 222 / 103 / 54 (bitmap 64 / 57 / 54).
Key finding (with microbench/RESULTS.md constants): the kernel is MIO-bound, not issue-bound, from N = 8:
per nonzero-step the x fetch costs N/2 SHFL x 2 SM-cycles (+3.5 for the value LDS.U16) against a MIO budget
of ~20 SM-cycles per step (bytes per step / 2.96 B per cycle) at every sparsity; N = 16 is at the limit,
N = 32 is 2x over by construction (32 lanes x 64 B of x per step through a 128 B/cycle pipe), so the
crossover to tensor-core decode is N = 16. fp32 shuffles (RANKING's assumption) are 2x worse (75.6 vs 66.4
us at N = 8, 50%); x in smem via LDS.128 is slightly better than shuffles at N = 8 (24.6 vs 27.4 at 90%, v1).
The 50% regression of v2 at N >= 4 is wave quantisation (2480-B stages -> 6 blocks/SM -> 1.33 waves); per-layer
D/S selection is the next step. Imbalance (pack statistics): iid/row masks use 73 / 63 / 45% of the lanes
at 50 / 70 / 90%, tile-balanced 79 / 71 / 56% per 32-column pass. Open: N = 1 is at 780 / 780 / 700 GB/s
(13 / 13 / 22% off the practical roofline): config sweep (S, warps, D) running; memset + ramp cost at 21 us.

## [2026-11-25 16:47] weights: real pruned weights for 3 models + pattern-constraint perplexity table
Done. Exports in weights/ (35 GB): per-model dirs opt-1.3b (2048x2048/8192x2048/2048x8192), opt-6.7b (4096x4096/16384x4096/
4096x16384), llama2-7b-nm50 (4096x4096/11008x4096/4096x11008; base = neuralmagic/Llama-2-7b-pruned50-retrained, ungated),
llama2-7b-nm70 (same shapes; base = ...pruned70-retrained). Blocks 0/16/31 (0/12/23 for opt-1.3b), all linears. Formats as
specified (fp16 dense row-major, uint8 masks, per-model manifest.json with row/col/tile64/tile16/group4/strip32 stats);
weights/manifest.json and manifest_all.json in the shape harness/sweep.py load_manifest() reads (see harness/README.md).
Methods: wanda (128x2048 wikitext-2 train, seed 0, DENSE upstream activations, per-row), wanda_le2of4, wanda_tilebal,
wanda_le2of4_tilebal, wanda_2of4, magnitude_2of4 (all layers), magnitude_layer/magnitude_row (q_proj + fc1/gate_proj of the
middle block), sparsegpt_retrained (the NM checkpoints' own masks = weight != 0; 50% in nm50, 70% in nm70). Rule 4 kept:
no SparseGPT implemented; the NM masks are downloaded artefacts. verify_export.py: 874 masks, 0 errors.
Scripts: weights/scripts/{download.sh, fetch_sparse_ckpt.py (HTTP-range fetch of 3 blocks, 1.2 GB instead of 13.5),
wanda_prune.py (calib on GPU, export on CPU), ppl_eval.py, run_ppl_sweep.sh, maskstats.py, build_stats.py, build_ppl.py,
build_manifest.py, verify_export.py}. Qwen2.5-7B is downloaded (HF cache) but not processed: same two commands would do it.

Key mask statistics (weights/STATS.md):
- Wanda's group-of-4 histogram is indistinguishable from random placement along k: 31.5-31.8% of 4-groups have >2 nonzeros at
  50% (binomial: 31.25%), 18.5% at 60%, 9% at 70%, 3.3% at 80%, 0.7% at 90%. NM SparseGPT masks: 32.2% at 50%, 9.4% at 70%.
  So a '<=2 per 4' constraint is only cheap in mask terms at >=80%; at 50% it displaces 19-20% of Wanda's kept weights,
  8-9% at 70%, 1.5-2% at 90%.
- Row-nnz CV: 0 for Wanda (per-row), 0.13 (50%) / 0.19 (70%) for the NM SparseGPT masks (up to 0.50 in layer-0 q_proj!),
  0.06-0.29 for tile-balanced Wanda (the price of equal tiles is unequal rows).
- Tile64-nnz CV for Wanda grows 0.08 -> 0.28 from 50% to 90% (OPT-6.7B); all-zero 64x64 tiles are essentially absent
  (0.6% at 90% OPT-6.7B, 0.1% LLaMA); all-zero 1x32 strips: 8.5% at 90% (OPT), 0.1-0.6% at 70%.
- OPT out_proj / v_proj tiles are the irregular ones (tile CV 0.3-0.6 at 50%); fc1/gate/up are near-uniform (0.03).

Whole-model perplexity (weights/PPL.md; wikitext-2 test, 2048-token windows, fp16; dense 14.62 / 10.86 / 5.84(nm50 base)):
  opt-6.7b   50%: wanda 12.39 | le2of4 15.82 | tilebal 13.80 | both 15.82 ; 2:4-magnitude 263
             60%: 15.00 | 18.74 | 29.89 | 19.44 ;  70%: 285 | 375 | 353 | 214 (model broken beyond 60%)
  llama2-7b-nm50 60%: 6.40 | 7.44 | 6.36 | 7.33 ; 70%: 10.23 | 12.37 | 12.27 | 12.57 ; 80%: 140 | 151 | 184 | 209
  opt-1.3b   50%: 19.09 | 26.78 | 21.41 | 26.78 ; 60%: 25.55 | 33.26 | 37.46 | 35.54 ; 70%: 68 | 96 | 182 | 172
Reading: le2of4 costs +16-28% ppl at 50-60% (at 50% it IS Wanda-2:4), +20% at 70% on LLaMA; tile balancing is free on
LLaMA at 60% but expensive on OPT (its Wanda masks concentrate on outlier input channels, which equal-nnz tiles forbid);
both constraints together are no worse than le2of4 alone. Above 70% all masks (unconstrained included) destroy the models
without retraining, so the constraint cost there is not meaningful. Wanda-50% numbers are ~0.4-0.7 ppl worse than the Wanda
paper (C4 calibration, sequential pruning) - consistent protocol across methods is what matters here.
Open: (1) sequential (pruned-upstream) calibration and C4 would tighten absolute numbers; (2) Qwen2.5-7B as a 4th model;
(3) retraining is out of scope, so the 70-90% ppl rows only say 'one-shot is dead there', as in the literature.

## [2026-11-25 17:00] K2-comp24: K0 "2:4 done right" and K2 "compressed <= 2-of-4 on mma.sp" built, validated, tuned
Files: ideas/K2_comp24.md (constraint, format, decode, prior art, predictions, status), kernels/_common/sp_common.cuh
(mma.sp.m16n8k32 wrappers, verified lane mapping), kernels/K0_sp24/plugin.cu, kernels/K2_comp24/plugin.cu +
NOTES.md (all variants with numbers), tmp/k2/{test_mmasp.cu (lane-mapping unit test), dbg_plugin.cu (tiny-shape
driver), loopcount.sh (loop-body SASS histogram)}, harness: `--pattern le2of4` added to bench.cu (README updated),
profile_queue/QUEUE.md: 3 ncu commands. Results: results/K2_dev_20261125.csv (development sweep), results/K2_20261125*
(real-mask sweep, running at the time of writing; separate entry when done).
Lane mapping (PTX ISA figs 123-125, read off the images; unit test 16/16): A regs = {row g cols 4t.., row g+8 cols 4t..,
row g cols 16+4t.., row g+8 cols 16+4t..}; metadata lane 4g+2i+h (selector i) = cols 16h..16h+15 of rows g (bits 15:0)
and g+8 (31:16); plain mma.sp accepts unsorted index pairs (a 1-nonzero group at column 3 encodes (3,2) with a 0 in
slot 1); both selectors work, so a 64-wide tile uses selector 0 for step 0 and 1 for step 1 and every lane builds
exactly one metadata word per 64 columns.
K0 (standard 2:4, 9 b/w, values + metadata pre-arranged in fragment order, 3-stage cp.async, grid 512): 55.4 us at
N = 1..32 on 4096 x 11008 = 915 GB/s of the stored format, 1.30x over cuSPARSELt (72.3 in the harness; 78.0 best alg
in BASELINES.md), below the 57.8 us Level-3 prediction (the model streams at 957 GB/s; K0 reaches 915).
K2 (codes 1 b/w + packed fp16 + 16 B/tile descriptors): correct at N = 1..32 and 50-95% (synthetic le2of4 and real
wanda_le2of4 masks), max_rel ~1e-6. 4096 x 11008, N = 8: 56.8 (2:4) / 42.0 (60%) / 35.4 (70%) / 27.3 (80%) / 18.4 (90%)
us; N = 32: 57.6 / 43.2 / 36.8 / 29.2 / 21.2. Against the format roofline @957 / @900 GB/s: 70% 34.2 / 36.4 ->
on the practical roofline; 80% 24.8 / 26.4 -> +3%; 90% 15.4 / 16.3 -> +13% at N = 8, +30% at N = 32. Against the
best baseline at N = 8: 90% Tiled-CSL 29.5 (official Flash-LLM 26.6, SpInfer 33.7) -> 1.45-1.6x; 80% Tiled-CSL
39.8 -> 1.46x; 70% SpInfer 43.9 / bitmap 51.3 -> 1.24-1.45x; 2:4 K0 55.4 (K2's decode costs 2.5% at 2:4 density).
Level-3 predictions (RANKING.md) 52.3 / 35.1 / 17.8 (N = 8), 52.6 / 35.3 / 20.6 (N = 32): 70% within 1%; 90% within
3% after the x1.06 DRAM-efficiency factor; the 50% prediction assumed the bitmap byte count at true 50%, where the
le2of4 constraint is plain 2:4 (9 b/w): 56.8 measured vs 56.4 practical roofline.
What limits each cell: 60-80% DRAM. 90%, N <= 8: with 4 blocks/SM the ALU pipe (~190 ALU-class warp-instr per
64 columns x 16 warps x 2 cycles) and the shared-memory path (16 LDS.U16 gathers + code words + LDSM + cp.async
writes + 7-11 SHFL per warp per 64 columns) are both ~90-100% of the 398-cycle tile period; blocks/SM 4/8/12 and
cp.async depth 2/3/4 change nothing (throughput-bound, not latency-bound); the decode variants (per-group POPC vs
SWAR vs quad-split SWAR + SHFL) land within 1% of each other because trimming one pipe by 10% leaves the other.
The 64 x 128 tile (per-tile costs amortised over 4 k32 steps) gave 19.0 -> 18.4 at 90% and 22.9 -> 21.1 at
N = 32, but loses 3% at 80% (bigger smem footprint, fewer blocks), so the kernel picks it only at density <= 1/8.
90%, N = 32: the same two pipes plus 16 LDSM.x4 + 16 HMMA.SP per warp per 128 columns; fp16 accumulation (tensor
pipe at 2x) does not help (not the limiter) and adds error (max abs 2e-2 synthetic; overflow risk on real
activations): not used.
Negative results recorded in NOTES.md: "pad" format (nonempty groups stored as 2 halves, one LDS.32 per group):
+1.17 b/w, not +0.146 as first computed (unit slip: per 4 weights vs per weight) -> 25 us at 90%, dropped; two
compiler traps that put register arrays in local memory (descriptor half selected by warp index, code words
indexed by a lane-derived index) cost ~1.5 us at N = 32 until replaced by LDS.U16 / SEL chains.
Open: ncu pipe utilisation at 90% (queued) to settle ALU vs MIO; the remaining 13% at 90% N = 8 would need fewer
than ~8 ALU ops per group (now ~8.5: 2 address, 2 count-to-shift, 1 funnel, 1 PRMT, 2 LDS) or fewer gathers;
the pattern's accuracy cost at 70-80% (weights/PPL.md: opt-1.3b 50% wanda 19.1 vs wanda_le2of4 26.8; the 60-90%
rows and LLaMA were not yet filled in when this was written) decides whether the 70% cell is usable at all.

## [2026-11-25 17:08] K2-comp24: real-mask sweep (STEP 3) and 2:4 reference sweep
results/K2_20261125.csv (+ _us.png / _speedup.png per layer): wanda_le2of4 masks from weights/manifest_all.json,
one layer per distinct shape of LLaMA-2-7B (4096x4096, 11008x4096, 4096x11008), OPT-6.7B (4096x4096, 16384x4096,
4096x16384), OPT-1.3B (2048x2048, 8192x2048, 2048x8192), sparsity 50-90%, N = 1,2,4,8,16,32, kernels k2_comp24 vs
flashllm_bitmap / flashllm_tiledcsl (cuBLAS always); results/K2_20261125_2of4.csv: magnitude-2:4 masks, k0_sp24 vs
cusparselt_24 vs k2_comp24 at N = 1, 8, 32. 811 + 243 rows, all pass. Summary table: tmp/k2/summary_le2of4.txt;
numbers per shape in kernels/K2_comp24/NOTES.md. Headline (N = 8): K2 is 1.05-1.22x the format roofline on the
>= 45M-weight shapes at every sparsity, 1.3-1.6x faster than the best Flash-LLM-style baseline at 70-90% and
1.15-1.2x at 50-60%; on 4096x4096 it is 1.17-1.5x the roofline and on 2048x2048 2-3x (fixed ~4 us floor shared
by all kernels). 2:4 (9 b/w): K0 beats cuSPARSELt on 8 of 9 shapes (1.03-2.4x; cuSPARSELt wins on 11008x4096
where K0's grid is 172 x 3), K2 at 2:4 density costs 2-3% over K0 and beats cuSPARSELt everywhere.
Also tried and reverted (NOTES.md): smem-coalesced split-K atomics and 2 blocks/SM at N = 32 (shape-dependent,
no consistent gain). The code in kernels/ is the version that produced the sweep.

## [2026-11-25 17:28] novelty-review-K2: adversarial prior-art review of K2 Comp24
Wrote lit/NOVELTY_REVIEW_K2.md: 44 candidates examined (GPU kernels, library source, hardware papers, NVIDIA/Intel
patents, Blackwell 4:8) with URL and verdict. Nothing KILLS the idea; no GPU kernel or public code stores a <= N:M
operand unpadded and synthesises mma.sp metadata from the compressed index. But every component is published:
Lu DAC'26 (2:4 layer stored AT 50% density, "most regions require zero padding", metadata stored verbatim, PDD code
decoded serially for CUDA-core slot filling, H100, 50-70%, N=16/32); MP-SpMM SC'25 (pads windows; full text behind ACM
403, abstract only); NVIDIA patents US11392829B1 ("at most N of M"; "sparsity may be greater than the hardware
support ... partial decompression"), US20200342632A1 (bitmask -> prefix sums -> metadata at load time, claimed),
US12608612B2 (hierarchical at-most pattern with per-group empty bitmask + sparse tensor core PE); HighLight MICRO'23
(HSS = "at most G of H" per rank, coordinates per nonzero, non-empty blocks only); VDBB/S2TA (DBB pads under-full
blocks, "A100 implements fixed 2/4 W-DBB"); PyTorch _semi_structured_conversions.py (occupancy flags -> 2-bit index
boolean map incl. <2-nonzero groups, host side); DFSS PPoPP'23 and HieraSparse'26 (runtime metadata in registers from
dense data); SPIDER'25 (selector packing of two MMAs' metadata per lane); metalSPARSE'26 (packed 2:4 expanded in
registers for decode GEMV, Apple); SparseDecoding'26 (bitmask as N:M index, CUDA cores); STBLLM (6-bit per-group code
on STC); Realizable N:M'26 (packed N:8 code decoded to dense MMA tiles). Verdict: delta is (b) a new combination with a
measured gap, not a new mechanism; the paper must stand on bytes (1+16(1-s) vs 9 b/w) and the measured decode budget,
and must label SWAR map / PRMT zero-fill / selector trick as engineering. 15-item "may not claim" list recorded.
Open: MP-SpMM full text, Lu Fig. 3 bytes, TB-STC codec and Intel US12130885B2 (both 503).

## [2026-11-25 19:50] baselines: official kernels on real pruned weights (OPT-6.7B, LLaMA-2-7B)
What: extended the cold-L2 baseline drivers (baselines/common/bench_common.h, bench_flashllm/spinfer/sputnik/cusparse, cusparselt/
run_24.py) with --dense/--mask/--tag and ran them through baselines/run_real.py (975 of 987 lock holds succeeded, ~3.5 s each) on
weights/manifest_all.json: opt-6.7b and llama2-7b-nm50, all exported layers (18 + 21), Wanda 50-90%, SparseGPT-retrained 50
(nm50) and 70 (nm70), Wanda 2:4 for cuSPARSELt/CUTLASS; N in {8,16,32} (Flash-LLM, SpInfer, 2:4) and {1,2,4,8,16,32} (Sputnik fp16,
cuSPARSE ALG3 + SpMV, cuBLAS). Output: baselines/results/baselines_real.csv (5769 rows, + model, layer, method columns);
"Real pruned weights" section of baselines/BASELINES.md (per model x method x sparsity x shape: median us and median speedup vs
cuBLAS on the same layer; real/iid gap table; correctness list). Generators: summarize_real.py, merge_results.py.
Headline (LLaMA-2-7B 4096x4096 layers, Wanda 70%, N=8, median over 12 layers): cuBLAS 39.9 us; Flash-LLM 27.6 us = 1.45x (wrong
on 1 of 12 layers); SpInfer 20.5 us = 1.95x; Sputnik fp16 32.8 us = 1.22x; cuSPARSE ALG3 54.3 us = 0.74x; cuSPARSELt 2:4 32.9 us =
1.22x. At 90% Wanda: Flash-LLM 13.3 us (3.0x, 1 wrong), SpInfer 16.1 us (2.5x), Sputnik 15.4 us (2.6x), cuSPARSE SpMV N=1 19.5 us
(2.1x). 11008x4096 / 4096x11008 at 70%: Flash-LLM 63.5 us (1.59x), SpInfer 43.0-43.7 us (2.3x), Sputnik 87-102 us (1.0-1.15x).
Speedups vs cuBLAS on the 16384x4096 / 11008x4096 shapes are 5-15% higher than on 4096x4096 for all kernels (more blocks).
Findings:
- Official Flash-LLM silently returns WRONG results not only at 50% (every layer) but also on o_proj/out_proj at 60-90% Wanda
  (LLaMA block 0 60-90%, block 31 60%; OPT block 0 60-90%, block 16 60-80%) and on block-0 q/k/v of the SparseGPT-retrained 70%
  checkpoint: tiles whose 256x64 nonzero count exceeds 8192 (uneven column occupancy, tile64-nnz CV up to 1.2 in STATS.md). Any
  paper comparison against Flash-LLM on real masks must verify outputs per layer.
- Official SpInfer crashes (illegal memory access) on 12/207 (layer, mask) cases: the same o_proj/out_proj layers at 50-80% and
  the LLaMA block-0 q/k/v SparseGPT 50% layers, all with a 64x64 tile holding >= 3136 nonzeros (iid 50%: ~2240 max). Hard ceiling
  ~3000 nonzeros per 64x64 tile.
- Real-vs-iid gap: tensor-core kernels (Flash-LLM, SpInfer) within 1-3% of iid where correct (cost set by nonzeros per K-slab,
  Split-K balances slabs). Row-oriented CUDA-core kernels follow the row-nnz distribution: Sputnik is 5-10% FASTER than iid on
  Wanda (exactly equal nnz per row vs Poisson rows) at 70-90% and Sputnik / cuSPARSE ALG3 are 1.2-1.5x SLOWER on SparseGPT-retrained
  masks (row-nnz CV 0.13-0.19, rows 751..3126 of 4096 at 50%). So iid synthetic numbers are a fair proxy for tile-based kernels,
  not for row-based ones; our own kernels should be evaluated on both.
- Sputnik, cuSPARSE, cuSPARSELt correct everywhere. cuSPARSELt 2:4 with the searched algorithm: 1.22x (4096x4096) to 1.3x
  (large shapes) over cuBLAS; CUTLASS 2:4 slower than dense.
Files: baselines/run_real.py (resumable, results/real_done.txt), results/real.log, per-baseline NOTES.md updated.

## [2026-11-25 20:20] K2-comp24: W4 variant (int4 values on the compressed <= 2-of-4 stream)
Why: reviewers' "why not dense int4" (BUDGETS.md: fp16 sparsity cannot beat 4.25 b/w below ~78%). Built
k2_comp24_w4 in kernels/K2_comp24/plugin.cu: symmetric RTN int4 (scale = max|w|/7 per row per 128 columns,
0.125 b/w), one byte per nonempty group, Marlin-style magic-number dequant (two fp16 ops) in registers before
mma.sp; bits/w = 1 + 2(1-(1-p)^4) + 0.14 = 3.14 / 2.86 / 2.67 / 2.33 / 1.84 at 50(2:4)/60/70/80/90%. Harness:
`effective_weights()` hook + `quant_rel_err` CSV column so correctness is checked against the dequantised
weights and the quantisation error is reported separately (README updated). Idea doc section 5: quantiser
choice, format, decode, prior art (Sparse-Marlin, Marlin, SLiM, STBLLM, SpQR/SqueezeLLM) with the delta stated
as "Marlin's dequant + Sparse-Marlin's path on the <50%-density compressed stream, sm_89, N <= 32".
Numbers (4096 x 11008, N = 8, us): W4 21.8 / 20.6 / 19.3 / 16.8 / 14.1 vs K2-fp16 56.8 / 42.0 / 35.7 / 27.5 / 18.6
vs dense-int4 byte roofline 25.0 (no dense int4 kernel in the harness; roofline cited as the bar) vs cuBLAS
99; kernel error vs the dequantised reference ~1e-6; synthetic quantisation error 8.6-10% of max|y| (Gaussian
weights; real-weight figure in the sweep CSV). W4 runs at 730-810 GB/s = 1.17-1.31x its own roofline at every
sparsity: the decode's ALU/shared-memory cost per tile is the fp16 kernel's, so the saturation that bound the
fp16 kernel at 90% now binds from 60% up; N = 32 adds the usual 25-40%. results/K2w4_dev_20261125.csv; the
real-mask sweep (9 shapes x 5 sparsities x N = 1..32, W4 vs K2-fp16) is running -> results/K2w4_20261125.csv.
Not measured here: accuracy of Wanda + RTN-int4 under the cap (weights agent).

## [2026-11-25 20:55] novelty-review-K1: adversarial prior-art review of K1 RowGather (lit/NOVELTY_REVIEW_K1.md)
Searched outside the LLM-kernel papers the lit maps covered: general SpMM/SpMV literature, inference-engine dispatch
code, 2025-26 preprints, other vendors. 46 candidates tabulated with URL and verdict. Two finds change OCCUPIED.md M4:
(1) GeneralSparse (USENIX ATC'25, ICT/CAS, public code): code-generated CUDA-core fp16 SpMM for pruned LLM weights at
N = 8/32/64 on A100/V100, thread-per-sparse-row with dense columns over thread groups, warp-shuffle reductions, cost
model; 1.84/1.57/1.30x over Sputnik/SparTA/Flash-LLM at N = 8. So "N = 2..32 on CUDA cores is unoccupied" is wrong at
N = 8 and 32 (it keeps CSR-class 16-32 b/nnz indices, no bitmap, no N < 8, no crossover study). (2) MACKO-SpMV (arXiv
2511.13061, Nov 2025, public code): N = 1 SpMV with 4-bit delta codes on RTX 2080S/3090/4090, LLaMA/OPT/Qwen shapes,
1.2-1.5x over cuBLAS at 50%, 1.9-2.6x over Sputnik, 2.2-2.5x over DASP, 5-level __shfl_up_sync prefix like K1's scan.
Plus EC-SpMV (2507.12205, 4090, N = 1). Mechanism prior art: RS-SpMM (HPDC'18) "register shuffle" SpMM (lanes own dense
columns, sparse (idx,val) broadcast by __shfl, K = 8..512) and Yang/Buluc/Owens 2018 are the transpose of K1's
orientation; Ben-Sasson "register cache" (ICS'16) names the x-in-registers-via-shfl idea. Dispatch by N is production
practice (llama.cpp MMVQ_MAX_BATCH_SIZE = 8, ReSET M = 1,2 rule, metalSPARSE B <= 3 / <= 8 / GEMM tiers, DA-SpMM).
Verdict: standalone K1 is (c) re-implementation-adjacent; as "two decoders of one 1 b/w format, with the MIO/instruction
budget predicting the CUDA-core/TC crossover (measured N = 16 at >= 70%, N = 8 at 50%) on real masks" it is (b) with a
small gap. 16-item may-not-claim list; correction: Sputnik's n-tile heuristic covers N = 1..64 (not "tuned for N >= 64").
Mandatory before any claim: run GeneralSparse (sm_89 build of its generator) and MACKO as baselines; add DASP at N = 1.
Unreachable: Semantic Scholar (429 all session), SSpMM TPDS'25 PDF, ACM DL; Sourcegraph index too thin to count as
negative evidence. No GPU work.

## [2026-11-25 20:40] K2-comp24: HANDOFF
State of the code (kernels/_common/sp_common.cuh, kernels/K0_sp24/plugin.cu, kernels/K2_comp24/plugin.cu): plugins
k0_sp24 (2:4, 9 b/w), k2_comp24 (fp16 values, 64x128 tile when density <= 1/8 else 64x64; k2_comp24_k64 / _k128
/ _popc fixed variants for NOTES), k2_comp24_w4 (int4 values, one byte per nonempty group, symmetric RTN per row
per 128 columns, dequant in registers). All pass the harness check (W4 against the dequantised weights via the
new effective_weights() hook; quant_rel_err column reports the quantisation error). Docs: ideas/K2_comp24.md
(sections 1-5 + status), kernels/K2_comp24/NOTES.md (every variant, negative results: pad format, popc/SWAR/quad
decode equivalence, stages/blocks, f16 accumulate, coalesced epilogue, 2 blocks/SM at N = 32), harness README
(--pattern le2of4, effective_weights, quant_rel_err).
W4 numbers, 4096 x 11008 (synthetic le2of4 masks; 2:4 = --pattern 24), us at N = 1 / 8 / 32:
  2:4 (3.14 b/w): W4 21.6 / 21.8 / 23.6 | K2-fp16 58.1 / 56.8 / 57.8 | dense-int4 roofline 25.0 (4.25 b/w) | cuBLAS 99
  70% (2.67 b/w): W4 18.9 / 19.3 / 21.8 | K2-fp16 35.7 / 35.7 / 37.2 | 25.0
  90% (1.84 b/w): W4 14.1 / 14.1 / 19.8 | K2-fp16 18.5 / 18.6 / 21.1 | 25.0
  (80%: 16.8 / 16.8 / 20.4; 60%: 20.3 / 20.6 / 22.4.) W4 runs at 730-810 GB/s, 1.17-1.31x its own roofline.
Real-mask W4 sweep: results/K2w4_20261125.csv (sweep.py, running at hand-off; the queue runner's FULL_le2of4
job fills gaps with --resume). First rows (llama2-7b down_proj) show quant_rel_err on real weights in the CSV.
Left undone: (a) ncu pipe-utilisation runs (profile_queue/QUEUE.md: 3 commands) to settle ALU vs shared-memory
as the 90% limiter; (b) the N = 32 gap (+25-40% over N = 8 on every variant; atomics coalescing and fewer
splits did not fix it; a partial-sum workspace + second pass is the untried option); (c) a per-shape split-K
rule for M = 11008 (K0 loses to cuSPARSELt there: 68 vs 60 us, 3-split grid); (d) the pure-nibble W4 stream
and asymmetric quantisation (NOTES.md); (e) accuracy of the <= 2-of-4 cap and of RTN-int4 (weights agent);
(f) a measured dense-int4 kernel (only the 4.25 b/w roofline is cited); (g) kernels/_common/sp_common.cuh is
not in the Makefile's dependency glob: touch both plugins after editing it.

## [2026-11-26 00:45] baselines: HANDOFF (MACKO-SpMV, DASP, GeneralSparse -> queue/pending/15_baselines_new.sh)
Built for sm_89 with toolchain-only changes (details in baselines/{macko,dasp,generalsparse}/NOTES.md):
- MACKO-SpMV (vlejd/macko_spmv @9e66123): header-only kernels + CPU compressor, our cold-L2 driver baselines/macko/bench_macko
  (N = 1 only). Synthetic grid DONE (results/newbase.csv, 25 rows, all correct): 4096x4096 27.3/18.1/11.3 us at 50/70/90%
  (cuBLAS 40.7; SpInfer N=8 26.6/20.4/16.1), 4096x11008 64.5/40.9/20.4 us (cuBLAS 100.1; SpInfer N=8 61.4/43.9/33.7).
  Best N = 1 baseline at every sparsity; 6.0 bits/weight at 70%.
- DASP (SC'23, @8ce8363): builds; its monolithic spmv_all() can only be self-timed (WARM-L2, 1000 back-to-back launches) and
  its own verification FAILS on all 25 synthetic LLM-shape matrices (fp16 accumulation over long rows). Rows recorded as
  dasp_fp16 with notes WARM-L2/verify=FAILED; 15.7 us warm at 4096x4096/70% where its own warm cuSPARSE is 20.4 vs our cold 40.3.
- GeneralSparse (ATC'25, @824d9a8): generator built (make CXX="g++ -B/usr/bin"), config paths set, per-candidate
  make_kernel.sh -> sm_89 and an a.out wrapper that routes each candidate run through gpu_run.sh; gs_coldify.py re-times the
  winning generated program cold-L2 (edits only the generated main: flush + events + mtx-based correctness check).
  One generation done (4096x4096 iid 90%, N=8): 29 candidates, best legit warm 17.6 us (SpInfer 16.1, Flash-LLM 13.3 cold);
  one bogus 1.4 us candidate (gflops > 10000) is filtered like the generator does. No cold row yet.
What queue/pending/15_baselines_new.sh produces (resumable via results/newbase_done.txt; ~10-30 min per GeneralSparse
generation, mostly compiles): (1) MACKO+DASP synthetic (skips, done) + DASP raw stdout diagnostics; (2) GeneralSparse N=1/4
support probe; (3) GeneralSparse synthetic 5 shapes x 5 sparsities at N=8, 32, 16 -> results/newbase.csv; (4) MACKO+DASP on
all real masks -> results/baselines_real.csv; (5) GeneralSparse real subset (block 16 of both models: wanda 70% all matrices,
4096x4096 at 50/90%, llama sparsegpt 50%; N=8); (6) merge_results.py + summarize_real.py -> baselines.csv, BASELINES.md
(kernels generalsparse, macko_spmv, dasp_fp16 already wired into the tables).
Left: GeneralSparse at N = 2 and on the remaining real layers (cost: one generation per matrix per N); a cold-L2 DASP number
would need its host code restructured (not done: no source copying); DASP correctness failure to be reported to its authors.

## [2026-11-26 01:10] K1-rowgather: HANDOFF (final numbers, what is undone)
Kernel: kernels/K1_rowgather/plugin.cu (variants k1_rowgather [auto x path], _xh2, _xsmem, _xf32), NOTES.md
sections 1-10 (design decisions with the measured SHFL/FLO/MIO constants, every variant and sweep), idea doc
ideas/K1_rowgather.md (format, corrected prior art per lit/NOVELTY_REVIEW_K1.md, final status). Harness additions:
bench.cu `--pattern tile`, sweep.py manifest schema + --layers/--methods. ncu requests in profile_queue/QUEUE.md.
Final format: 64-column tiles, even/odd 32-bit row masks + packed fp16 values, [G][T+1] offsets, 9.04 / 5.84 /
2.64 b/w; per-N configuration in prepare() (ring depth 2; S = T or T/2 with uniform slices for N <= 8, one wave
with equal-bytes slices for N >= 16; smem x for N = 4-8, fp16x2 shuffles otherwise). Correct everywhere (max_rel
<= 6e-7). Final synthetic 4096x11008 iid, us, N = 1 / 8 / 32: 50%: 58.8 / 63.9 / 139; 70%: 39.5 / 41.5 / 99.5;
90%: 19.5 / 20.3 / 52.3 (roofline 53.3 / 34.4 / 15.6 at 957 GB/s; kernel-only 57.9 / 38.4 / 18.8 = 880 / 857 /
792 GB/s). Real masks (FULL_wanda, geomean over 42 layers): K1 is the fastest unstructured-mask kernel in the
harness at N <= 8 for >= 60% (1.0-2.1x over the bitmap TC kernel, 1.2-1.5x over Tiled-CSL, 1.4-3.9x over cuBLAS),
ties the bitmap kernel at 50% N <= 4 and loses at 50% N = 8 (0.92x) and on 4096x4096 / 2048x2048 layers at 50%
(fixed ~3 us). Crossover to the TC bitmap kernel: N = 8 (50%), 16 (60-80%), 32 (90%). K2 (mma.sp, le2of4 masks)
is faster than K1 at every N (0.83-0.93x at N <= 8, 0.4x at 32) but needs the <= 2-of-4 constraint (+7.7 PPL on
OPT-1.3B at 50%). Row imbalance (SparseGPT-retrained vs Wanda, same layer): the unbalanced masks run 4-15% FASTER
at N <= 8 on q/k/v and up to 27% at N >= 16: K1 is insensitive to per-row balance but hurt by Wanda's column
structure (equal segment lengths -> bank-conflicted value reads and a higher per-tile max); vs iid the row
imbalance costs +3% (N = 1) / +8% (N = 8) on q/k.
Why the predictions missed: SHFL = 0.5 / SM-cycle and FLO/POPC on the XU (microbench), so the x gather is
MIO-bound from N = 16 (RANKING's own stated uncertainty); at N <= 8 a ~3 us fixed cost on 16-60 us kernels.
Undone / open: (1) Wanda masks at N = 16 run 25-40% slower than iid at 50-80% and the cause is only partly
found (bank conflicts explain N = 32, not N = 16; ncu request queued); (2) the fixed cost (memset 0.7 us,
pipeline ramp, tail) that keeps 90% at 25% over the roofline: a persistent-block or fused-zeroing variant was
not tried; (3) M4 Rice indices (-16% bytes at 90%) and K4 int4 values were not started; (4) k-tile 128 /
value LDS.32 pairs to cut the per-nonzero MIO cost at N = 8-16 were not tried; (5) the le2of4 / 2:4 PPL
trade-off vs K1's unconstrained masks is the paper's framing and belongs to the weights agent.

## [2026-11-26 00:47] weights: input-channel permutation for <=2-of-4 (wanda_le2of4_perm) - result
Question: does a column (input-channel) permutation remove the ~20% ppl cost of the <=2-of-4 constraint under Wanda
(Pool & Yu, NeurIPS'21 style)? Method: weights/scripts/perm_search.py - objective = kept weights in over-full groups
("excess", = weights a greedy <=2-of-4 mask must displace), init by density interleave (snake over density quartiles),
then batched random-swap local search with exact deltas; whole model on GPU (perm_all.py, 4 s/layer, 192/224 layers,
~14 min per model x sparsity), exported blocks continued 60 s on CPU (export_perm.py). Perms cached in tmp/perm_<tag>/s<pct>.pt.
Exports: <layer>.wanda_le2of4_perm.s<pct>.mask.bin (stored column order) + .perm.bin (int32; W_perm = W[:, perm],
x_perm = x[perm]; constraint holds in permuted order) for 50/60/70/80 on opt-6.7b and llama2-7b-nm50; shared q/k/v and
gate/up perms as layerNN_<members>.wanda_le2of4_perm.s<pct>.sharedperm.bin. verify_export: 0 errors.

Objective (mean over exported layers, excess/kept = displaced fraction; identity -> after search), both models alike:
  50%: 0.20 -> 0.17   60%: 0.136 -> 0.109   70%: 0.085 -> 0.057   80%: 0.046 -> 0.020
Over-full groups (fraction of all 4-groups): 50%: 0.316 -> 0.293; 60%: 0.185 -> 0.156; 70%: 0.090 -> 0.064; 80%: 0.033 -> 0.015.
Retained Wanda-score fraction (le2of4 -> le2of4_perm): 60%: 0.954/0.965 -> 0.964/0.979; 70%: 0.982 -> 0.991.
The search saturates: 48x more GPU rounds improve the 60 s CPU result by <2%; the density-interleave init gives <1%.
Why: identity-order excess per group-row (0.204 at 60%) equals the value for independent Bernoulli columns at the
measured column densities (0.205) - Wanda's kept positions are ~i.i.d. across rows, so a row-shared permutation has
little structure to exploit (unlike magnitude 2:4 in Pool & Yu). Early layers have more structure (layer 5 of OPT:
0.077 -> 0.056, 27%) than middle/late ones (11%). Shared q/k/v (one gather of x for three projections) costs little:
60%: own 0.110 vs shared 0.113 (identity 0.136); 70%: 0.059 vs 0.063; keeps ~60-70% of the per-layer gain.

Perplexity (weights/PPL.md; wanda | le2of4 | le2of4_perm):
  llama2-7b-nm50  60%: 6.40 | 7.44 | 7.20   70%: 10.23 | 12.37 | 11.31   80%: 140 | 151 | 147
  opt-6.7b        60%: 15.00 | 18.74 | 17.83   70%: 285 | 375 | 363   80%: 5919 | 6613 | 5731
Reading: the permutation recovers ~25% of the le2of4 ppl gap at 60% and ~50% at 70% (LLaMA); it does NOT remove most of
the cost. Honest conclusion: with Wanda masks, a <=2-of-4 constraint costs +12% (LLaMA 60%, with perm) to +19% (OPT 60%)
ppl; the lever that would remove it is constraint-aware retraining, not permutation. Negative-ish result, recorded as such.
Extra: W4 (k2_comp24_w4 int4 RTN, per row per 128 cols) smoke test on opt-1.3b: dense 14.62 -> 15.81; wanda60 25.55 -> 35.61.

## [2026-11-26 00:47] weights: HANDOFF
All weights-agent GPU work still outstanding is in ONE resumable job: queue/pending/05_perm_ppl.sh (runs first in the
queue; log in queue/logs/05_perm_ppl.log). It skips every output that exists, so it can be re-queued after any crash.
What it produces, in order, per model (opt-6.7b, llama2-7b-nm50):
  1. tmp/perm_<tag>/s{60,70,80}.pt  - whole-model permutation caches (already complete for both models; skipped).
  2. weights/<tag>/*.wanda_le2of4_perm.s{50,60,70,80}.{mask,perm}.bin + manifest entries (already complete; skipped).
  3. ppl rows wanda_le2of4_perm at 60/70/80 (already complete; skipped).
  4. NEW ppl rows, sparse + int4 with the k2_comp24_w4 quantiser (ppl_eval.py --quant w4; method label "<method>+w4"):
     dense+w4; wanda+w4 and wanda_le2of4+w4 at 50/60/70; wanda_le2of4_perm+w4 at 60/70. ~14 GPU runs per model,
     each ~1 min (lock per run). These are the only rows still missing.
  5. Rebuilds weights/PPL.md (new "W4" section with the exact quantiser stated; fp16 reference in parentheses),
     weights/STATS.md, weights/manifest.json, weights/manifest_all.json.
How to read: weights/ppl_results.jsonl is the source of truth (one JSON line per run: model, method, sparsity_target,
ppl, eval/calibration protocol, quant definition); PPL.md and STATS.md are generated from it and from the per-model
manifests by weights/scripts/build_ppl.py / build_stats.py (run them with the weights/ path as argument). Mask format
and permutation semantics are documented at the top of weights/scripts/maskstats.py and export_perm.py; the harness
reads weights/manifest.json (primary masks) or manifest_all.json (every method, model field "<tag>:<method>").
If the job fails: queue/failed/05_perm_ppl.sh -> read queue/logs/05_perm_ppl.log, fix, mv back to queue/pending/.
Nothing else of the weights agent is pending. Not done / out of scope: Qwen2.5-7B (downloaded, unprocessed),
sequential-calibration Wanda, retraining.

## [2026-11-26 00:40] results: results/RESULTS.md draft + results/make_results.py (regenerable tables, CSVs, figures)
What: wrote `results/make_results.py` (pandas + matplotlib, no GPU) that rebuilds `results/RESULTS.md`, 12 CSVs in
`results/tables/` and 14 PNGs in `results/fig/` from FULL_wanda/sparsegpt/le2of4/2of4/synthetic_iid/synthetic_le2of4
(+ FULL_tilebal when it lands), baselines_real.csv / baselines.csv / newbase.csv and weights/PPL.md. Re-run
`python results/make_results.py` after any sweep; missing inputs are listed in the header and their cells are "-".
Joins: harness rows by (model, layer, method, sparsity rounded to 10%, N); official baselines by the same key, their
cuBLAS by (model, layer, N) because the official driver timed cuBLAS once per layer; SpInfer crashes are inferred from
the missing (layer, mask, N) cases; Flash-LLM INCORRECT_RESULT rows are excluded from every median. K2 / K2-w4 are on
the wanda_le2of4 masks of the same layers (stated in every table); K0 / cuSPARSELt on the 2:4 masks.
Headline (geomean over 39 layers of llama2-7b-nm50 + opt-6.7b, Wanda; vs harness cuBLAS / vs best correct official prior):
K1 at N=1: 1.61/1.71x (50%), 1.91/2.03 (60), 2.35/2.43 (70), 3.08/2.28 (80), 4.44/2.03 (90) (official priors at N=1 are
cuSPARSE and cuBLAS only); K1 at N=8: 1.45/0.98, 1.75/1.05, 2.17/1.10, 2.88/1.21, 3.99/1.28 (SpInfer is the best prior);
K1 at N=32 loses everywhere (0.62-1.61x vs cuBLAS). K2 (le2of4) at N=8: 1.68/1.14, 2.04/1.22, 2.51/1.27, 3.31/1.39,
4.74/1.52; at N=32 1.67-3.70x vs cuBLAS. K2-w4 at N=8: 4.15-5.95x vs cuBLAS (accuracy unmatched).
Roofline fraction (957 GB/s of the format bytes, pooled medians, 50..90%): K1 N=1 84/82/78/73/65%, N=8 78/75/72/68/57%;
K2 N=1 86/86/82/78/67%, N=32 81/78/73/65/51%; K2-w4 N=8 70/70/68/64/57%. Large layers at N=1: K1 93%, K2 94%, W4 88%;
the pooled medians are pulled down by the 4096x4096 layers (fixed ~3-4 us on 10-25 us kernels).
Crossover (pooled): bitmap overtakes K1 at N=4/4/16/16/16 (50..90%); LLaMA 2/4/8/16/16, OPT 8/16/16/16/32; K2 on its
mask is faster than K1 at every N incl. N=1; SpInfer from N=8 at 50-70%, N=16 at 80-90%.
Model vs measurement (4096x11008): K1 N=8 +21..23% over L3 (+14..16% over L3x1.06), uniform; K1 N=32 +87..197% (SHFL
throughput miss); K2 N=8 +1..9% (-5..+2% calibrated), N=32 +3..10%.
Mask effects: tile kernels mask-agnostic (0.98-1.03); K1 real/iid 1.00 at N<=8, +11-14% at N=32 (Wanda column structure);
K1 is FASTER on SparseGPT masks than on Wanda at N>=8 (0.82-0.95), so Wanda's column structure costs K1 more than
SparseGPT's row imbalance; Sputnik 1.24-1.58x, cuSPARSE 1.00-1.48x slower on SparseGPT rows.
Correctness: all 20k harness rows pass (max rel <= 3.8e-5); official Flash-LLM wrong on 77/237 (layer, mask) cases
(229/711 rows), SpInfer crashes on 12 cases (36 rows); Sputnik/cuSPARSE/cuSPARSELt 100%.
Accuracy next to speed (section 8): le2of4 costs +16% ppl at 60% and +21% at 70% on LLaMA (6.40->7.44, 10.23->12.37),
+25% at 60% on OPT-6.7B; perm recovers part (7.20, 11.31); first W4 row (OPT-1.3B 60%: 35.6 vs 25.6 fp16) says int4 is
not free either; 80-90% unusable for every family. Section 11 lists the claims the two novelty reviews allow and what the
data does not show (no GeneralSparse/MACKO on real masks yet; K1 N>=16 negative; no accuracy-matched K2 speedup).
Data problems: official cuBLAS tagged with one mask per layer (handled); 4 harness rows with idle-clock samples
(timings fine); DASP verify=FAILED + warm-L2 (excluded); 15_baselines_new.sh (GeneralSparse/MACKO/DASP on real masks)
and 05_perm_ppl.sh (perm + W4 PPL) are queued/running: re-run make_results.py when they finish (it already maps
`generalsparse` / `macko_spmv` kernel names and adds their columns when present). FULL_tilebal.csv not yet produced.

## 2026-11-26 12:40 (main) queue status; GeneralSparse cold-check bug found and fixed
Queue: 10/20/30/40/50 (FULL sweeps, synthetic) and 05_perm_ppl DONE; 60_constrained_variants (FULL_tilebal) running; 90 pending.
15_baselines_new.sh KILLED after 11 h: all 41 GeneralSparse cold re-timings (25 at N=8, 16 at N=32) failed the
correctness check with max_rel_err 500-620 and no row was written. Cause (verified): the GeneralSparse generator reads only
the sparsity structure of the .mtx and stores 1.0 for every nonzero (GLOBAL_META_nz_vals_* are text files of "1"/"0";
its own check calls fill_one_half on the values), and x is all ones, so y[m][n] = nnz(row m). gs_coldify.py compared
against the true per-row value sums -> error ~ nnz/|row sum| ~ 500. Fixed gs_coldify.py (reference = per-row nnz count;
docstring explains). Test on a leftover 4096x4096 50% N=16 candidate: COLD 253.95 us, max_rel_err 4.65e-04 -> passes.
The kernel timing never depended on the values, so GeneralSparse cold numbers are valid once regenerated; the 11 h of
generated candidates were deleted by run_gs.py's own cleanup, so the sweep must regenerate (~4-40 min CPU per case).
Re-queued as: 70_baselines_real_nogs.sh (MACKO + DASP on real masks + merge, fast) -> 90_make_results.sh ->
95_gs_all.sh (GeneralSparse N=8 synthetic, N=8 real block-16 subset, merge + make_results, then N=32, N=16, final
merge + make_results; ~15-20 h). GeneralSparse N=1 and N=4 probes: rc=-8 (SIGFPE) from the generator -> unsupported,
as the paper says (N in {8,32,64}).
05_perm_ppl result (weights/PPL.md "W4"): int4 RTN per-row per-128 on the kept weights is near-free on LLaMA-2-7B
(60%: 6.40->6.52 wanda, 7.44->7.65 le2of4, 7.20->7.37 perm; 70%: 10.23->10.48, 12.37->12.80, 11.31->11.72; dense
5.84->5.96) but destroys OPT (OPT-6.7B 60% wanda 15.0->41.2, le2of4 18.7->149; OPT-1.3B 60% 25.6->35.6; OPT dense+w4
is fine at 11.27 vs 10.86). So the k2_comp24_w4 speed row is accuracy-matched on LLaMA only; OPT needs a better
quantiser (outlier-aware scale or group size 32) before its W4 numbers can be quoted.

## 2026-11-27 17:10 (main) queue complete; GeneralSparse column not yet trustworthy -> second fix + re-run
Queue: all jobs done (60 FULL_tilebal 2026-11-26 13:27; 70 MACKO+DASP real masks 13:35; 90 make_results 13:36; 95_gs_all
started 13:36, finished 2026-11-27 14:56 incl. merge + make_results). results/RESULTS.md regenerated 14:56.
MACKO on real masks (238 rows, all layers x 50-90%, Wanda + SparseGPT masks): MACKO is now the best official prior in every
N=1 cell. K1 (best variant) vs MACKO at N=1, Wanda masks, geomean over 39 layers: 1.12x (50%), 1.10x (60%), 1.06x (70%),
1.09x (80%), 1.10x (90%); per layer min 0.99 max 1.25; no layer type stands out (1.03-1.10x at 70%). So at N=1 K1 is a
MACKO-class kernel with a 6-12% edge, as NOVELTY_REVIEW_K1 anticipated; K2 vs MACKO at N=1: 1.11-1.16x (on its le2of4 mask).
GeneralSparse (95_gs_all): 83 of 111 cases produced rows (49 synthetic, 34 real); 28 failed the cold check. Two problems:
 (a) the 28 failures are fp16 saturation of the TEST, not kernel errors: with values = 1 and x = 1 the output is the row nnz
     count accumulated in half; above 2048 adding 1.0 rounds back to 2048, so every row with > 2048 nonzeros is wrong by
     (nnz-2048)/nnz (observed 4.8e-2 at 4096x4096 50% = 2048+-32 nnz, 4.1e-1 at 4096x11008 70% = 3302 nnz). Fix in
     gs_coldify.py: x[k] = +1 for even k, -1 for odd k (edited in the generated main only), reference = even-column nnz minus
     odd-column nnz, a small exact integer.
 (b) candidate selection was unfair to GeneralSparse: run_gs.py re-timed candidates in order of the generator's warm-L2 time
     and kept the first that passed. The warm ranking does not predict cold time: e.g. llama layer16 q_proj 50%: the warm-best
     (50.5 us warm) candidate ran 162.8 us cold, while on the SparseGPT mask of the same layer a 66.9-us-warm candidate ran
     74.8 us cold; synthetic 4096x4096 60% N=8 warm 45 -> cold 130 us (format 26.9 MB = 28 us at 957 GB/s). The generator's
     autotuner selects under warm L2 (its format fits in the 72 MB L2), which is not the decode regime. Fix in run_gs.py: write
     + compile the cold variant of EVERY candidate (parallel on CPU, ~1-5 s each), run each once on the GPU, keep the
     fastest passing one; notes gets cold_timed, cold_pass, warm_best_cold_us so the warm-vs-cold selection gap is recorded.
 Also noted: sm_mhz sampled by nvidia-smi between launches reads idle clocks (225-615) in some runs; p10/p90 spreads of
 < 1% show the timed launches ran at a steady clock. Documented in the gs_coldify docstring; not used for anything.
Earlier GeneralSparse numbers (RESULTS.md of 14:56, section 3 "GeneralSparse official" column where present) are therefore
pessimistic for GeneralSparse and must not be quoted. Re-run queued as 96_gs_rerun.sh (removes all generalsparse rows and
gs done-keys first, backups *.pre_gs_rerun_20261127; N=8 synthetic -> N=8 real -> merge + make_results -> N=32 -> N=16 ->
final merge + make_results; ~20-25 h). Test of the patched pipeline on 4096x4096 50% N=8 (the saturating case): see next entry.

## 2026-11-27 18:30 (main) third GeneralSparse fix: y accumulates across launches in ~2/3 of the candidates
Test of the (a)+(b) patch on 4096x4096 50% N=8: 10/28 candidates passed; 18 failed with max_rel_err = 35.0 (= 5 warm-up +
30 timed launches), some 370/460. Cause: those candidates accumulate into y with atomicAdd and never clear it; the
generator's own main checks y after ONE launch (before its 10000-launch timing loop), so this never shows there. In our
loop y grew by one correct result per launch. With x = all ones that was the earlier "inf" (35 x 2048 > 65504). Fix (c) in
gs_coldify.py: cudaMemsetAsync(y) before every launch; for candidates containing atomicAdd(&y_arr...) the memset is inside
the timed region (they need it in deployment; our split-K kernels include theirs too), for direct-write candidates outside.
COLD line now carries atomic_y=0/1 and the first mismatches are printed. Re-check of 4 candidates: 3 pass with 0.0 error
(cold 104 / 142 / 1557 us, the last one a candidate the generator ranked 25th warm); 390115086 (72 us, the fastest cold)
is GENUINELY wrong: only the last row (m=4095) is off (y=-40 vs ref=-75), i.e. a tail-handling bug in that generated
kernel. The generator does not use its correctness check to discard candidates (executor.cc reads only perf_result and
the GFLOPS bound), so a user of GeneralSparse who takes its fastest candidate can get wrong results; our selection keeps
only candidates that pass. Full pipeline re-test running; 96_gs_rerun.sh is held (.hold) until it passes.

## 2026-11-27 18:50 (main) GeneralSparse pipeline validated; 96_gs_rerun.sh released
Full re-test 4096x4096 50% N=8 with fixes (a)+(b)+(c): 28 candidates cold-timed, 19 pass, 9 genuinely wrong (errors
0.23-12, not launch-count multiples: last-row / tail bugs in the generated kernels). Chosen: 75.78 us cold (16.0 b/w,
443 GB/s effective) from a candidate the generator ranked 2nd warm; the generator's warm-best candidate runs 165.9 us
cold. For reference our K1 on the same iid matrix at N=8: ~32 us; cuBLAS ~37 us. 96_gs_rerun.sh released to the queue
(removes old gs rows/keys, regenerates all 111 cases, merge + make_results after N=8 and at the end).

## 2026-11-28 15:10 (main) GeneralSparse re-run: N=8 synthetic + all 36 real cases done, 0 failures; make_results text fixed
96_gs_rerun.sh: 25/25 synthetic N=8, 36/36 real N=8 passed (19-25 of ~28 candidates pass per case; 3-9 generated
candidates per case are genuinely wrong); N=32 at 16/25; N=16 pending. Corrected cold numbers vs the old warm-picked
column: 11008x4096 70% 123 vs 213 us, 80% 88 vs 135; 4096x4096 50% 76 vs 166. On the real layer-16 masks at 70% N=8
GeneralSparse is 48-49 us on 4096x4096 (cuBLAS 38, SpInfer 20.5, K1 18-20, K2 15.6), 118-143 us on the 11008-wide
layers (SpInfer 43, K1 40, K2 37.5), 171-179 us on OPT fc1/fc2 (SpInfer 60, K1 57, K2 55): 2.0-3.5x slower than K1
(geomean 2.6x) on all 36 cases, slower than dense cuBLAS at 70% on 4096x4096. Its format is 32 b/nnz (9.6 b/w at 70%).
make_results.py: the three hard-coded sentences saying GeneralSparse/MACKO were not run on real masks replaced by
data-driven text (section 3 header, claim 1, and the "not supported" bullet, which now states the MACKO-class verdict
for K1 at N=1 and the GeneralSparse ratio). RESULTS.md regenerated by hand at 15:05; the job regenerates it again at the end.

## 2026-11-29 12:40 — job 96 complete; GeneralSparse check validated against kept candidates
- 96_gs_rerun finished 2026-11-29 05:34 (36 h). GS done keys: N8 61 (25 iid + 36 real), N16 25, N32 25; 0 failures. Final merge + make_results ran; RESULTS.md regenerated 05:34 (real-mask tables carry GS at N=8 only, "-" at N=32 is correct: real masks were not run at N=32). Synthetic GS N=8/16/32 rows are in baselines/BASELINES.md.
- Anomaly checked: GS cold at N=16 is slower than at N=32 (4096x4096 70%: 50.5 / 97.3 / 81.9 us at N=8/16/32). Regenerated 4096x4096 70% N=16 with --keep (scratchpad gs_keep/): reproduces (98.3 us, 20/27 pass). The only candidate faster than the chosen one (461143310, 78.9 us) is wrong in the last row (m=4095: y=-8, ref=-29), same last-row bug class as before; the err-8.3 candidates (e.g. 2083120711) are wrong from row 1. All candidates use the same x/y layout (row-major, kernel arg "K" = N), so the check is not a layout artifact. Conclusion: the generator simply emits no fast correct candidate for N=16 on this shape; numbers stand.
- Candidate-correctness statistics across the 111 cases are in the message to the user / below.
- Stats over all 111 GS cases (log 96): 3094 generated candidates, 815 (26%) fail the cold correctness check (N8 475/1699, N16 183/700, N32 157/695). Generator's warm-L2 pick differs from the fastest cold-correct candidate in 71/111 cases; warm pick is median 1.10x, max 2.45x slower cold. Both facts go in the paper's baseline-methodology paragraph.

## 2026-11-29 22:45 — accuracy-matched (iso-perplexity) study set up and queued
- User asked to build and test the accuracy-matched claim. Design: put every (kernel, mask family) on the perplexity axis it achieves and on us/token of all pruned Linear layers (32 x sum over a block's layer types of the median over exported blocks); for a perplexity budget P (= wanda ppl at 50/60/70%) each family runs at the largest sparsity with ppl <= P; speedup = T_other / T_K2. Script: results/iso_ppl.py -> results/ISO_PPL.md, results/tables/iso_ppl_speedups.csv, results/fig/iso_ppl_<model>_N<n>.png.
- New: weights/scripts/export_iso.py (wanda + wanda_le2of4 masks at 55/65/75% for all exported layers -> weights/manifest_iso.json, harness format, model "<tag>:<method>"); baselines/run_real.py gained --sparsities/--methods/--manifest (backup .bak_20261129); build_ppl.py prints fractional sparsities as "52.5%" and make_results.py skips non-integer rows in section 8 (backups .bak_20261129).
- Queue: 97_iso_ppl.sh (ppl grid 50..75% step 2.5 for wanda, wanda_le2of4, wanda_le2of4_perm (nearest perm cache s60/s70), wanda_2of4; llama2-7b-nm50, opt-6.7b, opt-1.3b; ~45 s each, ~1 h) started 22:28; 98_iso_masks.sh (export, ISO_wanda/ISO_le2of4 harness sweeps, official priors on the new wanda masks, merge, iso_ppl.py, make_results) follows.
- First pass on the existing 50/60/70 grid (interpolated, LLaMA): at the wanda-70% budget K2 runs at 66.2% le2of4 and is 1.04x K1, 1.11x best official prior (SpInfer), 1.75x cuSPARSELt 2:4, 2.35x dense at N=8; perm variant 67.8%, 1.15x prior. At the wanda-50/60% budgets no <=2-of-4 mask reaches the perplexity (le2of4 floor 7.44 > 6.40). I.e. with one-shot Wanda the accuracy-matched K2 advantage over K1/SpInfer at N<=8 is ~1.0-1.15x; the constraint-aware reconstruction pruner is the lever. Awaiting the fine grid and N=32.

## 2026-11-29 23:40 — SparseGPT pruner written (user lifted the rule), validated
- User: "no please do everything yourself now" -> the no-SparseGPT rule is lifted. Wrote weights/scripts/sparsegpt_prune.py: OBS column pruning with Hessian error feedback (block 128, 1% damp, sequential calibration, 128 x 2048 wikitext-2 train windows), mask rules sgpt (unstructured, block-global threshold), sgpt_le2of4 (2 smallest of each aligned group of 4 forced out at block start + block-global threshold for the extra (s-0.5), kept-count per (row, group) fixed, identity re-decided adaptively from the error-updated weights), sgpt_2of4 (reference adaptive N:M path). --also-w4 writes a second "<method>+w4" record (RTN int4, K2-w4 quantiser). --export writes masks of blocks 0/16/31 into weights/manifest_iso.json.
- Validation: (1) synthetic (W,H): bit-identical masks and weights vs the reference fasterprune (IST-DASLab sparsegpt.py, imported for comparison only; the downloaded driver was not executed) for unstructured 50/60% and 2:4. (2) Inside OPT-1.3B block 0 with real H: mask agreement 0.9999 (fc2 0.96, numerical ties), block-wise forward reproduces HF hidden states exactly, H diag = sum x^2 to 1e-6. (3) Full pipeline at s=0.01 leaves ppl at 14.626 (dense 14.624). (4) OPT-6.7B sgpt 50%: ppl 11.551 vs 11.55 published (SparseGPT Table 1) -> implementation correct.
- Anomaly: OPT-1.3B sgpt 50% = 26.9 (published 17.46; our Wanda 19.09), robust to Hessian normalisation, sequential vs dense upstream, damp 0.1, nsamples 32, fp32 eval. Per-layer OBS lowers held-out output MSE 2-3x vs Wanda yet block-0-only ppl is slightly worse (14.644 vs 14.617); block-6 fc2 has HIGHER held-out error with OBS than Wanda. Not an outlier-token effect (top-0.1% tokens hold <= 1% of sum x^2). Left as an open anomaly; OPT-1.3B removed from the sgpt grid (not a main model). Scratch diagnostics: scratchpad/diag/diag*.py, sgpt_test/.
- Queue: 99a_sgpt_ppl.sh (sgpt + sgpt_le2of4 on the 2.5% grid 50-75%, sgpt_2of4, both 7B models, +w4 records, mask export at 50/55/60/65/70/75; ~6 min per run, ~46 runs) and 99c_sgpt_kernels.sh (ISO_sgpt / ISO_sgpt_le2of4 harness sweeps, official priors on sgpt masks, cuSPARSELt on sgpt_2of4, merge, iso_ppl.py, make_results). results/iso_ppl.py now handles both pruners (per kernel family the pruner with the lower time at each budget; budgets = best unconstrained pruner at 50/60/70%).
- Expected finish of the whole chain (97 -> 98 -> 99a -> 99c): ~10:00 on 2026-11-30.

## 2026-11-30 13:40 — iso-perplexity chain finished (97 → 98 → 99a → 99c); MACKO gap found, fill-in queued

All four jobs ran clean (97 done 23:27, 98 00:32, 99a 04:50, 99c 07:02). Only known-class failures in the logs:
SpInfer N=8 split-K illegal-memory-access and SpInfer "replicas >= MB" refusals (dropped, as before). 92 SparseGPT ppl
runs, 71 Wanda-grid runs; results/ISO_PPL.md regenerated (84 speedup rows, 143 operating points), RESULTS.md 07:02.

SparseGPT (our implementation) vs Wanda, wikitext-2 ppl:
- LLaMA-2-7B(nm50): unconstrained 50/60/70%: sgpt 5.84/6.06/7.61 vs wanda 5.92/6.40/10.23.
  <=2-of-4: sgpt 6.72/6.75/8.53 vs wanda 7.31/7.44/12.37. Constraint cost under sgpt: +15%/+11%/+12%.
  Note sgpt at 50% = dense (5.843): the nm50 checkpoint is already 50% sparse, OBS recovers its zeros.
- OPT-6.7B: unconstrained 50/60/70%: sgpt 11.55/12.58/16.25 vs wanda 12.39/15.00/284.95.
  <=2-of-4: sgpt 13.12/13.84/18.47 vs wanda 15.82/18.74/375.27. Constraint cost under sgpt: +14%/+10%/+14%.
- sgpt_le2of4 at 50% == sgpt_2of4 (same mask by construction; ppl identical) — sanity check passed.
- int4 (RTN, per-row) on top: LLaMA +2-3%; OPT +10-25% (outlier problem, known); wanda_le2of4+w4 on OPT is unusable (61).

Accuracy-matched outcome (budgets are now the sgpt unconstrained ppl at 50/60/70% since sgpt is the better pruner):
- No <=2-of-4 mask of either pruner reaches the 50% or 60% budgets. The floor of the constrained family is the 2:4 ppl
  (+14-15%), while unconstrained 60% costs only +4% (LLaMA) / +9% (OPT). This is structural, not a pruner weakness.
- At the 70% budget K2 runs at 67.5% (LLaMA) / 67.2% (OPT), i.e. the constraint costs ~2.5-3 sparsity points at equal ppl.
  Best constrained vs best unconstrained path: 0.98x/1.06x/1.15x (LLaMA N=1/8/32), 0.96x/1.03x/1.09x (OPT).
  Same picture as with Wanda alone: SparseGPT improved both paths equally, so the ratio did not move.
- Clean accuracy-matched wins at the 70% budget: K2 vs dense 2.4x (all N), vs cuSPARSELt 2:4 1.7-1.8x (N>=8),
  vs K1 at N=32 2.7-2.8x (K1 collapses at large N). K2-w4 1.9-4.7x over everything, but no int4 prior kernel exists in
  the comparison, so that row is "sparse+int4 vs fp16" and must be labelled as such.

Gap found while reading the tables: MACKO-SpMV (the N=1 official winner) was never run on the sgpt masks (any sparsity)
nor on the wanda 55/65/75% masks — run_new_baselines.py read manifest_all.json only and had a fixed want-set. Effect:
N=1 "best official prior" on sgpt masks fell back to cuSPARSE (22583 us at 50%, i.e. slower than dense) and on wanda
interpolated between MACKO@60% and cuSPARSE@65% (OPT 61.8% -> 10581 us; nonsense). N=1 prior cells in the 07:02
ISO_PPL.md are therefore wrong; N>=8 priors (SpInfer/Flash-LLM/Sputnik/cuSPARSE) were run at all sparsities and are fine.
Fix: run_new_baselines.py gained --manifest/--methods/--sparsities (backup .bak_20261130); queue/pending/99d_macko_iso.sh
runs MACKO on 234 sgpt + 117 wanda cases (seconds each), merges, re-runs iso_ppl.py + make_results.py.

## 2026-11-30 13:45 — 99d (MACKO on sgpt + wanda-iso masks) done; ISO_PPL.md / RESULTS.md final for this round

351 MACKO cases, 0 failures, all pass the correctness check. N=1 "best official prior" is now MACKO at every sparsity
for both pruners. Corrected N=1 cells at the 70% budget: best prior 6621 us (LLaMA) / 6485 us (OPT) vs K2 5929 / 5859,
i.e. K2 vs best prior 1.12x / 1.11x (was 2.37x / 1.81x in the 07:02 file — that was the cuSPARSE fallback). The
"best constrained vs best unconstrained" ratios are unchanged (K1 was already the best unconstrained path at N=1):
LLaMA 0.98 / 1.06 / 1.15x, OPT 0.96 / 1.03 / 1.09x at N = 1 / 8 / 32. RESULTS.md section 8 now carries the iso table and
section 11 the data-driven claim (make_results.py patched; see HANDOFF 2026-11-30 14:00).

Conclusion of the accuracy-matched study: the sparse-tensor-core (<= 2-of-4) path does not beat the best unconstrained
CUDA-core / prior path at equal perplexity for N <= 8 on this GPU, with either pruner; it wins 1.1-1.2x at N = 32, and
2.4x vs dense / 1.7-1.8x vs cuSPARSELt 2:4 at the 70% budget. The constraint's accuracy floor (its 2:4 point, +14-15%
ppl) excludes it from the 50/60% budgets entirely. K2-w4's 1.9-4.7x is a precision effect (int4 vs fp16), not a kernel
effect, until an int4 prior kernel is measured.

## 2026-12-29 whole-model decode latency (e2e/)
- Built e2e/: a C shim over harness/plugin.h (libsparse.so with K0/K1/K2/K2-w4/cuSPARSELt), a SparseLinear drop-in,
  Wanda calibration for all 32 blocks (the study had pruned blocks 0/16/31 only), and decode_bench.py: every decoder
  Linear replaced, 64-token prompt, 128 greedy tokens, static cache 256, N = 1/8/32, one CUDA graph per token (forward +
  argmax + advance), sparse-model prompt logits checked against the masked dense model (max |diff| 0.044, top-1 identical
  in all 96 exact-format rows), torch.profiler breakdown of the replayed graph.
- Plugin fix needed: K0, K2, K2-w4, K2fixed and cuSPARSELt kept M/K (K1 its per-N split choice and bounds source) in the
  kernel singleton, fine with one matrix live in the harness, wrong with 224. Moved into each Packed's state; no device code
  changed; harness re-timed on synthetic 4096x11008 le2of4 0.7: K2 35.44 / K1 37.05 / K0 55.41 us vs 35.44 / 37.05 / 55.43 before.
- Two HF pitfalls: OPT builds its default attention_mask from StaticCache.get_seq_length() (a device reduction -> host sync,
  not capturable): pass an explicit all-ones (B, ctx) mask. Freed dense weights stay in torch's caching allocator while the
  plugin cudaMallocs: empty_cache() every 8 matrices during replacement (OPT OOM'd without it).
- Results (results/E2E_decode.csv, E2E_breakdown.csv, E2E_DECODE.md): dense 16.3 / 15.7 ms per token (LLaMA / OPT, 87-88%
  of the byte roofline); K2 50/70/90%: 1.49/2.00/2.99x (LLaMA), 1.53/2.09/3.24x (OPT) at N=1; N=32 1.3-2.0x (KV cache read =
  5 ms per step); K1 1-5% behind K2 at N=1, 5-13% at N=8, slower than dense at N=32 for s <= 70%; K0 1.01-1.16x cuSPARSELt
  in-model; in-model linears = 0.90-1.01 x the per-layer-sum estimate (38 points). Equal-ppl in-model: LLaMA K1 70% vs K2
  65-70% within 5% at N=1, K2 2-9% faster at N=8; OPT K1 60% 1.14x faster than the most accurate capped mask (50%).
- Paper: new Section 9 "Decoding whole models" (tables 9, 10 generated by e2e/paper_tables.py), method paragraph, claims
  list item 8, the end-to-end bullet moved from "not shown" to a scoped limitation, abstract and conclusion sentences; 17 pages.

## 2027-01-02: paper moved to the three-GPU cluster results
- All speed tables and figures of the paper now come from the cluster (RTX 4090, A6000, PRO 6000) through results/per_gpu.py,
  make_multi_gpu.py and make_paper.py -> paper/gen/. Check: per_gpu.py on the workstation files reproduces every committed
  table exactly (only the cuSPARSELt column of the equal-accuracy table differs, which now uses the 0.8.0 harness rows when present).
- PRO 6000 real-mask runs are queued (slurm/remaining.sh); the paper shows dashes until then.
- Result that changed: on the A6000 K2 keeps a 1.3x lead at equal accuracy at N = 8 (1.03-1.07x on the 4090), 1.4-1.5x at N = 32.
- Corrections: SpInfer crashes on 28 of 588 cases, not 67 (39 exact 2:4 masks had been counted although SpInfer was never run on
  them); cuSPARSELt's format is 9 bits per weight, not 10; GeneralSparse has no speed in the paper (not rerun on the cluster).
- cuBLAS in the harness is 12.4 on the 4090 / A6000 and 13.1 on the PRO 6000.
