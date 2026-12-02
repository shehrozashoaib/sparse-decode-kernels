# K1 "RowGather": gather SpMM on CUDA cores, one weight row per lane, x register-resident via shuffles

K1-rowgather agent, 2026-11-24. Spec: RANKING.md section 3 (K1 = M2-SHFL + M11 + M12, option M4);
mechanisms MECHANISMS.md M2 (b), M11 (j), M12 (k); gap lit/OCCUPIED.md M4 (G3). Status: see bottom.

## Mechanism (10 lines)
1. y = W x with W M x K unstructured-sparse fp16, x = N tokens (N = 1..32). Nothing is ever expanded to dense.
2. One lane owns one weight row. A warp owns 32 consecutive rows; a block (2 or 4 independent warps = 64 or
   128 rows) owns a row slab; the grid is row slabs x S k-slices (split-K), S chosen so that ~2048 warps run.
3. The warp walks its k-slice in k-tiles of 32 columns. Per k-tile it streams one compressed "chunk": 32
   row bitmaps (32 bits each, 1 b/w) followed by the 32 rows' fp16 nonzeros packed row after row.
4. Chunks of one warp are contiguous in memory: the warp streams them sequentially with cp.async (16 B per
   lane, 512 B per warp instruction, D-deep ring in shared memory, no __syncthreads: warps are independent).
5. Per k-tile, lane j also loads x[n][k = tile*32 + j] for n < N (coalesced 64 B per token from L2) into
   registers: x for the k-tile lives in the warp's registers, spread over lanes by column.
6. Each lane finds its value base in the chunk by a 5-step warp prefix sum of popc(bitmap).
7. Inner loop (warp-synchronous, trip = max over the 32 lanes of popc): FLO on the bitmap gives the next
   column k (highest set bit first; values are packed in descending k), SHF+LOP3 clear it, LDS.U16 reads
   the value, HADD2.F32 converts it, N SHFL fetch x[k][0..N) from lane k, N FFMA accumulate in fp32.
8. Lanes whose bitmap is exhausted keep shuffling (the SHFL needs all lanes) with w = 0; cost = imbalance.
9. Epilogue: N atomicAdd of the lane's partials into Y[n][row] (Y zeroed by the harness, memset timed).
10. Cost per nonzero is O(N) FFMA + O(N) SHFL + 6 scalar instructions; per weight position it is zero.
    The decode budget (1.19 warp-instr per DRAM byte) is therefore met at every sparsity for N <= 8 and
    the kernel is DRAM-bound; at N = 32 the issue slots bind below ~80% sparsity (RANKING section 1).

## Data path
DRAM --cp.async.cg 16 B/lane (coalesced 512 B/warp)--> smem ring (D stages x max-chunk bytes per warp)
    --LDS.32 (bitmap, 1 per lane per tile) / LDS.U16 (value, 1 per lane per nonzero)--> registers
L2  --LDG.U16 x N per lane per tile (x, coalesced, prefetched one tile ahead)--> registers --SHFL--> lane
registers --FFMA fp32--> N accumulators per lane --RED.E.ADD.F32 at the end--> Y.
Variants kept for measurement: x as fp32 registers (N SHFL per nnz, no conversion in the loop), x as fp16x2
registers (N/2 SHFL + N conversions), x as a k-major [32][N] fp16 tile in smem (N/8 LDS.128 per nnz, M2-LDS).

## Format and bits per weight (as implemented, v2)
Per warp-tile of 32 rows x 64 columns: 256 B of bitmaps (per row one 32-bit mask of the even columns and one
of the odd columns) + 2 B per nonzero + padding to 16 B (mean 8 B) + one 32-bit chunk offset per warp-tile.
Every row's values for the tile are consecutive (even columns in descending order, then odd columns); no
per-row offsets (the kernel recomputes them with one popcount prefix sum per 64 columns). Hence
    bits/weight = 1 + 16 (1 - s) + 64/2048 + 32/2048  ~=  1.05 + 16 (1 - s):   9.04 / 5.84 / 2.64 at 50/70/90%
(measured by the harness; the balanced "row-tile-balanced bitmap" of RANKING is 9.00 / 5.80 / 2.60; the
0.04 b/w is the price of accepting any mask: Wanda is per-row balanced only over the whole K, iid masks
are not balanced at all).
DRAM roofline for 4096 x 11008 at 957 GB/s: 53.3 / 34.4 / 15.6 us; at the practical 900 GB/s: 56.6 / 36.6 /
16.6 us. Total x traffic per launch is N x K x 2 B x (M/32) through L2 (22 KB x 128 at N = 1), nothing from
DRAM after the first row slab. The even/odd split exists so that lane j can load columns 2j, 2j+1 of a token
with one 32-bit load and each 32-column pass shuffles from lane k with a register set chosen per pass (the
source lane cannot know which of two registers a destination lane needs).

## Prior art (corrected 2026-11-26 after lit/NOVELTY_REVIEW_K1.md; the original list stopped at the LLM papers)
- **GeneralSparse** (Wang et al., USENIX ATC'25) https://www.usenix.org/conference/atc25/presentation/wang-yaoyu :
  code-generated CUDA-core SpMM for pruned LLM weights (Wanda/SparseGPT, 50-90%), fp16, N = 8/32/64, A100/V100,
  with "each thread processes one row of the sparse matrix" and the dense columns spread over a thread group,
  register/shuffle/smem reductions chosen by a cost model. **This occupies "gather SpMM on CUDA cores for
  pruned LLM weights at N = 8 and 32"**; lit/OCCUPIED.md M4 was wrong there. K1 differs in the index stream
  (1 b/w row bitmaps + FLO walk vs 16-32 b/nnz CSR-derived indices: 9.0 vs ~16 b/w at 50%), in holding the x
  k-tile in the warp's registers / a k-major smem tile instead of loading x per nonzero, in covering N = 1, 2, 4,
  16, and in the measured CUDA-core vs tensor-core crossover. The kernel structure (lane = sparse row,
  register accumulators, atomics) is theirs first.
- **MACKO-SpMV** (Macko, Boza, 2025) https://arxiv.org/abs/2511.13061 : N = 1 SpMV for 30-90% pruned LLM weights
  on an RTX 4090 with 4-bit delta column codes (~10 b/w at 50%), one warp per row, deltas shared by shuffle and
  rebuilt with a 5-level `__shfl_up_sync` prefix sum (the same primitive as K1's popcount scan), 1.2-1.5x over
  cuBLAS at 50%. **Occupies N = 1 on the same GPU**; K1 at N = 1, 50%, is 1.6x over cuBLAS with 9.0 b/w and
  carries the same kernel to N = 8 without changing its time (58.8 -> 63.9 us). Small-batch SpMM is MACKO's
  stated future work; K1 is that work, done.
- **EC-SpMV** (Lin et al., 2025) https://arxiv.org/abs/2507.12205 : N = 1, hierarchical blocks + 4/8-bit delta
  indices, warp per block, x from global, prefetch, row swizzle; 2.4x over DASP. Same regime as MACKO (N = 1).
- **RS-SpMM** (Hong et al., HPDC'18) https://par.nsf.gov/servlets/purl/10126672 and Yang/Buluc/Owens (Euro-Par'18)
  https://arxiv.org/abs/1803.08601 : sparse multi-vector products whose warps broadcast the sparse (index, value)
  pairs with `shfl` while lanes own dense columns: the transpose of K1 (K1 shuffles x, lanes own sparse rows).
  "Register cache" (Ben-Sasson et al., ICS'16, https://developer.nvidia.com/blog/register-cache-warp-cuda) is the
  established name for K1's register-resident x; K1 should use it and cite it.
- **Sputnik** (Gale et al., SC'20) https://arxiv.org/abs/2006.10901 : CSR gather SpMM on CUDA cores; correction:
  it is not "tuned for N >= 64", its n-tile is N rounded to a power of two up to 64, so N = 1..32 is first-class.
  The real argument is the measurement: 2.4-4.1x slower than K1 at N = 2 (BASELINES.md), from its 2-3x index bytes.
- **SparseDecoding** (2026) https://arxiv.org/abs/2610.12327 , **SPDP** (VLDB'26) https://arxiv.org/abs/2607.21985 ,
  **Celty** (ICCAD'26) https://arxiv.org/abs/2608.01536 , **nmSPARSE** (MLSys'23): N = 1 bitmap / RLC / N:M
  CUDA-core kernels; SparseDecoding's fixed-step bit-scan-and-clear loop is identical to K1's inner loop (K1
  adds the warp-max trip for unstructured masks). nmSPARSE has K1's smem-x variant under an N:M balance constraint.
- **SpInfer** (EuroSys'25), **Flash-LLM** (VLDB'24): the tensor-core baselines; neither runs at N < 8.
Severity. After the review, K1's defensible content is: (i) the 1 b/w bitmap index stream with an FLO walk
(no delta codes, no padding) at 9.0 / 5.8 / 2.6 b/w, (ii) coverage of N = 1, 2, 4 (no tensor-core kernel runs
there) and N = 16 with one kernel whose time is flat from N = 1 to 8, (iii) the measured CUDA-core vs
tensor-core crossover on real masks (bitmap TC kernel overtakes at N = 8 at 50%, N = 16 at 60-80%, N = 32 at 90%;
K2 mma.sp overtakes at every N on the masks it accepts), (iv) the quantified mask-structure cost (row
imbalance is nearly free; Wanda's column structure costs up to 27% at N >= 16), (v) the instruction-budget /
MIO-budget analysis with measured constants. The mechanism itself (lane = row, CUDA-core gather, shuffles,
atomics) is GeneralSparse's and MACKO's; a paper must say so in the first paragraph of the related work.

## Predicted time (RANKING.md Level 3, 4096 x 11008, base clock; measured = L3 x ~1.06 for DRAM-bound rows)
| N | 50% | 70% | 90% | limiter |
|---|---|---|---|---|
| 1 | 50.7 (53.7 measured-equivalent) | 33.7 (35.7) | 16.8 (17.8) | DRAM; issue 13-15% |
| 8 | 50.7 (53.7) | 33.7 (35.7) | 16.8 (17.8) | DRAM; issue ~30% |
| 32 | 73.9 (issue 75%, not DRAM) | 36.4 (issue 91%, marginal) | 17.6 (issue 62%) | issue / SHFL |
Unbalanced (iid) masks multiply the loop trip by 1.26 / 1.40 / 1.78x at 50 / 70 / 90%: harmless at N <= 8,
at N = 32 it pushes 70% and 90% to issue-bound (RANKING: 22.2 vs 16.4 us at 90%). Best existing kernels in
the harness at N = 8 (results/harness_validation.csv, replicas mode): bitmap 61.6 / 52.2 / 47.3, Tiled-CSL
98.7 / 59.9 / 29.6, cuSPARSELt 2:4 72.3 (50% only), cuBLAS 98.8. Official third-party kernels at N = 8
(baselines/BASELINES.md): SpInfer 61.4 / 43.9 / 33.7 (5.85 b/w at 70%), Flash-LLM 106 (wrong result) / 63.5 /
26.6, Sputnik fp16 150 / 91 / 34, cuSPARSE ALG3 227 / 138 / 57, cuSPARSELt 2:4 78. None of Flash-LLM,
SpInfer, cuSPARSELt support N = 1, 2, 4: there K1 is compared with cuBLAS (100.6), cuSPARSE and Sputnik only.
Targets for K1 therefore: beat SpInfer at N = 8 by the byte ratio (9.09 / 5.89 / 2.69 b/w vs 9.0 / 5.85 /
2.7 are the same bytes, so any gain over SpInfer at 50-70% is pure decode efficiency, at 90% SpInfer is not
DRAM-bound) and find the N where SpInfer / the bitmap kernel overtake it.

## Expected failure modes
1. SHFL throughput: assumed 1 warp-shuffle per cycle per SM; if it is lower, N = 16/32 become shuffle-bound
   before issue-bound (the x-in-smem variant is the fallback, L1-wavefront-bound per MECHANISMS).
2. POPC / FLO on the XU pipe (8 cycles) instead of the ALU: adds ~1 XU instr per nonzero-lane; at 90%, N = 1
   the per-nnz count is 10 so this is a 10-20% issue change, still far under budget.
3. Per-tile overhead (scan 5 SHFL + 5 IADD, cp.async issue, x loads, mask load): ~40 instructions per
   warp-tile vs trip x per-nnz = 7 x 10 = 70 at 90%, N = 1: 36% of the work is overhead there. Not binding
   on issue (26% of budget) but it lengthens the per-tile dependent chain; if latency shows, k-tile 64.
4. Smem bank conflicts on LDS.U16: lane addresses are 2 x nnz_row apart; iid ~3.5 wavefronts, exact tile
   balance with n = 16 would be 8-way (measured: not binding, see NOTES.md; no padding used).
5. Split-K atomics: S x N x M fp32 REDs (2M lane-atomics at N = 32, S = 16) plus the timed memset.
6. Load imbalance between warps: a warp's slice byte count varies (iid) so the last wave is ragged; with
   grid ~1024 blocks of 2 warps this is ~1 wave, the tail could cost 5-10%.
7. Real masks (SparseGPT-retrained 70%, row-nnz CV up to 0.5 in q/k/v) have rows with 3333 of 4096 kept:
   trip per tile = max popc, so attention projections will show the imbalance cost most.

## Status (final, 2026-11-26)
Implemented, correct on every mask type and N = 1..32, swept on real masks (results/FULL_wanda.csv, FULL_sparsegpt.csv,
FULL_le2of4.csv; results/K1_2026-11-25.csv + plots). Measured vs predicted (4096 x 11008, iid, us, N = 1 / 8 / 32):
50%: 58.8 / 63.9 / 139 (predicted 53.7 / 53.7 / 73.9); 70%: 39.5 / 41.5 / 99.5 (35.7 / 35.7 / 36.4); 90%:
19.5 / 20.3 / 52.3 (17.8 / 17.8 / 17.6). N <= 8 misses the prediction by a ~3 us fixed cost (memset + ramp +
tail) plus 5%; N >= 16 misses because SHFL is 0.5/SM-cycle and FLO/POPC are XU (microbench/RESULTS.md), not the
1/cycle ALU costs RANKING assumed: the x gather is MIO-bound from N = 16. Crossover vs the tensor-core bitmap
kernel on real masks: N = 8 at 50%, 16 at 60-80%, 32 at 90%; K2 (mma.sp, <= 2-of-4 masks) is faster at every N.
Full analysis: kernels/K1_rowgather/NOTES.md sections 1-10.
