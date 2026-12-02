# Ranking of mechanisms and four candidate kernels

design-space agent, 2026-11-24. Inputs: BUDGETS.md, MECHANISMS.md, the static bounds and Level-3 runs of
`python model_candidates.py` (full Level-3 table in the appendix). Reference: 4096 x 11008 fp16, N = 1
unless stated, base clock 2.23 GHz, read-only roofline 957 GB/s.

Measured baselines (N = 1): Tiled-CSL 104 / 61 / 33 us at 50 / 70 / 90%; bitmap 65 / 57 / 53; dense 105;
cuSPARSELt 2:4 87 (N = 8). **Best existing: 65 / 57 / 33.** Rooflines of the bitmap byte count: 53.1 /
34.2 / 15.4 (practical @900 GB/s: 56.4 / 36.4 / 16.3). Maximum possible gain with fp16 values therefore
**1.22x / 1.66x / 2.16x** (practical 1.15x / 1.56x / 2.04x); with int4 values (bitmap + 4 b/nnz) rooflines
19.2 / 14.5 / 9.8 -> 3.4x / 3.9x / 3.4x.

Calibration note for the Level-3 numbers: on the measured kernels the model under-predicts DRAM-bound times
by 2-14% (dense 92.3 vs 105.4, Tiled-CSL 50% 97.8 vs 103.7, 70% 59.8 vs 60.8) because it streams at the
full 957 GB/s with no DRAM inefficiency. Read "L3 x 1.06" as the expected measurement for DRAM-bound rows.

## 1. Headroom by mechanism (predicted time vs best existing, N = 1 and N = 8 unless stated)

| rank | mechanism (MECHANISMS.md) | 50% | 70% | 90% | N = 32 at 90% | confidence | why this rank |
|---|---|---|---|---|---|---|---|
| 1 | **M2-SHFL (b) gather SpMM, x in registers** + M11 (balanced rows) | 50.7 L3 (1.28x) | 33.7 L3 (1.69x) | **16.8 L3 (1.96x)** | 17.6 L3 (2.3x vs Tiled-CSL's 40.8) | **high** at N <= 8: every resource <= 35% of budget at 90%, static and L3 agree within 3%; medium at N = 32 (issue 0.77 static, 62% L3; SHFL throughput assumed 1/cycle/SM) | only mechanism whose cost scales with nnz, not positions; DRAM-bound at all three sparsities for N <= 8 |
| 2 | **M3 (c) compressed 2:4 -> mma.sp in registers** + M6 | 52.3 L3 (1.24x) | 35.1 L3 (1.62x) | 17.8 L3 (1.85x) | **20.6 L3 (2.0x)**; 50%: 52.6 (1.3x vs bitmap N = 32 68.8) | **medium**: DRAM-bound in both estimates at every N, but at 90% int 0.72 / wf 0.77 / tensor 0.64 leave little slack; mma.sp m16n8k32 fragment layout and the metadata lane mapping must be verified against the PTX ISA; pattern constraint drops 0.95% / 3.6% / 7.6% of nonzeros at 90 / 80 / 70% | the only tensor-core path under the 90% budget at N = 32 (dense expansion is tensor-bound: 64 HMMA = 512 SM-cycles vs 398) |
| 3 | **M10 (i) int4 values + M2-SHFL** (sparse + quantised) | **21.5 L3** (3.0x; issue 89%) | **14.8 L3** (3.9x) | **8.6 L3** (3.8x) | 13.0 static issue-bound (2.5x) | **medium**: kernel-wise it is rank 1 plus 3 instructions per nonzero (L3 confirms DRAM-bound at 70-90%, issue-limited at 50%); the unknown is model quality of joint 4-bit + unstructured sparsity, not the GPU | largest absolute headroom; the only way fp16-sparse beats dense int4 (25 us) below 78% sparsity |
| 4 | **M1 (a) bitmap -> fragment registers** + M6 (8 blocks/SM) | 50.6 L3 (1.28x) | 35.0 L3 (1.63x) | 19.5 L3 (1.69x; needs 8 blk/SM, 24.4 at 4) | 32.0 L3 latency/tensor-bound (1.3x) | **medium at 50-70% (DRAM-bound, agrees with static), low at 90%**: int pipe at 1.20 of budget; if POPC is an XU instruction, ~25 us | no pattern constraint at all (takes any mask as-is); the fallback when M3's constraint costs accuracy |
| 5 | **M9 (h') swapped-operand expansion** | 52.9 L3 | 35.8 L3 | 21.5 L3 (1.53x) | 26.3 L3 issue/tensor-bound | medium-low | same int wall as M1 at 90%; 60% fewer gather wavefronts; gives N = 16 for free; worth having as a variant of M1, not a separate kernel |
| 6 | **M6 (f) alone on the padded 2:4 format** ("2:4 done right", 9 b/w, grid 512) | 57.8 L3 at every sparsity (1.5x vs cuSPARSELt 87) | | | | high (dense pipeline + mma.sp, 120 instr/warp-tile, already in model_vs_ncu.md) | fixes B4; essential as a fair 2:4 baseline, but 9 b/w cannot go below 53 us |
| 7 | **M4 (d) Rice-coded indices** on top of rank 1 | 58.3 static (-3%) | 37.4 (-2%) | 14.7 static (**+13%**) | 14.7 (issue 0.92) | medium (serial bit decoder 9 int per nnz, offsets eat half the byte gain) | small, >= 80% only |
| 8 | **M7 (g) warp specialisation** | 0 bytes; removes the duty-cycle latency exposure (B2) | | | needed when N = 32 register pressure forces 1-2 blocks/SM | medium | enabler, not a speedup by itself |
| 9 | **M8 (h) activation placement / tall M-tiles** | nothing at N <= 8 (x = 1.2% of bytes) | | | at N = 32 x re-reads are 3x the weight bytes through L2 (45 vs 14.7 MB) | medium | needed for rank 2 at N = 32; option 2 (B fragments via LDG, no Bs smem) or option 4 (128-256-row tiles) |
| 10 | **M11 (j) tile-balanced pruning** | enabler: -7.5% issue for M1/M3/M9 at 90%; 1.26-1.78x fewer instructions for M2; static buffer sizes | | | required for rank 1 at N >= 16 (22.2 -> 16.4 us at 90%) | high on the GPU side, unknown accuracy cost | |
| 11 | **M12 (k) register-streamed values, no smem** | occupancy to 12 blocks/SM, no barriers; 0.5 wf per nnz | | | | medium | variant of rank 1's data path |
| 12 | **M5 (e) hybrid per-tile path** | 0 for uniform masks (tile density sd 0.005) | | | ~10% if real masks are bimodal, at N = 32 | low-medium (depends on real mask statistics) | insurance |
| -- | **M1' (a') register scatter; M13 dismissed items; M10 + M1 (int4 in the mma path, 26.3 us int-bound)** | | | | | | not pursued; see MECHANISMS.md |

### Reading the ranking honestly
* At 50% the best possible fp16 gain is 1.2x (bitmap kernel 65 us vs roofline 53): ranks 1, 2 and 4 all
  reach ~51-53 (L3), i.e. they are the roofline, and the measured difference between them will be noise.
  Only int4 values (rank 3) change the picture at 50% (21.5 us).
* At 70% ranks 1, 2, 4 give 1.6-1.7x over the bitmap kernel (57) and ~1.75x over Tiled-CSL (61).
* At 90% rank 1 reaches 1.96x over Tiled-CSL (33), rank 2 1.85x, rank 4 1.69x. The 2.16x roofline is not
  reachable with any decode that costs > 0 instructions; 1.9x is.
* At N = 32 the field splits: rank 1 holds only at >= 80% (issue-bound at 50%: 73.9 L3), rank 2 holds at all
  sparsities (52.6 / 35.3 / 20.6), rank 4 is tensor-bound at 90% (B5). This is the "(b)+(d) at N <= 8,
  (c)+(f) at N >= 16" split.
* Everything above assumes the 957 GB/s roofline; the dense kernel reaches 886-908. Expect measured times
  ~1.06x the L3 numbers for DRAM-bound rows.

## 2. Complementary combinations

| combination | where | effect | conflicts |
|---|---|---|---|
| M2-SHFL + M11 + M12 (+ M4 at >= 80%) | N <= 8 (N <= 16 at >= 70%) | the rank-1 kernel; M12 removes smem and barriers; M4 adds up to 13% at 90% | M4 excludes fragment-level expansion; M12 needs M11 (or +128 B/tile of row offsets) |
| M3 + M6 + M11 (+ M8 option 2 or 4 at N = 32, + M7 at 1-2 blocks/SM) | N >= 16, all sparsities | the rank-2 kernel | M3's pattern constraint; M11 doubles as the row-base remover |
| M2-SHFL + M10 (+ M11) | N <= 8, all sparsities | rank 3: 21.5 / 14.8 / 8.6 | model quality of sparse + int4; at N = 32 neither path is DRAM-bound with int4 |
| M1 (or M9) + M6 (+ M7) | N <= 16, unconstrained masks | rank 4 fallback: 50.6 / 35.0 / 19.5 | int-pipe wall at 90%; tensor wall at N = 32 and 90% |
| M5 (hybrid) of {M2-SHFL on sparse tiles, M3 on dense tiles} | N = 32 with heterogeneous masks | up to ~10% | code size, register max over paths |
| M6 on padded 2:4 | 2:4 baseline | 57.8 vs 87 | none; it is a baseline fix, not a research result |
| M1 + M10 | - | int-bound 26.3 at every sparsity: **anti-complementary** | fixed per-position cost vs shrinking bytes |
| M2-LDS at N >= 8 | - | L1-wavefront-bound (9.6 wf per 16 B random gather): **superseded by M2-SHFL** | |

## 3. Four candidate kernels

### K1 "RowGather" (M2-SHFL + M11 + M12; option M4) -- target N = 1..16, 50-90%
Block = 4 warps = 128 weight rows (lane = row), k-tile = 32, split-K over 16 slices of 344 columns (grid =
32 row-slabs x 16 = 512; 4 blocks/SM resident, 16 warps; ~44 regs at N = 8 so up to 12 blocks are possible
with a finer split). Format: row-tile-balanced bitmap (32-bit mask per row per k-tile, 1 b/w) + packed fp16
values per row (exactly n = 32(1-s) per row-tile, so row r's values of tile t start at (t x 128 + r) x n:
no offset stream). Per k-tile each lane: LDG.128 of x[k = lane][0..8) (coalesced 512 B from L2, prefetched
one tile ahead into 4 registers), LDG.32 of its row mask (prefetched), values streamed per lane with
LDG.128 into a 2-deep register ring (M12; 8 fp16 per load). Loop over the n set bits: FLO, SHF, LOP3 (next
bit), PRMT (value out of the ring), HADD2.F32 (w), N/2 SHFL (x[k] from lane k), N HADD2.F32, N FFMA into N
fp32 accumulators. No shared memory, no __syncthreads; epilogue atomicAdd of N partials per lane.
~26 issue per nonzero-lane at N = 8 (5 int, 4 SHFL, 17 fp); Level 3: 50.7 / 33.7 / 16.8 us (N = 8), 17.6
at N = 32, 90%. Variants: fp16 accumulate within a k-tile (14 per nonzero) if the error budget allows;
M4 Rice stream for >= 80% (+6 int per nonzero, -13% bytes); K4 below. Fails at N = 32 below 80% (issue).

### K2 "Comp24-RegMMA" (M3 + M6 + M11; M8 option 2 and M7 at N = 32) -- target N = 8..32, 50-90%
Block = 4 warps x 16 rows = 64 x 64 tiles, split-K so grid = 512 (4 blocks/SM, 16 warps; 72-96 regs). Format:
compressed 2:4 (<= 2 nonzeros per aligned group of 4 columns): one 4-bit group code per group (1 b/w; the
code is the mma.sp index pair, with the 6 unordered codes meaning 1 or 0 nonzeros) + packed fp16 values per
row-tile (balanced: n per row, no offsets). Per tile: cp.async of codes (512 B) + values (2n x 64 B) into a
2-stage smem ring, x via cp.async + ldmatrix.x2 at N <= 8 or LDG of B fragments (M8-2, no Bs) at N = 32;
cp.async.wait + __syncthreads (or an mbarrier ring with a producer warp, M7, when N = 32 register pressure
limits blocks). Per lane per k32 fragment: 4 codes -> SHF/LOP3 nibble, LUT count (2 int), quad shuffle
prefix (2 SHFL + 2 IADD per row), 2 x LDS.U16 at ranks R, R+1, 2 SEL, metadata nibble placement, 2 SHFL + 2
LOP3 to assemble the row's 32-bit metadata in the selector lane; then mma.sp.m16n8k32 (x N/8 n-fragments).
~210 issue / 145 int per warp-tile at N = 8; Level 3: 52.3 / 35.1 / 17.8 (N = 8), 52.6 / 35.3 / 20.6 (N = 32).
Risks: mma.sp fragment layout (read the PTX ISA figures before coding), int pipe at 72% of the 90% budget,
pattern-constraint accuracy (weights agent: measure the delta of <= 2-of-4 pruning vs unstructured at 80-90%).

### K3 "BitFrag" (M1 + M6 + M7; M9 variant for N = 16) -- target N = 1..16, unconstrained masks
Block = 4 warps x 16 rows = 64 x 64 tiles; grid = 1024 (16 k-splits) so 8 blocks/SM are resident (64 regs,
7-13 KB smem: values + 512 B masks double-buffered + Bs). Format: plain bitmap (64-bit row masks, 1 b/w) +
packed fp16 values + per-tile offsets (or balanced rows). Per lane per k16 step: 8 positions x [LOP3
(mask & lowmask_c), POPC, LEA, LDS.U16, LOP3.LUT predicate, SEL] + 4 PRMT -> A fragment in registers; x by
ldmatrix.x2; mma m16n8k16. Row bases from a 4-step shuffle scan of the 16 row popcounts per warp (or zero
with balanced rows). M9 variant (x as the A operand, W^T as B: 4 values of one row per lane, LDS.64 +
funnel shift per pair) for N = 16 or when gather wavefronts bind. ~290 issue / 240 int per warp-tile; Level
3: 50.6 / 35.0 / 19.5 us (N = 8, 8 blk/SM), latency/tensor-bound at N = 32, 90% (32 us). Role: the
no-constraint baseline of our own and the fallback if K2's pattern costs accuracy; its 90% number is the
int pipe's (and POPC's pipe assignment: measure it with pipes.cu before trusting 19.5).

### K4 "RowGather-int4" (K1 + M10) -- target N = 1..8, 50-90%, sparse + quantised
K1 with 4-bit values: per row-tile n nibbles packed (n/2 bytes) + one fp16 scale per row per k-tile
(2 B per 32 weights = 0.5 b/w... use per-row-per-128-k scales at 0.125 b/w if quality allows). Per
nonzero-lane +3 issue (nibble extract SHF + LOP3 with the 0x6400 magic, HFMA2 scale) over K1. Bytes:
3.26 / 2.46 / 1.66 b/w; Level 3: 21.5 (issue 89%) / 14.8 / 8.6 us at N = 8. The only candidate that beats
dense int4 (25 us) at 50%. Its risk is entirely on the model-quality side (joint unstructured sparsity +
4-bit with coarse scales); the kernel is K1.

Also to build (not a research kernel): **K0 "2:4 done right"** = dense pipeline + mma.sp on the padded 2:4
format at grid 512 (Level 3: 57.8 us vs cuSPARSELt 87): a fair 2:4 baseline the paper needs.

## 4. Biggest uncertainty in each estimate
* K1: SHFL throughput (assumed 1 warp-shuffle / cycle / SM; if it is 0.5 the N = 32 case becomes
  shuffle-bound at 70-90% but N <= 8 is unaffected: 0.13-0.19 of budget) and the fp32 conversion count
  (17 of 26 instructions per nonzero are fp; the model treats them as plain issue slots).
* K2: the per-fragment decode count (56) rests on a hand-derived mma.sp.m16n8k32 lane mapping; +-20%
  on the int count moves the 90% time between 16.8 (DRAM) and ~20 us.
* K3: whether POPC/FLO are 2-cycle ALU or 8-cycle XU instructions (19.5 vs ~25 us at 90%).
* K4: none on the GPU side beyond K1's; the accuracy of sparse + int4 is unknown.
* All: the model's 957 GB/s ideal stream (measured kernels reach 886-908: +6% on every DRAM-bound number),
  and the loaded DRAM latency (assumed 2x unloaded) that sets the depth requirements for 1-block/SM configs.

## Appendix: Level-3 predictions (sparse_model.run_sim, LEVEL3 rules; `python model_candidates.py`)
Columns: us | DRAM GB/s | DRAM % | L1 % | issue % | warps/SM | eligible | top stalls | limiter.
"8 blk/SM" rows whose resident count is 5-7 (register-limited) run a tail wave (grid 1024 at < 8 resident):
a model artefact of mismatched grid and residency, not a property of the mechanism.
```
C1 (a)+(f) bitmap->fragment regs, 50% N=8, 4 blk/SM        290 inst/warp-tile 4 blk :  52.7 |  984 | 100 |  32 |  22 | 16.0 | 0.31 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 50% N=8, 8 blk/SM        290 inst/warp-tile 8 blk :  50.6 | 1025 | 104 |  33 |  23 | 32.0 | 0.52 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j) gather SpMM, x in smem (LDS.128), 50% N=8       808 inst/warp-tile 4 blk :  53.5 |  970 |  99 |  56 |  30 | 16.0 | 0.43 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j) gather SpMM, x in regs via SHFL, 50% N=8   872 inst/warp-tile 4 blk :  50.7 | 1023 | 104 |  16 |  34 | 16.0 | 0.65 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j)+(i) int4 values via SHFL, 50% N=8          965 inst/warp-tile 4 blk :  21.5 |  805 |  82 |  35 |  89 | 16.0 | 2.32 | not_selected,short_scoreboard    | DRAM
C2 (b) gather SpMM, UNBALANCED rows, 50% N=8              1000 inst/warp-tile 4 blk :  55.0 |  944 |  96 |  68 |  36 | 16.0 | 0.51 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j)+(i) int4 values, x in smem, 50% N=8             901 inst/warp-tile 4 blk :  38.8 |  446 |  45 |  76 |  46 | 16.0 | 0.80 | short_scoreboard,mio_throttle    | L1/issue pipe
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 50% N=8, 4 blk   176 inst/warp-tile 4 blk :  52.3 |  992 | 101 |  19 |  13 | 16.0 | 0.16 | long_scoreboard,short_scoreboard | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 50% N=8, 8 blk   176 inst/warp-tile 7 blk :  54.2 |  958 |  97 |  18 |  13 | 28.0 | 0.19 | long_scoreboard,short_scoreboard | DRAM
C4 (h')+(a) swapped-operand expansion, 50% N=8, 4 blk      279 inst/warp-tile 4 blk :  52.9 |  982 | 100 |  14 |  21 | 16.0 | 0.30 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 50% N=32, 4 blk/SM       315 inst/warp-tile 4 blk :  53.0 |  979 | 100 |  39 |  24 | 16.0 | 0.30 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 50% N=32, 8 blk/SM       315 inst/warp-tile 5 blk :  53.7 |  966 |  98 |  39 |  23 | 20.0 | 0.31 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j) gather SpMM, x in smem, 50% N=32               2442 inst/warp-tile 3 blk : 116.1 |  447 |  45 |  83 |  42 | 12.0 | 0.60 | mio_throttle,short_scoreboard    | L1/issue pipe
C2-shfl (b)+(j) gather SpMM via SHFL, 50% N=32            2794 inst/warp-tile 3 blk :  73.9 |  703 |  71 |  12 |  75 | 12.0 | 1.51 | not_selected,wait                | L1/issue pipe
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 50% N=32, 4 blk  195 inst/warp-tile 4 blk :  52.6 |  987 | 100 |  27 |  15 | 16.0 | 0.17 | long_scoreboard,short_scoreboard | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 50% N=32, 8 blk  195 inst/warp-tile 5 blk :  53.2 |  976 |  99 |  26 |  15 | 20.0 | 0.18 | long_scoreboard,short_scoreboard | DRAM
C4 (h')+(a) swapped-operand expansion, 50% N=32, 4 blk     292 inst/warp-tile 4 blk :  53.0 |  979 | 100 |  20 |  22 | 16.0 | 0.28 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 70% N=8, 4 blk/SM        289 inst/warp-tile 4 blk :  35.5 |  974 |  99 |  39 |  32 | 16.0 | 0.47 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 70% N=8, 8 blk/SM        289 inst/warp-tile 8 blk :  35.0 |  988 | 100 |  40 |  33 | 32.0 | 0.76 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j) gather SpMM, x in smem, 70% N=8                 494 inst/warp-tile 4 blk :  35.5 |  976 |  99 |  51 |  28 | 16.0 | 0.40 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j) gather SpMM via SHFL, 70% N=8              532 inst/warp-tile 4 blk :  33.7 | 1027 | 104 |  15 |  31 | 16.0 | 0.57 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j)+(i) int4 values via SHFL, 70% N=8          588 inst/warp-tile 4 blk :  14.8 |  973 |  99 |  31 |  78 | 16.0 | 1.77 | not_selected,short_scoreboard    | DRAM
C2 (b) gather SpMM, UNBALANCED rows, 70% N=8               686 inst/warp-tile 4 blk :  36.7 |  942 |  96 |  69 |  37 | 16.0 | 0.53 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j)+(i) int4 values, x in smem, 70% N=8             550 inst/warp-tile 4 blk :  23.5 |  614 |  62 |  75 |  46 | 16.0 | 0.82 | short_scoreboard,mio_throttle    | L1/issue pipe
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 70% N=8, 4 blk   175 inst/warp-tile 4 blk :  35.1 |  986 | 100 |  23 |  20 | 16.0 | 0.26 | long_scoreboard,short_scoreboard | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 70% N=8, 8 blk   175 inst/warp-tile 7 blk :  37.5 |  923 |  94 |  22 |  19 | 28.0 | 0.32 | long_scoreboard,short_scoreboard | DRAM
C4 (h')+(a) swapped-operand expansion, 70% N=8, 4 blk      278 inst/warp-tile 4 blk :  35.8 |  968 |  98 |  19 |  31 | 16.0 | 0.49 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 70% N=32, 4 blk/SM       314 inst/warp-tile 4 blk :  36.0 |  962 |  98 |  51 |  35 | 16.0 | 0.49 | short_scoreboard,math_pipe_throttle | DRAM
C1 (a)+(f) bitmap->fragment regs, 70% N=32, 8 blk/SM       314 inst/warp-tile 6 blk :  40.7 |  850 |  86 |  45 |  31 | 24.0 | 0.48 | short_scoreboard,long_scoreboard | DRAM
C2 (b)+(j) gather SpMM, x in smem, 70% N=32               1465 inst/warp-tile 4 blk :  66.8 |  518 |  53 |  86 |  43 | 16.0 | 0.76 | mio_throttle,short_scoreboard    | L1/issue pipe
C2-shfl (b)+(j) gather SpMM via SHFL, 70% N=32            1674 inst/warp-tile 4 blk :  36.4 |  950 |  97 |  15 |  91 | 16.0 | 2.94 | not_selected,wait                | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 70% N=32, 4 blk  194 inst/warp-tile 4 blk :  35.3 |  979 | 100 |  35 |  22 | 16.0 | 0.26 | long_scoreboard,short_scoreboard | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 70% N=32, 8 blk  194 inst/warp-tile 5 blk :  35.7 |  969 |  99 |  35 |  22 | 20.0 | 0.27 | long_scoreboard,short_scoreboard | DRAM
C4 (h')+(a) swapped-operand expansion, 70% N=32, 4 blk     292 inst/warp-tile 4 blk :  36.0 |  961 |  98 |  28 |  32 | 16.0 | 0.45 | long_scoreboard,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 90% N=8, 4 blk/SM        288 inst/warp-tile 4 blk :  24.4 |  709 |  72 |  46 |  47 | 16.0 | 0.85 | short_scoreboard,math_pipe_throttle | latency
C1 (a)+(f) bitmap->fragment regs, 90% N=8, 8 blk/SM        288 inst/warp-tile 8 blk :  19.5 |  889 |  90 |  58 |  59 | 32.0 | 2.51 | math_pipe_throttle,short_scoreboard | DRAM
C2 (b)+(j) gather SpMM, x in smem, 90% N=8                 181 inst/warp-tile 4 blk :  16.8 | 1028 | 105 |  36 |  21 | 16.0 | 0.29 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j) gather SpMM via SHFL, 90% N=8              193 inst/warp-tile 4 blk :  16.8 | 1031 | 105 |  11 |  23 | 16.0 | 0.36 | long_scoreboard,short_scoreboard | DRAM
C2-shfl (b)+(j)+(i) int4 values via SHFL, 90% N=8          210 inst/warp-tile 4 blk :   8.6 | 1008 | 103 |  20 |  49 | 16.0 | 0.87 | long_scoreboard,short_scoreboard | DRAM
C2 (b) gather SpMM, UNBALANCED rows, 90% N=8               325 inst/warp-tile 4 blk :  18.5 |  937 |  95 |  62 |  35 | 16.0 | 0.53 | long_scoreboard,short_scoreboard | DRAM
C2 (b)+(j)+(i) int4 values, x in smem, 90% N=8             198 inst/warp-tile 4 blk :   8.6 | 1002 | 102 |  67 |  46 | 16.0 | 0.74 | long_scoreboard,short_scoreboard | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 90% N=8, 4 blk   174 inst/warp-tile 4 blk :  17.8 |  970 |  99 |  37 |  39 | 16.0 | 0.58 | short_scoreboard,math_pipe_throttle | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 90% N=8, 8 blk   174 inst/warp-tile 7 blk :  20.1 |  861 |  88 |  33 |  34 | 28.0 | 0.75 | long_scoreboard,short_scoreboard | DRAM
C4 (h')+(a) swapped-operand expansion, 90% N=8, 4 blk      277 inst/warp-tile 4 blk :  21.5 |  803 |  82 |  30 |  51 | 16.0 | 1.02 | math_pipe_throttle,short_scoreboard | DRAM
C1 (a)+(f) bitmap->fragment regs, 90% N=32, 4 blk/SM       314 inst/warp-tile 4 blk :  32.0 |  541 |  55 |  48 |  39 | 16.0 | 0.60 | short_scoreboard,math_pipe_throttle | latency
C1 (a)+(f) bitmap->fragment regs, 90% N=32, 8 blk/SM       314 inst/warp-tile 6 blk :  32.9 |  526 |  54 |  47 |  38 | 24.0 | 0.73 | short_scoreboard,math_pipe_throttle | latency
C2 (b)+(j) gather SpMM, x in smem, 90% N=32                488 inst/warp-tile 4 blk :  23.5 |  738 |  75 |  80 |  41 | 16.0 | 0.74 | mio_throttle,short_scoreboard    | DRAM
C2-shfl (b)+(j) gather SpMM via SHFL, 90% N=32             554 inst/warp-tile 4 blk :  17.6 |  985 | 100 |  13 |  62 | 16.0 | 1.40 | long_scoreboard,not_selected     | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 90% N=32, 4 blk  194 inst/warp-tile 4 blk :  20.6 |  838 |  85 |  53 |  37 | 16.0 | 0.53 | short_scoreboard,wait            | DRAM
C3 (c)+(f) compressed 2:4 -> mma.sp regs, 90% N=32, 8 blk  194 inst/warp-tile 5 blk :  20.7 |  836 |  85 |  53 |  37 | 20.0 | 0.57 | short_scoreboard,math_pipe_throttle | DRAM
C4 (h')+(a) swapped-operand expansion, 90% N=32, 4 blk     291 inst/warp-tile 4 blk :  26.3 |  657 |  67 |  37 |  44 | 16.0 | 0.75 | math_pipe_throttle,short_scoreboard | L1/issue pipe
```
Note on the C2 "x in smem" rows: the LDS.128 gather is modelled at 9.6 wavefronts (random k over 8 bank
groups, 4 quarter-warps); the model's L1 % column shows it (56-86%) and the N = 32 rows are L1-bound as the
static table predicts. The model charges SHFL no throughput (only 4 cycles latency); the SHFL rows' issue%
is the honest limiter indicator (91% at 70% N = 32: at the edge).
