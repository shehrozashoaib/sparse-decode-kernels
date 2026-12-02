# Mechanisms for a DRAM-bound sparse decode kernel: data path, honest SASS counts, budgets, failure modes

design-space agent, 2026-11-24. Companion to BUDGETS.md (budgets) and RANKING.md (ranking, candidates).
Static bounds are computed by `python model_candidates.py` (section "STATIC"); the numbers quoted below are
the slowest-resource bound x 1.07 for the 4096 x 11008 layer at 2.23 GHz. A static bound is a floor: it
cannot see latency exposure, barriers or occupancy (that is what the Level-3 model runs in RANKING.md add).
Baselines measured at base clock, N = 1: Tiled-CSL 104 / 61 / 33 us at 50 / 70 / 90%, bitmap 65 / 57 /
53 us, dense 105 us, cuSPARSELt 2:4 87 us (N = 8). Bitmap-format rooflines: 53.1 / 34.2 / 15.4 us.

Notation: "per position" = one of the 4096 weight slots of a 64 x 64 tile (zeros included); "per nnz" =
one stored nonzero; "per lane" = per thread; a warp-instruction does 32 lane-ops. int = 16-lane integer
pipe (2 cycles per warp-instr per scheduler); fp = FFMA / HADD2 class (1 issue slot, not on the int pipe);
wf = L1TEX wavefront (global and shared memory share the 1.11 wf/cycle pipe). SASS names are what
`cuobjdump -sass` of the existing kernels shows for the same source constructs.

Which measured bottleneck each mechanism attacks (rows of profile/results/bottleneck_table.md):
* **B1** Tiled-CSL 90%: issue% 71, l1tex% 83, elig 1.38, 24.5 M instructions constant in sparsity ("L1/issue pipe").
* **B2** bitmap 70-90%: dram% 59 -> 29, warps/SM 7.8 (2 blocks x 4 warps, 34 KB smem), elig 0.3, stalls
  long_scoreboard + wait, 1.0e6 shared-load bank conflicts ("latency (low occupancy)").
* **B3** bitmap 50%: 787 GB/s with 1.9e6 bank conflicts and l1tex% 35 at only 8 warps/SM (DRAM, but 80%).
* **B4** cuSPARSELt 2:4: grid 32 on 128 SMs, SMact% 24, tensor% 46 on the active SMs ("idle SMs").
* **B5** every dense-expansion kernel at N = 32: tensor% 15-27 and rising; at 90% bitmap bytes the HMMA work
  of a dense 64 x 64 tile (64 HMMA = 512 SM-cycles) exceeds the tile's DRAM time (398 cycles) (BUDGETS §3).
* **B6** dense / cuBLAS: 886-908 of 957 GB/s; long_scoreboard dominant: the achievable ceiling (not attackable).

---------------------------------------------------------------------------------------------------------
## M1 (a) Bitmap -> mma A-fragment in registers ("fragment expansion by rank")

**Data path.** DRAM -(cp.async)-> smem staging of the packed values only (2 B/nnz) and the 64 x 64-bit row
masks (512 B) -> registers. No dense 8 KB tile in shared memory, no ldmatrix for A, no zero-fill, no scatter.
Each lane of warp w materialises directly the 8 fp16 values its m16n8k16 A fragment needs per k-step: rows
r0 = 16w + lane/4 and r1 = r0 + 8, columns c = 2(lane%4) + {0, 1, 8, 9} + 16 ks. For each position:
value = bit set ? vals[rowbase + popc(rowmask & ((1 << c) - 1))] : 0. The lower-bit masks for the lane's 4
column positions are lane constants computed once; the row mask is shifted by 16 per k-step.

**SASS per position-lane (6.5 issue, 5.5 int):** LOP3 (mask & lowmask_c) -> POPC -> LEA/IMAD (rowbase +
2 x rank) -> LDS.U16 (unconditional; garbage if the bit is clear) -> LOP3.LUT with predicate output (bit
test) -> SEL (zero) ; + PRMT per pair (0.5). Per warp-tile: 32 positions x 6.5 = 208, + 4 HMMA + 4
ldmatrix.x2 (x), + row-base prefix for the lane's two rows (2 LDS.64 masks, 2 x POPC x 2 halves, 4 SHFL
scan + ~20 int: ~30; or zero with a per-row 16-bit offset in the format at +128 B/tile = +9.6% bytes at 90%,
or zero with tile-balanced rows M12), + mask shifts 8, + loop / cp.async / wait / barrier ~50. Total ~306
issue, ~240 int per warp-tile; **1224 issue, 960 int per tile.**

**Shared traffic.** 128 LDS.U16 gathers per tile at derived 2-3 wavefronts each (lanes 4g..4g+3 read
adjacent ranks of the same row -> same or neighbouring words; 8 rows at stride nnz_row x 2 B) = 256-384 wf,
+ 32 wf x ldmatrix, + staging cp.async ~11-36 wf: **~310 wf at 90%, ~460 at 50%** against budgets 442 / 1527.
Versus the existing bitmap kernel: removes 64 wf of STS (row write), 64 wf of ldmatrix.x4, the block scan
with its barrier and the 1.0-1.9e6 bank conflicts of its 2-byte gathers (B2/B3), and 16 KB of the 34 KB smem.

**Occupancy.** ~64 regs (acc 4, A frag 4, lowmasks 4, row masks 4, bases 2, addressing) -> 8 blocks by
registers; smem 2 x (values + masks) + 2 x Bs = 7 KB at 90%, 13 KB at 50% -> 7-14 blocks: no longer
smem-capped (fixes B2's 2 blocks/SM). Needs grid >= 1024 (16 k-splits) to actually run 8 blocks/SM.

**Budget check (static, us):** 50%: 56.8 dram (int 0.35) | 70%: 36.6 dram (int 0.54) | 90%: **19.7 int-bound
(int 1.20, issue 0.77, wf 0.70)**; at N = 32 and 90%: 21.1 tensor-bound (B5, tc 1.29). N = 1 and 8 identical.
With M12 (balanced rows, no prefix): 18.1 at 90%.

**Failure mode.** The cost is per position, fixed at 4096 lane-ops per tile at every sparsity: it is exactly
the structure that makes the existing bitmap kernel issue-heavy, only ~1.9x cheaper per position. At 90%
the int pipe (0.60 int-instr per DRAM byte) is 20% over budget, so the kernel lands at ~19-20 us, not
15.4. If POPC turns out to be an XU-pipe (8-cycle) instruction (BUDGETS §6), add 128 x 8 / 4 = 256
SM-cycles per tile (64% of the 90% budget) and (a) is XU-bound at ~25 us. Register pressure at N = 32
(16 accumulators + 4 x 2 B fragments) is fine; the tensor pipe is not (B5).

### M1' (a') Register scatter by predicated selects (variant of M1, cost proportional to nnz)
Each lane loops over the set bits of its 8-position chunk: FLO (next bit) + 2 (clear it) + LDS.U16 + 1
(rank increment) + ISETP + 8 SEL (steer the value into one of 8 half-register slots) ~ 14 per nnz-lane; the
loop runs max-over-lanes of Binomial(8, p) iterations: ~3 at 90%, ~5.5 at 70%, ~7 at 50%. Per k-step-lane:
42 / 77 / 98 vs 52 for M1. Gains 20% at 90%, loses at <= 70%. Not pursued; recorded so it is not re-derived.

---------------------------------------------------------------------------------------------------------
## M2 (b) Gather SpMM on CUDA cores for tiny N ("row-per-lane sparse axpy, no reconstruction")

**Data path.** DRAM -> (cp.async staging or direct LDG.128, M13) -> registers: each lane owns ONE weight row
of the block's 128-row slab (4 warps x 32 rows) and walks its row's nonzeros in the k-tile: 64-bit row mask
(from the bitmap) + packed values. For each nonzero (value w at column k) it does y[row][0..N) += w x[k][0..N)
on CUDA cores with fp32 accumulators in registers. Nothing is ever expanded. The x k-slice is the only
shared operand; two placements:
* **M2-LDS**: x fp16, k-major [64][N] in smem; per nonzero one LDS.128 per 8 tokens (16 B = 8 fp16).
* **M2-SHFL**: k-tile 32; lane j holds x[k = j][0..N) in N/2 registers (loaded by one coalesced LDG.128 per
  lane per k-tile from L2, prefetched a tile ahead); per nonzero x[k] is fetched with N/2 SHFL from lane k.
  No shared memory for x at all; shuffles are conflict-free.

**SASS per nnz-lane (N = 8, fp32 accumulate):** FLO (highest set bit) + SHF + LOP3 (clear it) = 3 int;
LDS.U16 value + IADD (stream pointer) + HADD2.F32 (w -> fp32) = 1 LSU + 1 int + 1 fp; x: LEA + LDS.128 (M2-LDS)
or 4 SHFL (M2-SHFL); 8 HADD2.F32 conversions of x (fp) + 8 FFMA. **M2-LDS: 26 issue (5 int); M2-SHFL: 26
issue (5 int, 4 SHFL).** N = 1: 10; N = 32: 86 (16 SHFL, 32 cvt, 32 FFMA). Per warp-tile (128 x 64 slab):
trip x per-nnz + 12 (mask, base) + 50 overhead, trip = 64(1-p) with tile-balanced rows (M12), else
E[max of 32 Binomial(64, p)] = 40.3 / 26.8 / 11.4 at 50 / 70 / 90% (1.26x / 1.40x / 1.78x the balanced trip).
fp16-accumulate variant (HFMA2 with a pre-broadcast {w, w}): 3 + 3 + 4 SHFL + 4 HFMA2 = 14 per nnz-lane
at N = 8, but violates the protocol's fp32 accumulation unless partial sums are promoted every k-tile
(error ~ 64 products x 2^-11 relative; probably inside the 1e-2 tolerance; not assumed below).

**Shared traffic.** Value LDS.U16: lanes read their own row streams at bases nnz_row x 2 B apart -> ~3 wf.
M2-LDS x gather: 32 lanes x 16 B from random k rows (8 bank groups of 4) processed as 4 quarter-warps:
expected max load 2.4 per quarter -> **~9.6 wf per LDS.128** (the 7.5 used in a first pass was optimistic;
the ideal is 4). M2-SHFL: 0 wf for x; SHFL throughput ASSUMED 1 warp-SHFL / cycle / SM.

**Occupancy.** N = 8: ~44 regs (8 acc, 4 x-regs + 4 prefetch, mask 2, pointers), no smem beyond the value
staging (M13 removes even that) -> 10-12 blocks/SM; N = 32: 32 acc + 16 + 16 x-regs ~ 80 regs -> 6 blocks.

**Budget check (static, us), balanced rows:**
| | N = 1 | N = 8 | N = 32 |
|---|---|---|---|
| M2-LDS 50/70/90 | 56.8 / 36.6 / 16.4 dram | 56.8 / 36.6 / 16.4 dram but wf 1.09 / 1.02 / 0.78 (marginal L1) | 160 / 96 / 33 **L1-bound** (wf 2.8 / 2.6 / 2.0) |
| M2-SHFL 50/70/90 | 56.8 / 36.6 / 16.4 dram (issue 0.13-0.15) | 56.8 / 36.6 / 16.4 dram (issue 0.29-0.32, shfl 0.13-0.19) | 58.1 issue (1.02) / 36.6 (issue 0.97) / 16.4 (0.77) |
| M2-SHFL unbalanced | dram | dram (issue 0.40-0.46) | 72.7 / 49.1 / 22.2 issue-bound (1.28-1.35) |

**Attacks.** B1 (no per-position work: instructions scale with nnz, 24.5 M -> ~9 M at 90%), B2/B3 (no
block scan, no barrier per k-step except the staging handoff, no bank-conflicted 2-byte gathers), B5 (no
tensor pipe at all). It is the only mechanism whose cost at 90% is 3x UNDER every budget at N <= 8.

**Failure mode.** O(N) CUDA-core work per nonzero: issue-bound at N = 32 for s <= 70% (1.0-1.3x) and useless
beyond N ~ 48; L1-wavefront-bound in the LDS placement at N >= 8; load imbalance across lanes without M12
(1.26-1.78x issue, harmless at N <= 8, fatal at N = 32); the fp32 conversions are half the instructions
(16 of 26 at N = 8), so an fp16-accumulate variant or fp32 x in registers (2x SHFL, 0 cvt: same count)
cannot remove them, only the accuracy protocol can. Per-lane serial dependence (FLO -> LOP3 -> LDS ->
cvt -> FFMA chain ~60 cycles) needs >= 8 warps/SM to hide; occupancy is not a problem here.

---------------------------------------------------------------------------------------------------------
## M3 (c) "Compressed 2:4": <= 2 nonzeros per group of 4, bitmap-sized metadata, mma.sp operands decoded in registers

**Format.** Prune so every aligned group of 4 columns keeps <= 2 nonzeros (drops 0.95% / 3.6% / 7.6% /
18.75% of the nonzeros at 90 / 80 / 70 / 50%: at 50% this is ordinary 2:4). Store per group a 4-bit code
(1 b/w, same as the bitmap) that IS the mma.sp 2-bit index pair for the group, with the 6 unused ordered
codes signalling "1 nonzero" and "0 nonzeros" (count is decoded from the code: 4 int), plus packed fp16
values (16 b/nnz). Bytes per tile identical to the bitmap at every sparsity (BUDGETS §2), **not** 9 b/w.

**Data path.** DRAM -> smem staging (codes 512 B + values) -> registers holding the mma.sp.m16n8k32 A
operand (16 x 32 logical, 16 x 16 stored: 4 regs = 8 fp16 per lane) and the 32-bit metadata register. In
m16n8k32 the lane with lane%4 = q holds the two compressed slots of groups q and q + 4 of rows g = lane/4
and g + 8 (PTX ISA, mma.sp fragment layout; **the exact lane <-> group mapping and which lanes supply
metadata (the sparsity selector) must be read off the PTX ISA figures at implementation time; a different
mapping changes the shuffle counts below by +-4 per fragment, not the structure**).

**SASS per 16 x 32 fragment-lane (56 issue, 44 int, 8 SHFL, 8 LDS):** 4 groups x [SHF/LOP3 nibble extract
(1) + count from a 16-entry LUT in a 32-bit constant (SHF + LOP3 = 2) + 2 LDS.U16 values at ranks R, R+1
(2) + 2 SEL zero-fix for count < 2 (2) + 2 SHF/LOP3 placing the nibble in the metadata word (2)] = 36;
rank prefix across the 4 groups of the row held by the quad: 2 SHFL + 2 IADD per row = 8 (+4 for the
second group pair); metadata gather of the row's 8 nibbles into the selector lane: 2 SHFL + 2 LOP3 per
row = 8. Per warp-tile (2 fragments): 112 + 2 HMMA.SP + 4 ldmatrix.x2 (x, k32) + 30 row-base prefix (or 0
with M12) + 10 + 50 overhead = ~210 issue, ~145 int; **~840 issue, ~580 int per tile**, i.e. 55% of M1's
int count because each lane materialises 4 stored values instead of 8 positions per 16 x 16, and the 2:4
zero padding is done by the tensor core's metadata, not by SEL per position.

**Tensor pipe.** 8 HMMA.SP (k32) per tile at N <= 8, 32 at N = 32 = 256 SM-cycles = **64% of the 90%
budget (vs 129% for dense expansion: B5 solved)**. Sparse tensor core rate taken as 2x dense (same cycles
per instruction for k32 sparse as k16 dense; measured dense 32 cycles).

**Shared traffic.** 64 LDS.U16 gathers per tile (half of M1) at 2-3 wf -> 128-192 wf + 32-128 wf
ldmatrix (N 8-32) + staging: **~170 wf at 90%, N = 8; ~340 at N = 32** against 442.

**Occupancy.** ~72 regs (N = 8) / ~96 (N = 32): 7 / 5 blocks by registers; smem 7-13 KB: not binding.

**Budget check (static, us):** **56.8 / 36.6 / 16.4 dram-bound at every N** (90%, N = 32: issue 0.57, int
0.72, wf 0.77, tc 0.64). With M12: int 0.62.

**Attacks.** B1, B2, B3 as M1 does, plus B5 (tensor work halved) and B4's format cost (2:4's 9 b/w becomes
2.6 b/w at 90% while keeping mma.sp). It is the only mma-based mechanism that is DRAM-bound at 90% and
N = 32 in the static budget.

**Failure mode.** (1) The pattern constraint is a pruning-quality question (<= 2 of 4 at 70% removes 7.6%
of the nonzeros that unstructured pruning would keep; the weights agent must measure the perplexity delta;
at 50% it is simply 2:4). (2) Every resource is at 55-77% of budget at 90%: no slack for the latency
exposure the static model does not see; the Level-3 run (RANKING.md) is the arbiter. (3) mma.sp fragment
layout risk (above). (4) POPC-free by design (counts come from a LUT), so the XU uncertainty of M1 does not
apply, but the LUT SHF on a 64-bit constant is 2 int, not 1.

---------------------------------------------------------------------------------------------------------
## M4 (d) Delta / Rice / Elias-coded column indices decoded with bit-extract operations

**Format.** Per row (within a k-chunk) the gaps between consecutive nonzeros as Rice codes with parameter
k (unary quotient + k-bit remainder); optimal k = 0 / 1 / 3 at 50 / 70 / 90% giving 2.0 / 2.96 / 4.76 b/nnz
vs the bitmap's 2 / 3.33 / 10 b/nnz and the entropy 2.0 / 2.94 / 4.69. Plus per-row stream offsets per
tile (16-bit: 128 B per tile) since a lane cannot resume a row's variable-length stream at a k-split
boundary without them. Bytes per tile: 4672 / 2976 / 1127 + 128 vs bitmap 4612 / 2974 / 1335:
**+2% / 0% / -6% (-16% with 4-tile offset chunks).**

**Data path.** Same as M2 (row-per-lane) with the bit-stream decoder replacing FLO + clear. Per nnz-lane:
LOP3 (invert window) + FLO (count leading ones = quotient) + IADD (consume q + 1 bits) + SHF + LOP3
(remainder k bits) + IADD (bit position) + IADD (gap -> column) + amortised funnel-shift refill (SHF.L.U64,
~1) = **~9 int, serially dependent (~30 cycles per nnz per lane).** Replaces 3 -> +6 issue, +6 int per nnz.
Only compatible with per-lane sequential decoding (M2, M13), not with fragment-level expansion (M1, M3,
M10) which needs random access to ranks.

**Budget check (static, us, with M2-SHFL):** N <= 8: 58.3 / 37.4 / **14.7** (vs 56.8 / 36.6 / 16.4); N = 32:
62.0 / 37.7 / 14.7 (issue 1.06 / 1.01 / 0.92).

**Attacks.** DRAM bytes only (B6-level: the roofline itself), at 90%.

**Failure mode.** Worth <= 6-16% at >= 80% sparsity and nothing below; the stream offsets eat most of the
gain unless k-splits are coarse (4 tiles = 256 k per chunk); the serial decode chain (30 cycles per nnz)
needs >= 12 warps/SM to hide; a sequential per-lane stream cannot start mid-row without offsets, which is
why "one lane per full row" (no offsets at all) is not an option: it forces grid = M / 128 = 32 blocks (B4).

---------------------------------------------------------------------------------------------------------
## M5 (e) Hybrid per-tile format / decode path selected by tile density, with a tile-type stream

**Mechanism.** A 1-byte type per tile (0.002 b/w) selects dense fp16 / bitmap-M1 / compressed-2:4-M3 /
gather-M2 per tile; the branch is warp-uniform (1 ISETP + BRA per tile), the code paths coexist in the
kernel (each ~300 SASS = 5 KB; instruction cache not a concern at 3 paths, imc_miss only appeared in tiny
cuBLAS kernels).

**Where the bytes go.** For the bitmap family bytes are linear in nnz, so switching formats per tile saves
nothing: a tile denser than 94% (bitmap 1 + 16p > 16 b/w) is the only case where dense wins, and bitmap
vs Tiled-CSL vs CSR never changes the DRAM time by more than the index-coding margin (BUDGETS §2.1). The
hybrid's value is in the **decode path**: tiles with p > ~0.35 at N >= 16 are cheaper through M3 (fixed
per-position cost, tensor cores), tiles with p < ~0.2 through M2 (cost proportional to nnz, CUDA cores).

**When it matters.** For a uniform random mask the tile density has sd sqrt(p(1-p)/4096) = 0.0047 at p =
0.1: every tile is within +-0.01 of the mean and one path fits all. Real Wanda / magnitude masks have column
structure (outlier input channels are kept in nearly every row): if the weights agent finds a tile-density
spread with p90 / p10 > 2 the hybrid gains, otherwise it is a null mechanism. Example with a bimodal mask
(20% of tiles at p = 0.3, 80% at p = 0.05; mean 0.1) at N = 32: all-M2-SHFL costs issue 1.02 x on the dense
tiles and 0.4 x on the sparse ones -> time 0.2 x (0.3 / 0.1 bytes x 1.02 issue-bound) + 0.8 x (0.5 /
0.1 x 1.0 dram) relative... in absolute terms the hybrid saves ~10% of layer time vs the best single path.

**Attacks.** Nothing in the measured table directly; it is insurance against heterogeneous real masks.

**Failure mode.** Register allocation is the max over paths (M2 at N = 32 needs ~80, M3 ~96 -> occupancy
set by the worst path); per-tile type bytes and the branch are negligible; two paths with different smem
layouts need the union of their staging buffers.

---------------------------------------------------------------------------------------------------------
## M6 (f) Split-K + persistent blocks + cp.async depth from Little's law (occupancy fix)

**Mechanism.** (1) Choose the k-split count so that grid = 128 x (target blocks/SM) exactly (one wave, no
tail): 64 row-tiles x 8 splits = 512 for 4 blocks/SM, 16 splits = 1024 for 8 blocks/SM; persistent blocks
(grid = 128 x blocks/SM looping over work items) give the same without re-launch cost for other shapes
(M = 11008 -> 172 row-tiles). (2) Size the staging buffers to the format (values only: 2 x nnz x 2 B; at
90% 1.6 KB, at 50% 8 KB) instead of the 34 KB the bitmap kernel allocates (2 x 8 KB As + 2 x 8 KB Vs + Bs),
so 4-8 blocks fit. (3) Depth D from BUDGETS §4: D = 1 (double buffering) suffices for >= 2 blocks/SM at
every format if the next tile's loads are issued before this tile's decode; D >= 2-4 only for 1 block/SM
at <= 2.6 b/w.

**Cost.** Zero instructions. Split-K partial sums via atomicAdd on fp32 Y: 8-16 splits x M x N floats =
8 x 4096 x 32 x 4 B = 4 MB of atomics at N = 32 (fits L2; ~1-2 us at L2 atomic rates: measurable at the 15 us
scale, so 8 splits not 16 at N = 32, or a second-pass reduction).

**Predicted effect (Level-3 model, already in model_vs_ncu.md).** Bitmap kernel at 4 blocks/SM: 50% 75 ->
55.8 us (DRAM-bound), 90% 72 -> 45.8 us (still issue-bound: the expand is over budget). Our 2:4 kernel at
grid 512: 57.8 us vs cuSPARSELt 87 (B4). cuSPARSELt's own tile on all 128 SMs: 231 us (its 88 KB smem /
168 regs allow one block; one 4-warp block per SM is latency-bound).

**Attacks.** B2 (7.8 warps/SM -> 16-32), B4 (idle SMs). It is a prerequisite for M1 / M3 (which need the
smem reduction to get the blocks) and the entirety of the "2:4 done right" baseline.

**Failure mode.** Does not touch per-tile work: for the existing bitmap kernel at 90% it buys 1.6x of the
3.4x gap. More blocks also means more x re-reads from L2 (M9).

---------------------------------------------------------------------------------------------------------
## M7 (g) Warp-specialised producer / consumer with mbarrier (sm_89, no TMA)

**Mechanism.** One producer warp per block issues cp.async for an S-stage ring (values, masks/codes, x
slice) and signals each stage with `cp.async.mbarrier.arrive` on a per-stage mbarrier in smem (sm_80+);
4 consumer warps `mbarrier.try_wait` on "full", decode + mma / FFMA, then arrive on "empty". No
block-wide __syncthreads in the steady state; the producer runs ahead by S - 1 tiles regardless of how
long decode takes, so the per-block in-flight bytes are (S - 1) x tile bytes continuously (BUDGETS §4
duty-cycle problem removed).

**Cost.** Producer: ~15 instr per tile (addresses, 2-9 cp.async, arrive, try_wait on empty); consumers:
+3 per tile each (try_wait loop, arrive). ~27 per tile = 1.7% of the 90% issue budget. Registers: the
producer warp holds the kernel's full per-thread allocation (no setmaxnreg before sm_90): with 5 warps of
80 regs the block costs 400 x 32 regs -> 6 blocks/SM at 80 regs. smem ring: S x (tile + x): S = 4 at 90%,
N = 8: 4 x 2.3 KB = 9 KB; at 50%, N = 32: 4 x 8.7 KB = 35 KB -> 2 blocks/SM, which is exactly the regime
where specialisation is needed.

**Attacks.** B2's stall signature (long_scoreboard + wait at elig 0.3: the loads for tile t+1 are issued
and then nothing is in flight during the long expand of tile t), B4's "wait" stalls, and Tiled-CSL's
gmem2reg (32 predicated LDG + 32 predicated STS per warp-tile = 64 of its 570 instructions, B1: a
producer warp with cp.async issues ceil(nnz x 4 B / 512 B) = 3-16 instructions instead).

**Failure mode.** Fixes latency exposure only: if decode is over budget (M1 at 90%) the ring just fills.
mbarrier try_wait spinning costs issue slots when consumers are starved. With only 1-2 blocks/SM a
producer stall (L2 miss burst) stalls everything; S >= 4 recommended by the D >= 2.5 (loaded) row of
BUDGETS §4 for 1 block/SM at 90%.

---------------------------------------------------------------------------------------------------------
## M8 (h) Activation placement for N up to 32: smem vs L1 vs registers, and tall M-tiles

**Traffic.** The x k-slice is N x 128 B per tile per block; every block re-reads it from L2. At N = 32:
4 KB per tile per block = 512 blocks x 22 tiles x 4 KB = 45 MB per layer through L2 -> SM against 14.7 MB
of weights at 90% (3x the DRAM volume; at 15 us that is 3 TB/s of L2 read bandwidth, a real fraction of
the 4090's L2) and 32 wf per tile (7% of the 90% wavefront budget) plus 16 ldmatrix.x2 per warp-tile at
N = 32 (128 wf per tile = 29%).

**Options.**
1. **smem via cp.async + ldmatrix (current).** 1-2 cp.async per warp-tile, N x 128 B smem per stage, N/8
   ldmatrix.x2 per k-step per warp.
2. **L1 via LDG of B fragments (no smem for x).** Each lane loads its two 32-bit B-fragment words directly
   from token-major x (row n = lane/4, k = 2(lane%4) + {0,1} and +8): 2 LDG.32 per (k16, n8) fragment per
   lane, coalesced 128 B per k16 step per 8 tokens -> 1-2 wf, L1-resident after the first warp of the block
   touches it. 2x the issue of ldmatrix (8 vs 4 per k-step at N = 32 per n-fragment pair) but no cp.async,
   no Bs buffer (8 KB at N = 32: +1-2 blocks/SM), no barrier for x; the first touch is an L2 hit (260
   cycles) that must be prefetched a tile ahead into registers (4-16 regs).
3. **Registers via SHFL (M2-SHFL only).** k-tile 32, lane j holds x[k = j]; 1 LDG.128 per lane per k-tile.
4. **Tall M-tiles.** 128 or 256 rows per block: x traffic per weight byte halves / quarters (45 -> 11 MB),
   ldmatrix count per weight halves (one B fragment feeds 2 or 4 A fragments). Blocks per SM unchanged if
   k-splits double (M = 4096 / 256 = 16 row-tiles x 32 splits = 512). Cost: 2-4x the accumulators per
   warp (N = 32, 4 row-fragments: 64 fp32 acc per lane -> 128-reg kernels -> 4 blocks/SM) or 8 warps per block.

**Attacks.** The l2% column (37-40% at N = 32 for dense/Tiled-CSL, i.e. x re-reads are already a third of
L2 traffic at 8 KB tiles; at 1.3 KB tiles they dominate) and the mio_throttle stall at N = 32 (dense: 8.7%).

**Failure mode.** Option 2 at N = 32 costs 32 LDG per warp-tile = 128 issue per tile (8% of the 90% budget)
and a 260-cycle exposed latency per tile if not prefetched; option 4 costs registers and lowers the block
count for latency hiding; none of this matters at N <= 8 (x = 1 KB per tile: 1.2% of bytes, 2 wf).

---------------------------------------------------------------------------------------------------------
## M9 (h') Swapped-operand MMA: tokens as the M dimension, W^T expanded as the B fragment

**Mechanism.** mma m16n8k16 with A = x (16 tokens x k16, one ldmatrix.x4 per k-step shared by all weight
fragments of the warp) and B = W^T (k16 x 8 weight rows). The B fragment per lane is **4 values of ONE row**
(row n = lane/4 of the 8-row fragment, k = 2(lane%4) + {0,1} and +8): expanding it from the bitmap needs
one row mask and one row base per lane instead of two (M1), and the two column pairs are adjacent, so the
pair's two values sit at ranks R and R+1: one LDS.64 at (R & ~1) + funnel shift (SHF.R.U64) instead of two
LDS.U16 -> **gather wavefronts halve** (64 LDS.64 at ~1.5 wf vs 128 LDS.U16 at 2-3 wf per tile).

**SASS per k-step-lane:** 2 n-fragments (16 rows per warp) x [4 positions x 5 int (LOP3, POPC, LEA, LOP3.pred,
SEL) + 2 LDS.64 + 2 SHF + 2 PRMT] + 1 ldmatrix.x4 + 2 HMMA (per 16 tokens) = 59 issue, 48 int. Per
warp-tile: 236 + 15 (one row base) + 56 overhead = **~310 issue, ~230 int per warp-tile: same per-position
int cost as M1 (5 per position), 10% fewer issue slots, 60% fewer gather wavefronts.** HMMA: 8 per
warp-tile for N <= 16 (32 per tile: 2x M1 at N = 8, equal at N = 16), 64 at N = 32 (equal).

**Budget check (static, us):** 56.8 / 36.6 / **19.9 int-bound** (int 1.21) at N <= 16; N = 32: 21.1
tensor-bound (64 HMMA per tile, tc 1.29, same as M1) -- identical conclusion to M1: the int pipe at 90% is
the wall, and B5 applies at N = 32.

**Attacks.** M1's L1-wavefront pressure (0.70 -> 0.40 at 90%) and gives N = 16 at no extra tensor cost vs
N = 8; otherwise as M1.

**Failure mode.** As M1: int-pipe-bound at 90% (1.21), tensor-bound at N = 32 and 90%. Each warp owns only
16 weight rows -> for 64-row tiles 4 warps as now; at N <= 8 half of each HMMA's M rows are padding (the
tensor pipe is 32% busy at 90% rather than 16%: harmless).

---------------------------------------------------------------------------------------------------------
## M10 (i) 4-bit values + bitmap (sparse and quantised), decoded in registers

**Format.** bitmap 1 b/w + 4 b/nnz values (per-row fp16 scale per tile, 128 B) = 3.26 / 2.46 / 1.66 b/w at
50 / 70 / 90% (BUDGETS §2): rooflines 19.2 / 14.5 / 9.8 us, i.e. 2.6x / 2.3x / 1.6x fewer bytes than fp16
sparse and 1.3x / 1.7x / 2.6x fewer than dense int4 (4.25 b/w, 25 us).

**Decode per value.** Nibble at rank R: LDS.U8 (byte R/2) + SHF by 4(R & 1) + LOP3 mask = 3, or per pair:
LOP3 into 0x000F000F lanes OR 0x6400 6400 (magic exponent, one LOP3 with the 3-input LUT) + HFMA2 (x
scale, - 1024 x scale) = 2 per pair -> **+2.5-3 issue per value (+2.5 int) on top of the rank gather.**
No I2F (XU) anywhere.

**In the mma path (M1 + M10):** 32 positions x 9 = 288 + ... per warp-tile; int 1.28 / 1.70 / 2.52 of the
int4 budget at 50 / 70 / 90%: **int-bound at 26.3 us at every sparsity**: worse than fp16-bitmap M1 at 90%
(19.7) and than dense int4 (25). The fixed per-position cost cannot follow the bytes down.
**In the gather path (M2-SHFL + M10):** per nnz-lane 29 issue (7 int) at N = 8: N = 1: 20.5 / 15.5 / 10.4
dram-bound; **N = 8: 20.5 (issue 0.99!) / 15.5 (0.82) / 10.4 (0.49)**; N = 32: 60 / 36.5 / 13.0 issue-bound
(2.9 / 2.4 / 1.25).

**Attacks.** The roofline itself (bytes), and the conclusion of BUDGETS §2.3 that fp16 sparsity cannot beat
dense int4 below 78% sparsity: with int4 values, sparsity pays at every level (19 / 14.5 / 9.8 vs 25 us).

**Failure mode.** Model quality of joint sparse + 4-bit (a lit / weights-agent question: group scales per
64 k-tile row cost +0.25 b/w; per-row-per-layer scales are cheaper but coarser); at N = 32 the gather path
is 1.25-2.9x issue-bound and the mma path is int-bound, so there is no DRAM-bound int4-sparse kernel at
N = 32 in this design space: at N >= 16, int4 + sparse needs the tensor path with M3-style register decode
of int4 compressed-2:4 values (int budget at 90%: 506 vs M3's 580 int: 1.15x over) -- marginal, not modelled.

---------------------------------------------------------------------------------------------------------
## M11 (j) Row-balanced pruning: equal nnz per row per k-tile ("n:64 tile balance")

**Mechanism.** Constrain pruning so every row keeps exactly n = 64(1-s) nonzeros in every 64-column tile
(or per row over the whole row, which Wanda already does: it ranks per output row; magnitude pruning with a
global threshold does not). Per-tile balance makes (i) the val_off offset stream disappear (4 B/tile: 0.03
b/w, nothing in bytes, but one dependent load per tile that the kernels prefetch a tile ahead), (ii) the
row-base prefix in M1 / M3 / M9 disappear (30 instr per warp-tile = 120 per tile = 7.5% of the 90% issue
budget; M1 90%: 19.7 -> 18.1 us), (iii) the lane trip count in M2 exactly n instead of max-of-32 (1.26x /
1.40x / 1.78x fewer issue slots at 50 / 70 / 90%; at N = 32 the difference between 22 and 16.4 us at 90%),
(iv) staging buffers statically sized (exactly 2n x 64 B per tile), (v) M5 moot.

**Cost.** Zero instructions; a model-quality cost that is a pruning-method question ("n:64" is an N:M
pattern with M = 64; the lit agent should map VENOM / hierarchical N:M / Wanda-per-row here). Within a
64-k window the number of nonzeros a row would naturally keep is Binomial(64, p): forcing it to the mean
moves ~sd = 2.4 / 3.7 / 4.0 nonzeros per row-tile at 90 / 70 / 50% to other positions of the same row.

**Attacks.** Enabler for M2 at N >= 16 and the 7.5% of M1 / M3 / M9's issue budget at 90%.

**Failure mode.** None on the GPU side; if the accuracy cost of n:64 is non-trivial, the per-row (whole-K)
balance that Wanda gives for free recovers only (i) partially and none of (ii)-(iv).

---------------------------------------------------------------------------------------------------------
## M12 (k) Register-streamed per-row values: gmem2reg per lane with LDG.128 (no staging smem)

**Mechanism.** Variant of M2's data path: each lane streams its own row's packed values straight from
global memory with LDG.128 (8 fp16 or 16 int4 values per load) into a 2-deep register ring (8 regs),
extracting values with PRMT/SHF (+1 int per value) instead of LDS.U16 from a staged buffer. No cp.async,
no staging buffer, no barrier per tile at all (only the x prefetch). Each lane's stream is sequential, so
each 32 B sector it touches is used fully over two consecutive LDG.128 (L1/L2 hit for the second half):
DRAM bytes unchanged; L1 wavefronts: 32 lanes x 32 different lines = 32 wf per LDG.128 warp-instr, i.e.
4 wf per 8 nnz-lane-steps = 0.5 per nnz (vs 3 for the staged LDS.U16).

**Cost.** Per 8 values: 1 LDG.128 + 8 PRMT/SHF extracts (+1 int per nnz); latency 488-976 cycles per LDG
hidden by the 2-deep ring only if 8 nnz x ~26 instr x ~2 cycles ~ 400 cycles per load at N = 8 with 8+
warps -> marginal at N = 1 (8 x 10 x 2 = 160 cycles per load: needs a 4-6 deep ring = 16-24 regs).

**Attacks.** B2 (occupancy: zero smem -> 12 blocks/SM at 44 regs), the two barriers per tile of every
existing kernel (barrier stall 20% in dense; 0.7-1.4% in the sparse ones), Tiled-CSL's predicated 32-slot
gmem2reg (B1): here the per-lane ring has no predicates because the trip count is per lane.

**Failure mode.** Row streams start at per-row offsets (needs M11 or a per-row offset table of 16 bits per
row-tile = +128 B/tile = +9.6% bytes at 90%); the L1 wavefront count (32 per LDG.128) is 4x worse per byte
than coalesced cp.async (4 wf per 512 B) but still only 0.5 wf per nnz; DRAM sector efficiency depends on
L1/L2 keeping the half-used sectors for one more iteration (working set 32 lanes x 32 B x 16 warps = 16 KB:
fits).

---------------------------------------------------------------------------------------------------------
## M13 (k) Dismissed with numbers (so they are not re-derived)

* **Fragment zero-skipping** (skip the HMMA / expansion of an all-zero 16 x 16 fragment): P(256 positions all
  zero) = 0.9^256 = 2e-12 at 90% unstructured. Only structured masks can use it.
* **Column-union compaction for tensor cores** (for 16 rows, drop columns where all 16 are zero and feed a
  compacted B): at 90% the union of nonzero columns over 16 rows covers 1 - 0.9^16 = 81% of the columns ->
  19% fewer HMMA and B loads; the compaction itself costs a 64-bit OR across 16 lanes (4 SHFL + 4 LOP3) and a
  per-column rank for x (M1-style popc gather on x instead of W): more than it saves. For 8-row groups:
  57% of columns kept -> 43% saved, still less than mma.sp's 50% at a higher instruction cost.
* **L2-persistent bitmaps across decode steps**: the whole model's bitmaps are 1 b/w = 0.8 GB for 7B
  parameters; nothing persists across layers in a 72 MB L2.
* **Dense tile fallback above 94% density**: bitmap 1 + 16p exceeds 16 b/w only at p > 0.94; such tiles do
  not occur in 50-90% pruned layers.

---------------------------------------------------------------------------------------------------------
## Summary table (static bounds, us; measured bests: Tiled-CSL 104 / 61 / 33, bitmap 65 / 57 / 53)

| mechanism | N = 1: 50 / 70 / 90 | N = 8 | N = 32 | binding resource at 90% |
|---|---|---|---|---|
| M1 (a) fragment expansion | 56.8 / 36.6 / 19.7 | same | 56.8 / 36.6 / 21.1 | int 1.20; tensor 1.29 at N = 32 |
| M2-LDS (b) gather, x in smem | 56.8 / 36.6 / 16.4 | wf 1.09 / 1.02 / 0.78 (marginal) | 160 / 96 / 33 | L1 wavefronts (9.6 per LDS.128) |
| M2-SHFL (b) gather, x in regs | 56.8 / 36.6 / 16.4 | 56.8 / 36.6 / 16.4 | 58.1 / 36.6 / 16.4 | issue 0.77 (N = 32) |
| M3 (c) compressed 2:4 mma.sp | 56.8 / 36.6 / 16.4 | same | 56.8 / 36.6 / 16.4 | int 0.72, wf 0.77, tc 0.64 |
| M4 (d) + M2-SHFL | 58.3 / 37.4 / 14.7 | same | 62.0 / 37.7 / 14.7 | dram (bytes -16%) |
| M9 (h') swapped operand | 56.8 / 36.6 / 19.9 | same | 56.8 / 36.6 / ~21 | int 1.21 |
| M10 (i) + M2-SHFL | 20.5 / 15.5 / 10.4 | 20.5 / 15.5 / 10.4 | 60 / 36.5 / 13.0 | issue 0.99 at 50% N = 8 |
| M10 (i) + M1 | 26.3 / 26.3 / 26.3 | same | same | int 1.28-2.52 |
| M6 (f) on the existing bitmap kernel (Level 3) | 55.8 / - / 45.8 | | | issue (expand over budget) |
| M6 (f) on 2:4 padded (Level 3) | 57.8 at every sparsity | | | dram (9 b/w) |
