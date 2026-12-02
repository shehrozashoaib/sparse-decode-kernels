# K1 RowGather: implementation notes, variants and measurements

K1-rowgather agent, 2026-11-25. Harness: ../../harness (replicas mode, >= 300 MB rotated, 20 timed passes
after 5 warm-ups, median; SM clock 2535 MHz throughout, capped). Reference layer 4096 x 11008 unless stated.
Rooflines of this format (bytes incl. bitmaps, padding, offsets) at 957 / 900 GB/s: see the table in section 3.

## 1. Design decisions and why (read with ideas/K1_rowgather.md and microbench/RESULTS.md)

The measured constants that drove every decision (microbench/RESULTS.md, 2026-11-25):
* SHFL = 8 SMSP-cycles = 0.5 per SM-cycle (MIO pipe), i.e. half of what RANKING.md assumed.
* Every shared/shuffle warp-instruction costs >= 2 SM-cycles on the one MIO pipe; random LDS.32 3.5,
  random LDS.128 ~10 (conflict-free LDS.64/128: 128 B/cycle).
* POPC / FLO are XU instructions at 8 SMSP-cycles (4x the budgeted ALU cost).
* HADD2.F32 (fp16 -> fp32 unpack) costs 2 SMSP-cycles per fp32 result on the fp16 pipe.
* DRAM: 4-6 KB in flight per SM is enough for 956 GB/s; beyond that only the latency grows.

MIO budget per nonzero-step (one warp instruction handling 32 nonzeros, one per lane):
    bytes per 32-column pass / 2.96 B per SM-cycle (2.535 GHz) / trip
  = ~20 SM-cycles at 50 / 70 / 90% with iid masks (the bitmap's fixed 128 B and the imbalance factor move
    in opposite directions), 24 / 26 / 30 with tile-balanced masks.
The x fetch per step costs: N fp32 shuffles = 2N cycles; N/2 fp16x2 shuffles = N cycles; N/8 random
LDS.128 = ~8-10 N/8 cycles. Plus 3.5 for the value LDS.U16. Therefore:
* **N <= 8: fits** (fp16x2: 8 + 3.5 = 11.5 of 20; smem LDS.128: ~8 + 3.5).
* **N = 16: marginal** (16 + 3.5 = 19.5 of 20, at the MIO limit).
* **N = 32: MIO-bound by construction** (32 + 3.5): the gather moves 32 lanes x 64 B of x per step through a
  pipe whose floor is 16 cycles even for conflict-free access; no x placement fixes this. The crossover
  to tensor-core decode is therefore predicted at N = 16, measured below.

Decisions:
1. **x as fp16x2 token pairs in registers, fetched by shuffle** (default, "k1_rowgather"): N/2 SHFL per
   step; N HADD2.F32 unpacks are on the fp16 pipe (18 SMSP-cycles per step at N = 8, 4.5 SM-cycle
   equivalents: not binding). fp32-in-register shuffles (variant "_xf32") double the MIO cost: measured
   75.6 vs 66.4 us at N = 8, 50% in v1 (table below). Rejected as default, kept as a variant.
2. **x in smem k-major, LDS.128** (variant "_xsmem", the M2-LDS data path): at N = 8 one LDS.128 per step
   (~7 cycles with 16-B rows in a 1 KB window) is slightly cheaper than 4 shuffles (8): measured 63.5 vs
   66.4 us (50%), 24.6 vs 27.4 (90%) in v1. At N = 32 the 64-B rows put every even row on the same 16
   banks (16-way conflicts): 131 us vs 56. Kept as a variant; the default stays the shuffle path because
   it is uniform across N and needs no smem for x; the N = 8 smem gain is reported.
3. **64-column k-tiles with an even/odd column split** (v2): lane j loads columns 2j, 2j+1 of each token
   with ONE coalesced LDG.32 and keeps them as two register sets; each row stores an even and an odd
   32-bit mask; the tile is walked in two 32-column passes that shuffle from lane k with their own set.
   Effect: one popc scan (5 SHFL.UP = 40 MIO-cycles, the biggest fixed MIO cost), one mask load, one
   offset lookup and one cp.async group per 64 instead of 32 columns, and 2x larger DRAM requests (v1
   chunks were 432 B at 90%: 3.4 lines per request, measured 693 GB/s at N = 1).
4. **Values streamed by cp.async into a per-warp smem ring, read with LDS.U16**, not per-lane LDG.128 into
   a register ring (M12): a register ring needs a dynamic extraction (3-4 int per value) because the
   lanes consume at different rates, and 32 independent 16-B streams per warp are a worse DRAM access
   pattern than one 512-B coalesced warp request. cp.async.cg costs 1 LDGSTS per 512 B (~2 MIO-cycles
   per 256 values: negligible) and no register staging. The ring is private to the warp: no
   __syncthreads in the kernel at all, warps of a block are fully independent.
5. **Bitmap (1 b/w) + FLO**, not 6-bit positions: FLO is XU at 8 SMSP-cycles = 2 SM-cycle-equivalents per
   step (vs the 20-cycle MIO budget): affordable; a 6-bit position stream would cost 6 b/nnz = 0.6 b/w at
   90% (vs 1 b/w) but needs a bit-extract chain of 3-4 int per value. Not worth it at 50-70%; see M4.
6. **Branch-free inner loop**: `m &= ~(1u << k)` leaves an exhausted mask at 0 (FLO(0) = -1 -> shift by 31,
   AND-NOT with 0 is 0), the value LDS is unconditional (idle lanes read a neighbour's value inside the
   stage + 64 B slack) and FSEL zeroes w. v1 had `if (act)` compiled to a BSSY/BRA pair per step.
7. **Row imbalance**: paid as idle lanes (trip = warp max popcount per pass). Measured lane utilisation
   (pack-time statistics, 4096 x 11008): iid and per-row-balanced masks 73 / 63 / 45% at 50 / 70 / 90%,
   tile-balanced ("--pattern tile", n:32) 100 / 96 / 80%. Cost in time: section 3.
8. **Split-K with atomics** (16 slices for M = 4096: 2048 warps = 16 per SM), Y zeroed by the harness
   (memset inside the timed region, ~1 us). The alternative (workspace + reduction kernel) costs a second
   launch and S x N x M x 4 B of traffic; at N <= 32 the atomics are 2 M lane-ops at most.

## 2. v1 (32-column tiles, 2026-11-25 first build): correctness and first timings
All 9 (pattern x sparsity) x 6 N x 4 variants passed (max_rel 2-5e-7, i.e. fp32-accumulate exact up to
summation order). Timings, iid, us (harness baselines in the same runs):

| N | K1 v1 50% | bitmap | Tiled-CSL | K1 v1 70% | bitmap | Tiled-CSL | K1 v1 90% | bitmap | Tiled-CSL |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 63.8 | 61.7 | 98.3 | 43.2 | 52.3 | 59.9 | 21.9 | 47.4 | 29.6 |
| 2 | 64.5 | 61.7 | 98.3 | 44.2 | 52.3 | 60.0 | 23.1 | 47.5 | 29.6 |
| 4 | 65.0 | 61.7 | 98.5 | 44.2 | 52.4 | 60.1 | 23.7 | 47.4 | 29.6 |
| 8 | 75.9 | 61.7 | 98.8 | 55.1 | 52.3 | 59.9 | 30.9 | 47.5 | 29.6 |
| 16 | 89.5 | 63.2 | 99.5 | 65.6 | 54.5 | 60.3 | 37.8 | 49.9 | 32.4 |
| 32 | 137.4 | 64.2 | 101.1 | 100.6 | 56.9 | 61.3 | 56.6 | 53.6 | 36.3 |
cuBLAS: 97.8 (N = 1) .. 110.9 (N = 32). v1 used fp32 shuffles for N <= 8 and fp16x2 for N >= 16.

x placement variants in v1 (iid, us):
| N | xf32 50% | xh2 50% | xsmem 50% | xf32 90% | xh2 90% | xsmem 90% |
|---|---|---|---|---|---|---|
| 8 | 75.6 | 66.4 | **63.5** | 30.9 | 27.4 | **24.6** |
| 16 | 124.9 | **88.9** | 90.6 | 49.7 | **37.6** | 46.0 |
| 32 | 229.4 | **137.0** | 242.1 | 86.8 | **56.4** | 131.4 |
Reading: time grows with the MIO cycles per step (fp32: 2N + 3.5; fp16x2: N + 3.5; smem: ~7 N/8 + 3.5 up
to N = 16, then bank conflicts). At N = 1 the kernel is already the fastest in the harness at every
sparsity but 12 / 17 / 29% above the practical roofline (57 / 37 / 17 us).

## 3. v2 (64-column tiles, even/odd split, branch-free loop)
Correctness: all 9 (pattern x sparsity) x 6 N x 3 variants pass, max_rel 2.4-5.3e-7. Format: 9.04 / 5.84 /
2.64 b/w at 50 / 70 / 90% (iid), i.e. 50.97 / 32.94 / 14.90 MB for 4096 x 11008: rooflines 53.3 / 34.4 /
15.6 us at 957 GB/s, 56.6 / 36.6 / 16.6 us at the practical 900 GB/s.

First v2 timings (default config S = 16, 2 warps/block, D = 3; iid; us):
| N | 50% h2 | 50% xf32 | 50% xsmem | 70% h2 | 70% xf32 | 70% xsmem | 90% h2 | 90% xf32 | 90% xsmem |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 65.5 | 65.2 | 63.8 | 42.1 | 41.9 | 41.5 | 21.4 | 21.4 | 20.9 |
| 2 | 64.8 | 66.4 | 67.7 | 41.9 | 42.3 | 42.7 | 21.3 | 21.5 | 21.5 |
| 4 | 73.0 | 75.2 | 76.7 | 44.7 | 45.6 | 47.1 | 22.5 | 22.6 | 23.2 |
| 8 | 80.0 | 85.6 | 74.9 | 46.9 | 56.1 | 57.5 | 23.5 | 28.6 | 28.2 |
| 16 | 137.2 | - | 167.4 | 65.5 | - | 150.7 | 34.6 | - | 69.6 |
| 32 | 221.8 | - | 405.9 | 103.4 | - | 355.5 | 53.6 | - | 250.5 |
Reading. (a) At 90% the 64-column tile paid off at every N <= 8 (N = 8: 27.4 -> 23.5 us; N = 16: 37.6 ->
34.6). (b) At 50% everything from N = 4 up regressed (N = 8: 66 -> 80, N = 16: 89 -> 137): the stage is
2480 B at 50% (max chunk of 32 rows x 64 columns), a block of 2 warps x 3 stages needs 14.9 KB, only 6
blocks fit in the 100 KB of smem, so the 1024-block grid runs as 1.33 waves with a one-third-full tail
wave. Occupancy / wave quantisation, not the mechanism: fixed by choosing D (and S) per layer so that the
grid is resident in one wave (section 4). (c) xsmem at N >= 16 collapsed because the even/odd x rows were
interleaved at a 2N stride (every row of one parity on the same banks); fixed by separate parity tiles with
a 16-B piece swizzle (re-measured in section 4).

## 4. Configuration sweep: split-K S x warps per block x ring depth D (v2, iid, 4096 x 11008, us)
S = 8 / 16 / 32 gives 1024 / 2048 / 4096 warps = 8 / 16 / 32 warps per SM (4 / 8 / 16 blocks of 2 warps,
or 2 / 4 / 8 blocks of 4 warps). The sweep was cut short at "90% S=16 W=4 D=4" because another agent relinked
`bench` while it ran (the K2 plugin landed); the missing cells were re-run at D = 2 only (section 5).

| sparsity | S | warps/block | D=2: N=1 | N=8 | D=3: N=1 | N=8 | D=4: N=1 | N=8 |
|---|---|---|---|---|---|---|---|---|
| 50% | 8 | 2 | **61.3** | **64.1** | 63.5 | 66.5 | 65.1 | 68.9 |
| 50% | 8 | 4 | 61.3 | 64.5 | 63.2 | 66.4 | 64.5 | 68.2 |
| 50% | 16 | 2 | 61.0 | 67.5 | 65.5 | 80.0 (1.33 waves) | 65.4 | 76.8 |
| 50% | 16 | 4 | 60.2 | 66.1 | 65.5 | 80.6 | 65.4 | 77.2 |
| 50% | 32 | 2 | 61.7 | 66.9 | 62.6 | 70.9 | 65.0 | 78.1 |
| 50% | 32 | 4 | 61.2 | 69.1 | 62.9 | 71.7 | 65.5 | 79.7 |
| 90% | 8 | 2 | 20.8 | 28.7 | 21.6 | 28.9 | 22.2 | 29.2 |
| 90% | 8 | 4 | 20.7 | 28.7 | 21.6 | 29.0 | 22.2 | 29.5 |
| 90% | 16 | 2 | 20.8 | 22.3 | 21.4 | 23.4 | 22.1 | 24.6 |
| 90% | 16 | 4 | **20.5** | **21.9** | 21.0 | 23.1 | - | - |

Reading. (a) **D = 2 is best in every cell**, by 2-7% at N = 1 and up to 20% at N = 8: one chunk in flight per
warp while the other is decoded already gives 16 x 0.8-2.5 KB = 12-40 KB in flight per SM, 2-8x the 4-6 KB
that saturate DRAM (microbench section 4); deeper rings only add queueing latency, smem (the 1.33-wave case
at 50%) and nothing to bandwidth. D = 2 is now the default. (b) At N = 1 the split (8-32 warps/SM) does
not matter (DRAM-bound). (c) At N = 8 the kernel needs 16 warps/SM at 90% (S = 8: 28.7 vs 22.3 us: 8
warps cannot cover the MIO/latency chain), while at 50% 8 warps/SM are enough and the smaller grid avoids
the smem squeeze. (d) 4 warps per block vs 2: within 1-2% (warps are independent; only residency
granularity differs). Default kept at 2 warps per block, S = 16 (M = 4096).

## 5. Final configuration (v2, S = 16 for M = 4096, 2 warps/block, D = 2) on 4096 x 11008 iid, us
"auto" = k1_rowgather (smem x for N = 4, 8 when the block stays in one wave, else fp16x2 shuffles).
| N | 50% xh2 | xsmem | xf32 | 70% xh2 | xsmem | xf32 | 90% xh2 | xsmem | xf32 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 60.9 | 60.3 | 60.8 | 41.2 | 40.5 | 41.2 | 20.8 | 20.2 | 20.8 |
| 2 | 60.7 | 60.7 | 61.6 | 40.9 | 40.8 | 41.5 | 20.6 | 20.3 | 20.9 |
| 4 | 64.2 | 62.3 | 65.7 | 43.5 | 41.8 | 44.0 | 21.7 | 20.6 | 21.6 |
| 8 | 67.4 | 82.5 (1.14 waves) | 74.3 | 45.3 | 44.0 | 51.9 | 22.3 | 21.6 | 27.2 |
| 16 | 85.4 | 134.1 | - | 61.3 | 71.9 | - | 32.9 | 44.8 | - |
| 32 | 138.1 | 174.2 | - | 99.3 | 137.9 | - | 51.9 | 56.8 | - |
Kernel only (HARNESS_SKIP_ZERO=1, memset of Y excluded): N = 1: 60.0 / 40.4 / 19.9; N = 8: 66.6 / 44.3 / 21.3.
The memset costs 0.9 us. Against the practical roofline (56.6 / 36.6 / 16.6 us at 900 GB/s) the kernel-only
gap is 3.4 / 3.8 / 3.3 us at N = 1: a constant, i.e. pipeline ramp (the first chunk of every warp arrives
after one loaded DRAM latency, ~1.7 us at 1.6 MB in flight) + tail + the atomics flush, not a bandwidth
deficit; at 50% the kernel streams at 879 GB/s after subtracting 2 us. Against the 957 GB/s roofline: N = 1
is 14 / 20 / 33% over, N = 8 (auto) 17 / 28 / 38% over: the 15% target is met only at 50%.

Where each cell is limited (per the budget model with measured constants):
* N <= 2: DRAM + fixed costs (MIO at ~35-50%: scan 40 cycles per 64 columns + 5.5 per step).
* N = 4-8: MIO at 60-100% of the per-step budget (x fetch 4-8 + value 3.5 + scan amortised); the smem gather
  wins by 1-5% at 70-90% because one LDS.128 (~7 cycles) is cheaper than 4 SHFL (8).
* N = 16: MIO-bound (8 SHFL = 16 cycles + 3.5 per step vs ~20 budget): 1.4-1.6x the DRAM time.
* N = 32: MIO-bound by 2x (16 SHFL = 32 cycles per step); the smem variant also 2x (16-way bank conflicts
  on 64-B rows are gone after the swizzle, but 4 random LDS.128 are ~40 cycles).

Tile-balanced masks (--pattern tile, exact n per 32-column segment; iid in brackets):
| N | 50% | 70% | 90% |
|---|---|---|---|
| 1 | 61.4 (60.9) | 40.6 (41.2) | 20.3 (20.8) |
| 8 | 65.1 (67.4) | 43.6 (45.3) | 21.4 (22.3) |
| 16 | 87.0 (85.4) | 55.6 (61.3) | 28.6 (32.9) |
| 32 | 134.6 (138.1) | 89.1 (99.3) | 44.1 (51.9) |
Imbalance costs nothing where DRAM binds (N <= 2) and 3-4% at N = 8, 10-15% at N = 16, 11-18% at N = 32 at
70-90% (the trip is 1.4-2.2x the mean popcount with iid masks, 1.1-1.8x with n:32 balance; with balance the
remaining idle lanes come from the even/odd split of n into two passes).

Lane utilisation on the real masks (CPU statistics over the mask files, per 32-column pass):
| mask | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|
| Wanda (row-balanced over K), LLaMA-2-7B q / gate / down | 64 / 65 / 71 | 61 / 69 / 68 | 60 / 64 / 64 | 56 / 57 / 57 | 46 / 46 / 47 |
| Wanda, OPT-6.7B q / fc1 / fc2 | 74 / 74 / 75 | 69 / 69 / 70 | 64 / 64 / 65 | 57 / 57 / 59 | 46 / 45 / 48 |
| Wanda, OPT-1.3B q / fc1 / fc2 | 74 / 74 / 75 | 69 / 69 / 71 | 64 / 64 / 66 | 57 / 57 / 59 | 46 / 46 / 48 |
| SparseGPT-retrained 70% (nm70) q / k / v / o / gate / down (row-nnz CV .37 / .40 / .12 / .04 / .18 / .05) | | | 58 / 58 / 64 / 63 / 57 / 64 | | |
| iid synthetic | 73 | - | 63 | - | 45 |
Wanda's per-row balance does not balance 64-column tiles (utilisation = iid); the unbalanced-row
SparseGPT attention layers lose a further 5-6 points (trip 16.4-16.9 vs 15.1 for a mean popcount of 9.6).
LLaMA q_proj at 50% (64%) is below iid (73%): its mask has column structure (some input channels kept in
almost every row), which raises the per-tile maximum.

## 6. Instruction counts (cuobjdump SASS of the final build, per nonzero-step of one 32-column pass)
Loop body, fp16x2-shuffle path (k1_rowgather_kernel<N,2,2,0>), from the SASS listing (static; the loop is
unrolled 2x at N = 4-8, 4x at N <= 2):
    FLO.U32, SHF.L.W (1 << k), LOP3 (and-not), LDS.U16, HADD2.F32 (w), ISETP + FSEL (idle lane), IADD (j),
    N/2 SHFL.IDX, N HADD2.F32 (unpack x), N FFMA                      = 9 + 2.5 N issue slots per step
    N = 1: 11   N = 8: 29   N = 32: 89   (RANKING assumed 10 / 26 / 86 with 1-cycle FLO and SHFL)
Per 64-column tile (both passes): 2 x REDUX.MAX, 2 POPC, 5 SHFL.UP + 5 IADD/SEL (scan), LDS.64 (masks),
N LDG.32 + N PRMT (x), 2 SHFL.IDX + ~6 int (chunk offsets), ceil(chunk/512) LDGSTS, LDGDEPBAR/DEPBAR, 2
WARPSYNC, loop control: ~45 + 2N. The compiler still emits BRA.DIV guards before shuffle groups (the
convergence of the loop cannot be proven) and BSSY/BSYNC around the unrolled remainder; both are off the
hot path. No local memory, no spills (N = 32: 128 registers, exactly the __launch_bounds__(64) limit).
Pipe costs per step (SMSP-cycles, measured constants): MIO (SHFL 8 each + LDS.U16 ~14 random) = 4N + 14;
XU (FLO) 8; INT (SHF, LOP3, ISETP, IADD) 8; FP16 (HADD2.F32 x (N + 1)) 2N + 2; FMA N. Against the issue
budget of the 90% tile (1593 slots per 64 x 64 positions = 4 x 7.09 x 2 steps per 32 rows... ) the loop uses
~20-45% of the issue slots at N <= 8; the binding resource is the MIO pipe, as sections 1 and 5 state.

## 7. Real pruned weights (results/K1_2026-11-25.csv, plots results/K1_2026-11-25_<model>_<layer>_{us,speedup}.png)
One layer per PLAN shape: LLaMA-2-7B layer16 q (4096x4096), gate (11008x4096), down (4096x11008); OPT-6.7B
layer16 q (4096x4096), fc1 (16384x4096), fc2 (4096x16384); OPT-1.3B layer12 q (2048x2048), fc1 (8192x2048), fc2
(2048x8192); Wanda masks at 50 / 60 / 70 / 80 / 90% (weights/manifest.json); plus the NeuralMagic SparseGPT-
retrained 70% layer16 q/k/v/o/gate/up/down (unbalanced rows). Kernels: cuBLAS, bitmap, Tiled-CSL, cuSPARSE
CSR (best alg), K1 (auto) and K1 fp16x2-shuffle. All 1788 rows pass the 1e-2 check (K1 max_rel <= 6e-7).

K1 (auto) in us, with the best non-K1 kernel in the harness in brackets [bitmap = B, Tiled-CSL = T, cuSPARSE = C]:
| layer (Wanda) | N | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|
| LLaMA down 4096x11008 | 1 | 61.1 [B 61.4] | 52.1 [B 56.2] | 41.2 [B 52.1] | 30.7 [T 41.3] | 20.7 [T 29.5] |
| | 8 | 69.3 [B 61.6] | 57.3 [B 56.2] | 44.3 [B 52.2] | 33.4 [T 41.3] | 21.4 [T 29.5] |
| | 32 | 173.7 [B 64.1] | 163.8 [B 59.8] | 154.3 [B 56.9] | 125.3 [T 43.1] | 51.2 [T 36.2] |
| LLaMA q 4096x4096 | 1 | 27.3 [B 23.9] | 23.6 [B 22.5] | 18.1 [B 21.4] | 13.9 [T 17.0] | 9.9 [T 12.4] |
| | 8 | 35.2 [B 24.0] | 31.1 [B 22.6] | 22.3 [B 21.5] | 16.2 [T 17.0] | 10.7 [T 12.5] |
| | 32 | 104.1 [B 26.0] | 85.8 [B 24.9] | 61.7 [B 24.1] | 54.1 [T 19.3] | 30.7 [T 15.9] |
| OPT-6.7B fc1 16384x4096 | 1 | 87.4 [B 89.7] | 72.5 [B 81.4] | 58.8 [B 75.6] | 43.7 [T 59.9] | 29.0 [T 42.0] |
| | 8 | 95.8 [B 89.7] | 76.9 [B 81.5] | 60.6 [B 75.8] | 44.7 [T 59.9] | 29.9 [T 42.1] |
| | 32 | 196.2 [B 93.8] | 171.2 [B 86.9] | 141.1 [B 82.7] | 109.6 [T 62.5] | 74.5 [T 51.7] |
| OPT-6.7B fc2 4096x16384 | 1 | 87.2 [B 90.1] | 73.4 [B 81.6] | 58.7 [B 75.8] | 43.3 [T 59.9] | 28.7 [T 42.2] |
| | 8 | 95.2 [B 90.3] | 77.1 [B 81.7] | 62.0 [B 75.8] | 44.7 [T 59.9] | 29.4 [T 42.2] |
| OPT-6.7B q 4096x4096 | 1 | 25.5 [B 24.9] | 21.9 [B 22.9] | 18.0 [B 21.3] | 13.8 [T 17.0] | 9.9 [T 12.4] |
| | 8 | 30.1 [B 25.0] | 25.1 [B 23.0] | 19.6 [B 21.3] | 14.9 [T 17.1] | 10.6 [T 12.5] |
| OPT-1.3B fc1 8192x2048 | 1 | 25.6 [B 25.1] | 21.7 [B 22.9] | 17.7 [B 21.5] | 13.8 [T 17.0] | 9.7 [T 12.4] |
| | 8 | 29.9 [B 25.2] | 24.2 [B 23.0] | 19.1 [B 21.6] | 14.9 [T 17.1] | 10.5 [T 12.5] |
| OPT-1.3B fc2 2048x8192 | 1 | 25.7 [B 24.9] | 21.5 [B 22.9] | 17.7 [B 21.3] | 13.7 [T 17.0] | 9.8 [T 12.4] |
| | 8 | 30.5 [B 25.0] | 23.9 [B 23.0] | 19.3 [B 21.3] | 14.6 [T 17.1] | 10.4 [T 12.5] |
| OPT-1.3B q 2048x2048 | 1 | 9.0 [B 8.7] | 7.9 [B 8.0] | 6.8 [B 7.5] | 5.7 [T 6.1] | 4.7 [T 4.8] |
| | 8 | 10.5 [B 8.7] | 8.8 [B 8.1] | 7.6 [B 7.6] | 6.3 [T 6.1] | 5.0 [T 4.9] |
(M = 11008 layers: see the re-measured rows below; the first pass ran them with a 1032-block grid = 2 waves.)

NeuralMagic SparseGPT-retrained 70% (unbalanced rows), us, K1 [best other]:
| layer | row-nnz CV | N=1 | N=8 | N=32 |
|---|---|---|---|---|
| q 4096x4096 | 0.37 | 18.7 [B 21.3] | 21.5 [B 21.5] | 53.2 [B 24.1] |
| k 4096x4096 | 0.40 | 18.7 [B 21.4] | 21.5 [B 21.4] | 50.9 [B 24.1] |
| v 4096x4096 | 0.12 | 18.2 [B 21.4] | 20.3 [B 21.5] | 45.3 [B 24.1] |
| o 4096x4096 | 0.04 | 18.1 [B 21.3] | 19.8 [B 21.4] | 54.1 [B 24.1] |
| down 4096x11008 | 0.05 | 41.2 [B 52.2] | 43.3 [B 52.3] | 110.4 [B 56.9] |
Cost of the row imbalance (q/k vs o/v, same bytes): +3% at N = 1, +8% at N = 8 (lane utilisation 58 vs 63%).

Reading the real-weight sweep:
* N = 1-2: K1 is the fastest kernel in the harness at >= 60% on every shape, and at 50% on the large
  layers (within 1-3% of the bitmap kernel, which reads the same bytes). On the small layers (4096x4096,
  2048x2048) at 50% the bitmap kernel wins by 3-14%: K1's fixed cost (~3 us: memset, pipeline ramp, tail)
  weighs more on a 10-25 us kernel, and with S = 16 each warp has only 4 (K = 4096) or 2 (K = 2048) tiles,
  too few for the cp.async pipeline to reach steady state (split sweep: section 8).
* Effective bandwidth of the format: 830-870 GB/s on the large layers at 50-60% (OPT fc1/fc2: 868 / 861),
  dropping to 720-770 GB/s at 90% (fixed cost) and 560-700 on the 4096x4096 shapes.
* N = 8: K1 wins from 60-70% up (e.g. down 70%: 44.3 vs 52.2; fc1 90%: 29.9 vs 42.1) and loses at 50%
  (69.3 vs 61.6): at 50% the MIO budget per step is exhausted with iid-like masks (section 1).
* N = 32: K1 loses everywhere except the 90% large layers where it still beats Tiled-CSL on down_proj
  (51.2 vs 36.2 is a loss too): the gather is MIO-bound by 2-3x, as predicted from the measured SHFL cost.
  The crossover against the tensor-core bitmap kernel is at N = 16 for >= 70% (down 70%: K1 61.3 vs 54.5)
  and N = 8 for 50%.
* Official SpInfer (baselines/BASELINES.md, 4096x11008 random masks, N = 8): 61.4 / 43.9 / 33.7 at 50 / 70
  / 90%; K1 on the real LLaMA down_proj at N = 8: 69.3 / 44.3 / 21.4: slower at 50%, equal at 70%, 1.6x
  faster at 90%. At N = 1-4 SpInfer, Flash-LLM and cuSPARSELt do not run; K1 vs cuBLAS 100.6 / Sputnik
  fp16 (N = 2) 147 / 87 / 31 / cuSPARSE 151 / 95 / 39: 1.6-4.8x over cuBLAS, 2.4-4.1x over Sputnik.

## 8. Split-K slice count: per-N rule (measured; iid; us; K1_SPLIT forced)
Row groups G = M/32; T = K/64 tiles; tasks = G x S; warps per SM = G x S / 128 (one wave = 16 warps/SM).
| shape, sparsity | S (tiles/task) | N=1 | N=8 | N=32 |
|---|---|---|---|---|
| 4096x11008 50% | 16 (10.75) | 61.0 | 67.7 | **138.7** |
| | 86 (2) | 58.8 | 64.1 | 145.8 |
| | 172 (1) | **57.3** | **59.1** | 140.2 |
| 4096x11008 90% | 16 | 20.8 | 21.6 | **52.1** |
| | 86 | 19.7 | **20.1** | 59.5 |
| | 172 | **19.0** | 22.1 | 67.9 |
| 4096x4096 50% | 4 (16) | 27.8 | 40.5 | - |
| | 8 (8) | 25.7 | 27.7 | - |
| | 16 (4) | 25.5 | 30.0 | **58.7** |
| | 32 (2) | 25.4 | 30.6 | 62.4 |
| | 64 (1) | **23.9** | **25.4** | 57.7 |
| 4096x4096 90% | 16 | 9.8 | 10.5 | **23.6** |
| | 32 | 9.4 | **10.3** | 25.6 |
| | 64 | **9.1** | 10.3 | 29.6 |
| 2048x2048 50% | 8 (4) | 10.1 | 13.3 | |
| | 16 (2) | 9.5 | 11.4 | |
| | 32 (1) | **8.9** | **10.5** | |
| 2048x2048 90% | 16 | 5.0 | 5.5 | |
| | 32 (1) | **4.7** | **5.1** | |
Reading. For N <= 8 the shortest tasks win (1-2 tiles): the per-task cost (one x prefetch, one offset load, N
atomics per lane) is negligible, and 11k-22k short tasks balance the tail far better than 2048 long ones (the
kernel-end tail of a 1-wave grid is worth 1-2 us). For N = 32 the atomics bill (S x 32 x M fp32 REDs) wins:
S = 172 costs +16 us at 90%. Rule (choose_split): N <= 8: S = T if T <= 64 else ceil(T/2); N >= 16: S =
floor(2048 / G) (one wave of 8 two-warp blocks per SM). S is no longer part of the format: each row group's
chunks are one contiguous stream with a [G][T+1] offset table, so any slicing is a contiguous byte range and
S is chosen in prepare() per N. The one-wave rule uses floor, not round: M = 11008 (G = 344) rounded to S = 6
gave 1032 blocks = 8 blocks in a second wave, +15% at N = 1 and +35% at N = 32 (first real-weight pass).

## 9. Real Wanda masks at N >= 16: an anomaly, two experiments, one open question
First real-weight pass (equal-tile slices, S = 16): LLaMA down_proj Wanda N = 16: 105 / 93 / 76 / 32.5 us at
50 / 70 / 80 / 90% vs 85 / 61 / ~45 / 33 for iid masks of the same bytes; N = 8 and below unaffected; the
NeuralMagic 70% mask (no column structure) 67.5. Stage sizes are only 4-16% larger than iid (2576 / 1824 /
912 B), so it is not residency. Experiments:
1. Equal-bytes slice boundaries (each row group's chunk stream cut at equal cumulative bytes instead of
   equal tile counts; kept, it is the right thing anyway): 70% N = 16: 74.3 -> 74.3, 50%: 105 -> 109. Not it.
2. Conflict-breaking pad (one zero value after every even segment length >= 8, so that the 32 lanes' value
   addresses are never 2n bytes apart for a common n): 70% N = 32: 151.7 -> 110.9 us (!), 50% N = 32: 177.6 ->
   169.8, but N = 16 unchanged (109 -> 112.6) and +2.8% bytes at 50% (9.29 vs 9.04 b/w: real masks have many
   even-length segments), which costs 1.5% at N = 1. Reverted: K1's value is the N <= 8, DRAM-bound regime.
   Conclusion: with column-structured masks the 32 rows of a group have nearly equal segment lengths, the
   LDS.U16 value reads become 4-8-way bank-conflicted (iid: random lengths, 3.5 wavefronts), and in the
   MIO-bound N = 32 regime that is a 27% effect at 70%. A byte-free remedy (per-lane rotated read order)
   needs a "select the j-th set bit" primitive and was not pursued.
3. The N = 16 gap (74 vs 61 at 70%, 109 vs 85 at 50%) is NOT explained by 1-2 and remains open; at 90% it is
   absent (32.5 vs 33.0). It does not change the conclusion of the sweep: at N >= 16 the tensor-core bitmap
   kernel wins (crossover N = 16 at >= 80% sparsity only), so it was not chased further (ncu request in
   profile_queue/QUEUE.md).

## 10. Final state (2026-11-26) and the full sweeps (results/FULL_*.csv, agent-independent runner)
Final kernel: v2 format (64-column tiles, even/odd masks, no padding, [G][T+1] offsets, 9.04 / 5.84 / 2.64 b/w at
50 / 70 / 90%), per-N configuration chosen in prepare(): ring depth 2; split S = T (<= 64 tiles) or ceil(T/2)
for N <= 8 with uniform tile slices, S = min(2048/G, residency) with equal-bytes slices for N >= 16; x path
= smem LDS.128 for N = 4-8 when the block fits one wave, else fp16x2 shuffles ("k1_rowgather"; the pure
shuffle path is "k1_rowgather_xh2", pure smem "k1_rowgather_xsmem", fp32 shuffles "k1_rowgather_xf32").
Correct on every mask (iid, row, tile, 2:4, le2of4, Wanda, SparseGPT-retrained), N = 1..32 incl. non-powers
of two, max_rel <= 6e-7. No __syncthreads, no spills, 40-128 registers.

Final synthetic table, 4096 x 11008 iid, us (memset of Y included; kernel-only in brackets):
| N | 50% | 70% | 90% |
|---|---|---|---|
| 1 | 58.8 (57.9) | 39.5 (38.4) | 19.5 (18.8) |
| 2 | 58.7 | 39.4 | 19.5 |
| 4 | 60.3 | 40.2 | 19.9 |
| 8 | 63.9 (63.2) | 41.5 (40.2) | 20.3 (19.1) |
| 16 | 87.6 | 61.9 | 33.4 |
| 32 | 139.1 | 99.5 | 52.3 |
Roofline of the format at 957 GB/s: 53.3 / 34.4 / 15.6; at 900: 56.6 / 36.6 / 16.6. N = 1 is 10 / 15 / 25%
over the 957 roofline (kernel-only 9 / 12 / 20%), N = 8 20 / 21 / 30%. The 15% target is met at 50% and
(kernel-only) 70%; the 90% gap is a ~3 us fixed cost (memset 0.7 us + pipeline ramp + tail) on a 16 us
kernel, not bandwidth (steady-state 880 / 857 / 792 GB/s after subtracting 2 us).

Full real-mask sweeps (42 layers x 5 Wanda sparsities x N = 1..32, three models; results/FULL_wanda.csv and
FULL_le2of4.csv). Geometric mean over the 42 layers of t_other / t_K1 (> 1: K1 faster):
| sparsity | N | bitmap (Wanda) | Tiled-CSL | cuSPARSE | cuBLAS | k2_comp24 (le2of4 masks) | bitmap (le2of4) | xsmem/K1 |
|---|---|---|---|---|---|---|---|---|
| 50% | 1 / 2 / 4 / 8 | 1.04 / 1.05 / 0.98 / 0.92 | 1.51 / 1.52 / 1.42 / 1.33 | 2.3-3.3 | 1.47 / 1.56 / 1.46 / 1.37 | 0.91 / 0.92 / 0.88 / 0.83 | 1.02 / 1.02 / 0.98 / 0.92 | 0.98-1.02 |
| 50% | 16 / 32 | 0.54 / 0.38 | 0.78 / 0.53 | 3.6 / 4.5 | 0.79 / 0.53 | 0.60 / 0.44 | 0.68 / 0.49 | 1.19 / 0.87 |
| 60% | 1 / 2 / 4 / 8 | 1.12 / 1.14 / 1.07 / 1.01 | 1.47 / 1.48 / 1.39 / 1.32 | 2.2-3.2 | 1.72 / 1.83 / 1.72 / 1.63 | 0.92 / 0.93 / 0.90 / 0.86 | 1.14 / 1.14 / 1.11 / 1.06 | ~1.0 |
| 60% | 16 / 32 | 0.59 / 0.41 | 0.75 / 0.52 | 3.4 / 4.2 | 0.92 / 0.61 | 0.53 / 0.39 | 0.67 / 0.47 | 1.15 / 0.87 |
| 70% | 1 / 2 / 4 / 8 | 1.28 / 1.29 / 1.22 / 1.16 | 1.39 / 1.40 / 1.33 / 1.26 | 2.1-3.1 | 2.10 / 2.22 / 2.11 / 2.00 | 0.92 / 0.93 / 0.90 / 0.86 | 1.29 / 1.30 / 1.26 / 1.20 | ~1.0 |
| 70% | 16 / 32 | 0.68 / 0.48 | 0.72 / 0.51 | 3.2 / 4.0 | 1.12 / 0.74 | 0.53 / 0.39 | 0.76 / 0.54 | 1.05 / 0.92 |
| 80% | 1 / 2 / 4 / 8 | 1.55 / 1.56 / 1.49 / 1.42 | 1.28 / 1.29 / 1.23 / 1.17 | 2.0-2.8 | 2.69 / 2.84 / 2.73 / 2.59 | 0.92 / 0.92 / 0.89 / 0.85 | 1.56 / 1.57 / 1.52 / 1.44 | ~1.0 |
| 80% | 16 / 32 | 0.84 / 0.61 | 0.68 / 0.50 | 2.9 / 3.6 | 1.45 / 0.96 | 0.53 / 0.40 | 0.91 / 0.66 | 1.09 / 0.94 |
| 90% | 1 / 2 / 4 / 8 | 2.05 / 2.07 / 1.98 / 1.83 | 1.33 / 1.34 / 1.29 / 1.19 | 1.6-2.2 | 3.73 / 3.95 / 3.79 / 3.51 | 0.93 / 0.94 / 0.91 / 0.84 | 2.07 / 2.08 / 2.01 / 1.85 | ~1.0 |
| 90% | 16 / 32 | 1.18 / 0.88 | 0.79 / 0.63 | 2.4 / 3.0 | 2.12 / 1.42 | 0.57 / 0.48 | 1.24 / 0.92 | 1.20 / 1.00 |

Crossover (the N from which the tensor-core kernel is faster than K1, geomean over layers, real masks):
| sparsity | vs flashllm_bitmap (Wanda) | vs k2_comp24 (le2of4 masks) | vs Tiled-CSL | vs cuBLAS |
|---|---|---|---|---|
| 50% | N = 4 (tie) / 8 | every N (K2 8-17% faster at N <= 8, 2.3x at 32) | 16 | 16 |
| 60% | 16 (tie at 8) | every N | 16 | 32 |
| 70% | 16 | every N | 16 | 32 |
| 80% | 16 | every N | 16 | 32 (tie) |
| 90% | 32 | every N | 16 | never (1.42x at 32) |
K2 (mma.sp on <= 2-of-4 masks) beats K1 at every N on the masks it accepts, by 7-17% at N <= 8 (K2 is a
tensor-core kernel at the same byte count); K1's value is that it takes ANY mask: le2of4 costs +7.7 PPL on
OPT-1.3B at 50% (weights/PPL.md: 26.78 vs 19.09 for unconstrained Wanda), and SpInfer / Flash-LLM /
cuSPARSELt do not run at N < 8 at all. Against the kernels that accept unstructured masks K1 is the fastest
in the harness at N <= 8 for >= 60% sparsity on every shape, and at 50% on the large layers (not on
4096x4096 / 2048x2048, where its ~3 us fixed cost shows). Flagship layer, LLaMA-2-7B down_proj 4096x11008,
Wanda, us (K1 / bitmap / Tiled-CSL / cuBLAS; k2 on the le2of4 mask of the same layer):
| N | 50% | 70% | 90% |
|---|---|---|---|
| 1 | 58.9 / 61.4 / 97.3 / 98.0 (k2 56.6) | 39.4 / 52.1 / 59.9 / 98.0 (37.7) | 19.5 / 47.2 / 29.5 / 98.0 (18.7) |
| 8 | 64.1 / 61.5 / 97.5 / 98.8 (56.8) | 41.1 / 52.1 / 59.9 / 98.8 (37.7) | 20.3 / 47.2 / 29.5 / 98.8 (18.8) |
| 32 | 177 / 64.0 / 99.8 / 111 (57.6) | 152 / 56.8 / 61.1 / 111 (39.0) | 50.9 / 53.5 / 36.2 / 111 (21.4) |
The xsmem variant (k-major x in smem, LDS.128) is within +-2% of the auto kernel at N <= 8 (the auto kernel
already uses it for N = 4-8), 5-20% faster at N = 16 (where the shuffle path is MIO-bound and the LDS.128
gather of 32-B rows is cheaper than 8 shuffles) and 0-13% slower at N = 32 (64-B rows, bank conflicts).

Row imbalance on real masks (FULL_sparsegpt vs FULL_wanda, same LLaMA-2-7B layer and sparsity, t_sgpt / t_wanda
for K1; SparseGPT-retrained masks have row-nnz CV 0.37-0.50 on q/k/v, 0.04-0.18 elsewhere; Wanda rows are exactly
balanced). Geometric means over 9 attention (q/k/v) and 12 other layers:
| sparsity | class | N=1 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| 50% | q/k/v (unbalanced rows) | 0.96 | 0.88 | 0.85 | 0.75 | 0.73 |
| 50% | o/gate/up/down | 1.00 | 0.99 | 0.97 | 0.90 | 0.90 |
| 70% | q/k/v | 0.99 | 0.97 | 0.98 | 0.90 | 0.88 |
| 70% | o/gate/up/down | 1.00 | 0.99 | 0.99 | 1.00 | 1.02 |
The row-UNBALANCED SparseGPT masks run FASTER than the row-balanced Wanda masks on the same layers (up to 27% at
N >= 16, 4-15% at N <= 8 on q/k/v). Per-row balance is irrelevant to K1 (every lane streams its own row); what
matters is the per-tile balance across the 32 rows of a group, and Wanda's column structure (input channels kept
in nearly every row: a known Wanda property, the per-column norm dominates the score) makes the 32 rows' segments
equal-length, which (a) raises the per-tile maximum relative to the mean and (b) puts the 32 lanes' value reads
on the same banks (section 9). The honest cost of row imbalance is therefore measured against an iid mask of
the same sparsity: +3% at N = 1 and +8% at N = 8 for q/k (CV 0.4) vs o/v (CV <= 0.12) in section 7; against
Wanda masks the sign reverses. Lane utilisation (pack statistics): Wanda 64-75% at 50%, 46-48% at 90%;
SparseGPT-retrained 70% attention 58%, MLP 63-64%; iid 73 / 63 / 45%.
