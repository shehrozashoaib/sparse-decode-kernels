# K2 Comp24: variants and measurements

Agent K2-comp24. All numbers: harness replicas mode, 4096 x 11008, synthetic `--pattern le2of4` masks
(iid then at most 2 kept per aligned group of 4; nominal 0.9 -> actual 0.903, 0.8 -> 0.813, 0.7 -> 0.72;
nominal 0.5 drops 18.75% of nonzeros so the true 50% point uses `--pattern 24`), SM clock 2535 MHz
(nvidia-smi during the run), fp32 cuBLAS reference, all variants pass (max_rel ~1e-6).
Rooflines of the format (1 + 16(1-s) b/w + 16 B/tile): 90%: 15.4 us @957 GB/s / 16.3 @900; 80%: 24.8 / 26.4;
70%: 34.2 / 36.4; 2:4 (9 b/w): 53.0 / 56.4.

## Lane mapping (verified, tmp/k2/test_mmasp.cu)
mma.sp.m16n8k32 f16: A regs {row g cols 4t.., row g+8 cols 4t.., row g cols 16+4t.., row g+8 cols 16+4t..};
metadata with selector i: lane 4g+2i+h holds cols 16h..16h+15 of rows g (bits 15:0) and g+8 (31:16);
plain `mma.sp` (not ::ordered_metadata) accepts unsorted index pairs, so a 1-nonzero group at column 3 uses
(3, 2) with a zero in slot 1. Both selectors work, so step 0 of a 64-wide tile uses selector 0 (lanes t=0,1
build it) and step 1 selector 1 (lanes t=2,3): one metadata word per lane per tile.

## Bug found by the tiny-shape driver (tmp/k2/dbg_plugin.cu)
Stage index was `kt % STAGES` while the prologue fills stages from kt0: every block with kt0 % STAGES != 0
read the wrong stage. Single-tile tests passed, 2-block tests failed. Fixed in K0 and K2 (`(kt - kt0) % STAGES`).

## Decode variants (plugin names), N = 8 / N = 32, us
| variant | what | 90% | 80% | 70% | loop SASS (static lines, N<=8) |
|---|---|---|---|---|---|
| k2_comp24_popc (DEC 0) | per-group popc prefix (XU), mask zero-fill | 18.9 / 22.7 | 27.3 / 29.3 | 35.4 / 36.9 | 241, 20 POPC |
| k2_comp24_swar (DEC 1) | SWAR nibble counts per lane (no POPC), IMAD prefix | 19.1 / 23.1 | 27.4 / 29.4 | 35.6 / 37.0 | 271 |
| k2_comp24_quad (DEC 2) | one SWAR word per quad lane, 8 SHFL exchange | 19.0 / 23.6 | 27.4 / 29.3 | | 247, 11 SHFL |
| k2_comp24 (DEC 3) | quad SWAR + POPC totals, PRMT zero-fill (no mask ops) | 19.0 / 23.0 | 27.4 / 29.3 | | 243 |
| k2_comp24_pad (DEC 4) | format variant: nonempty groups padded to 2 halves, one LDS.32/group | see below | | | |

First version (v1, before the PRMT zero-fill / quad split): 19.5 / 24.4 at 90%, 27.4 / 29.5 at 80%, 35.6 / 37.0 at 70%.

Reading: at 70-80% every variant sits on the practical roofline (35.5 vs 36.4; 27.3 vs 26.4 @900) and the
decode is free. At 90% all variants land at 19.0 +- 0.2 us (780 GB/s) although the loop shrank from 271 to
241 lines: with 4 blocks/SM the ALU pipe (about 190 ALU-class ops per warp-tile x 16 warps x 2 cycles) and
the shared-memory path (16 LDS.U16 gathers + 2 LDS.64 + LDSM + LDGSTS + SHFL per warp-tile) are both near
100% of the 398-cycle tile period, and shaving 10% off one of them does not move the time. Blocks/SM
(4/8/12) and cp.async stages (2/3/4) change nothing at N = 8 (18.9-19.4): not latency-bound. At N = 32 more
blocks/SM hurt (22.9 -> 25.7 -> 27.5 at 4/8/12: x re-reads and atomics), 3 stages help slightly (22.5).

## Pipeline / occupancy knobs (env): BLOCKS_PER_SM (grid = M/64 x splits), K2_STAGES (2/3/4)
90%: st2 bps4 19.0 / 22.9; st2 bps8 18.9 / 25.7; st2 bps12 19.2 / 27.5; st3 bps4 19.4 / 22.5; st3 bps8 19.4 / 25.2.

## Negative result: "pad" format (nonempty groups stored as exactly 2 halves, one aligned LDS.32 per group)
Expected to trade bytes for decode: I mis-converted the cost as +0.146 b/w; it is +0.58 B per *4 weights*
= +1.17 b/w (+45% at 90%, 3.80 vs 2.63 b/w). Measured 25.2 us at 90% N=8 (847 GB/s, decode nearly free)
vs 19.0: bytes win, variant dropped. Lesson kept: when decode is lighter the kernel does reach 850 GB/s.

## Tile width 64 x 128 (KT = 4 k32 steps per tile) and the final kernel (k2_comp24)
The per-tile fixed costs (barrier, descriptor, row scan, cp.async issue, x tile) are amortised over 128
columns; the loop body is 377 SASS lines per 128-wide tile at N <= 8 (vs 290 per 64-wide tile), 64 regs.
Two compiler traps found via `loopcount.sh` (tmp/k2): (1) selecting a descriptor half by warp index and
(2) indexing the code-word register array by a lane-derived index both went to local memory (STL/LDL in
the loop, 8 LDL per tile): replaced by an LDS.U16 of the warp's own offset and by SEL chains (`sel_idx`).
| us, N = 8 / 32 | 90% | 80% | 70% |
|---|---|---|---|
| k2_comp24_k64 (64-wide) | 18.9 / 22.5 | 27.4 / 29.8 | 35.5 / 36.8 |
| k2_comp24_k128 (128-wide) | 18.4 / 21.1 | 28.2 / 35.4 | 35.4 / 40.9 |
| k2_comp24 (auto: 128-wide; 64-wide at N = 32 when the 128-wide smem would hold < 4 blocks/SM) | 18.4 / 21.1 | - | 35.4 / 36.8 |
| k2_comp24_f16acc (fp16 accumulate within a tile) | 18.6 / 21.9 | 28.3 / 35.8 | 35.5 / 42.0 |
f16 accumulation does not help (the tensor pipe is not the N = 32 limiter: ALU + shared path are) and adds
error (max abs 4e-3 .. 2e-2 on synthetic data; real activations with outliers could overflow fp16 partial
sums): not used. At N = 32 the 128-wide tile needs 2 x 8 KB of x per stage; at 70-80% the value buffers
push it to 3 blocks/SM and it loses to the 64-wide tile (40.9 vs 36.8), hence the automatic choice.

## Where each cell stands (4096 x 11008, final kernel)
| | N = 1 | N = 8 | N = 16 | N = 32 | roofline @957 / @900 | best baseline N = 8 |
|---|---|---|---|---|---|---|
| 90% | 18.4 | 18.4 | 19.4 | 21.1 | 15.4 / 16.3 | Tiled-CSL 29.5 (official Flash-LLM 26.6, SpInfer 33.7) |
| 80% | 27.4 | 27.5 | 28.2 | 29.8 | 24.8 / 26.4 | Tiled-CSL 39.8 |
| 70% | 35.3 | 35.4 | 36.0 | 36.8 | 34.2 / 36.4 | SpInfer 43.9, bitmap 51.3 |
| 2:4 (9 b/w) | 56.8 | 56.8 | - | 57.6 | 53.0 / 56.4 | K0 55.4, cuSPARSELt 72.3 |
Limiters: 70-80% DRAM (97% of the practical roofline); 90% N <= 8: ALU pipe + shared-memory path both
~90-100% busy at 4 blocks/SM (795 GB/s = 13% over the @900 roofline); 90% N = 32: the same plus 16 LDSM +
16 HMMA per warp-tile (697 GB/s). More blocks/SM or deeper cp.async do not help (throughput-bound).

## Split-K epilogue and blocks/SM at N = 32 (negative result)
The N = 32 cells are 15-40% above the N = 8 cells on the K = 4096 shapes. Measured (90%, us, N = 8 / 32):
4096x4096 bps4 8.6 / 11.3, bps2 8.8 / 10.8, bps1 10.6 / 13.6, memset skipped 7.7 / 10.3; 11008x4096 bps4 18.5 / 26.3,
bps2 18.7 / 23.4, bps1 22.6 / 31.4, memset skipped 17.6 / 25.0. So the output memset is ~1 us at N = 32 and the
split count matters for M = 11008 (3 splits -> 2 saves 3 us) but not for 4096x11008 (bps4 21.1 vs bps2 24.2).
A shared-memory-staged epilogue (each warp-level atomic covering 64 contiguous m, 4x fewer L2 atomic sectors)
changed nothing (21.1 -> 21.1 on 4096x11008, 26.3 -> 27.1 on 11008x4096): the N = 32 gap is not the atomics'
coalescing. Both reverted (simple store_acc, BLOCKS_PER_SM default 4); the sweep numbers are from that version.
Left open: a per-shape split rule (fewer splits when M/64 x splits already exceeds 2 waves), or a partial-sum
workspace + second pass.

## Real-mask sweep (results/K2_20261125.csv, wanda_le2of4 masks, one layer per shape, N = 1..32; summary in
## tmp/k2/summary_le2of4.txt; 2:4 masks in results/K2_20261125_2of4.csv)
K2 time / format roofline @957 GB/s at N = 8: 16384x4096 and 4096x16384: 1.05-1.16 (50-90%); 4096x11008 and
11008x4096: 1.07-1.22; 4096x4096 (16M weights): 1.17-1.50; 2048x2048 (4M weights, 1.4 MB at 90%): 1.6-3.0 (a
~4 us floor of memset + launch + pipeline ramp + atomics that every kernel pays). Speedup over the best of
Tiled-CSL / bitmap at N = 8: 1.14-1.20x at 50% (2:4 density), 1.16-1.21x at 60%, 1.31-1.61x at 70%, 1.25-1.48x at
80%, 1.14-1.82x at 90% (small shapes at the low end). All 811 rows pass (max_rel ~1e-6).
2:4 masks (magnitude_2of4), us at N = 8: K0 / cuSPARSELt / K2: 4096x11008 55.4 / 72.3 / 56.7; 11008x4096 68.3 /
59.5 / 56.8 (K0's 3-split grid on 172 row tiles is its weak point; K2's 128-wide tile and the same bytes win);
4096x4096 22.1 / 29.8 / 23.2; 16384x4096 83.1 / 87.3 / 84.5; 4096x16384 82.1 / 104.7 / 84.0; 2048x2048 7.3 /
16.0 / 8.0; 8192x2048 22.1 / 24.4 / 23.2; 2048x8192 22.1 / 53.5 / 23.1.

## W4 variant (k2_comp24_w4): int4 values, same code stream (ideas/K2_comp24.md section 5)
Symmetric RTN per (row, 128 columns), one byte per nonempty group (low nibble = first nonzero, high = second or
8 -> 0), Marlin-style two-op dequant (PRMT, LOP3, SEL, HADD2, HMUL2) in registers before mma.sp; loop body 412
SASS lines per 128-wide tile at N <= 8 (fp16 kernel: 377), 64 regs (95 at N = 32). Correctness against the
dequantised weights (harness `effective_weights()` hook, new `quant_rel_err` column): max_rel ~1e-6 at every N
and sparsity (synthetic and real masks). Quantisation error on the synthetic N(0, 0.02) weights x N(0, 1)
activations: max|y_q - y| / max|y| = 8.6-10% (int4 RTN over a Gaussian with per-128 groups; the real-weight
figure is the `quant_rel_err` column of results/K2w4_20261125.csv; accuracy of Wanda + RTN-int4 under the cap
is the weights agent's question).
4096 x 11008 (results/K2w4_dev_20261125.csv), us, N = 1 / 8 / 16 / 32; roofline @957 of the W4 bytes; dense
int4 roofline (4.25 b/w) = 25.0 us; K2 fp16 for comparison:
| mask | b/w | W4 | GB/s (N=8) | roofline | K2 fp16 (N=8/32) |
|---|---|---|---|---|---|
| 2:4 (50%) | 3.14 | 21.6 / 21.8 / 22.0 / 23.6 | 813 | 18.5 | 56.8 / 57.8 |
| 60% | 2.86 | 20.3 / 20.6 / 20.7 / 22.4 | 789 | 16.9 | 42.0 / 43.3 |
| 70% | 2.67 | 18.9 / 19.3 / 19.6 / 21.8 | 781 | 15.7 | 35.7 / 37.2 |
| 80% | 2.33 | 16.8 / 16.8 / 17.2 / 20.4 | 779 | 13.7 | 27.5 / 29.5 |
| 90% | 1.84 | 14.1 / 14.1 / 15.2 / 19.8 | 732 | 10.8 | 18.6 / 21.1 |
Reading: W4 beats the dense-int4 byte roofline at every sparsity (1.15x at 2:4, 1.3x at 70%, 1.77x at 90%) and
K2-fp16 by 1.3x (90%) .. 2.6x (2:4). It is not on an ALU floor: it runs at 730-810 GB/s, i.e. 1.17x (2:4) ..
1.31x (90%) of its own roofline, because the per-group decode has the same ALU weight as the fp16 kernel's
while the bytes per tile shrank; the ALU + shared-memory saturation that held K2-fp16 at 795 GB/s at 90% now
also binds at 60-80% (the fp16 kernel was DRAM-bound there). The N = 32 cells pay the same +25-40% as the fp16
kernel (16 LDSM + 16 HMMA.SP per warp per 128 columns on top of the saturated pipes).
Not tried: the pure nibble stream (4 (1-s) b/w instead of 2 (1-(1-p)^4): 1.54 vs 1.84 b/w at 90%, 2.34 vs 2.67 at
70%) because it adds a variable funnel shift and a second zero-fill per group (~4 ALU ops) on the binding pipe;
asymmetric quantisation (zero point, +0.125 b/w); a dense int4 kernel as a measured reference (none in the
harness; the 4.25 b/w roofline is the bar, stated as such in the idea doc).
