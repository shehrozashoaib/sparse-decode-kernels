# K2 "Comp24": compressed <= 2-of-4 weights decoded in registers into mma.sp operands

Agent K2-comp24, 2026-11-24. Mechanisms M3 + M6 (MECHANISMS.md); kernel spec in RANKING.md section 3.
Status: see "Status" at the bottom (updated as work lands). Code: kernels/K0_sp24/ (baseline) and
kernels/K2_comp24/ (this idea). Notes on variants: kernels/K2_comp24/NOTES.md.

## 1. Pattern constraint

Every aligned group of 4 consecutive weights along k (columns 4q..4q+3 of a row) holds **at most 2**
nonzeros. Nothing else is constrained: groups may hold 0, 1 or 2, rows and tiles may have any count.
At 50% sparsity this is ordinary 2:4 (if every group holds exactly 2); above 50% it is strictly weaker
than any N:M pattern because the deficit (0- and 1-groups) is free.

What it costs relative to an unconstrained (iid Bernoulli, p = 1 - s kept) mask: the fraction of
4-groups with > 2 nonzeros is 4p^3(1-p) + p^4:

| sparsity | p | P[group > 2] | nonzeros that must be dropped or moved, E[max(X-2,0)]/4p |
|---|---|---|---|
| 90% | 0.10 | 0.37% | 0.95% |
| 80% | 0.20 | 2.7% | 3.6% |
| 70% | 0.30 | 8.4% | 7.6% |
| 50% | 0.50 | 31% | 18.75% (= the 2:4 constraint) |

So this is a **high-sparsity format**: at >= 80% the constraint touches < 4% of the surviving weights;
at 70% it touches 7.6% (the real 70% SparseGPT-retrained LLaMA-2-7B masks in weights/STATS.md have 9.7%
of groups over-full, slightly worse than iid: at 70% the cap is a real pruning constraint, at 80-90% it is
nearly free; the kernel targets 70-90%). Whether re-pruning those weights under the cap costs perplexity is
the weights agent's measurement (wanda_le2of4 masks); the kernel side below assumes the cap holds and
`pack()` rejects any mask that violates it (`supports_mask` = false), so the harness never times it on an
invalid mask.

## 2. Storage format (bits/weight = 1 + 16 (1 - s) + 0.03)

Tiles of 64 rows x 64 k (tile id = mt * (K/64) + kt, as in flash_llm/formats.h), per tile:

1. **Code stream, 512 B per tile, exactly 1 bit/weight.** One 64-bit word per row; nibble q (bits
   4q..4q+3) is the group-of-4 code for columns 4q..4q+3. The code is the 4-bit occupancy of the group
   restricted to popcount <= 2: the 11 admissible codes are the 11 nibbles with <= 2 bits set (1 + 4 + 6).
   Choosing the occupancy bitmap as the code (rather than an arbitrary enumeration of the 11 patterns)
   makes the nonzero count of a group `popc(nibble)` and the prefix count within a row
   `popc(word & ((1 << 4q) - 1))`: no count table is needed. The five codes with > 2 bits set never occur.
2. **Value stream, 16 bits per nonzero.** fp16 values packed contiguously per (tile, warp): warp w's
   segment holds its 16 rows in the order 16w+0, 16w+8, 16w+1, 16w+9, ..., 16w+7, 16w+15 (the two rows a
   lane-quad owns, g and g+8, adjacent), each row's nonzeros in column order. Each tile's stream is
   padded to 16 B so cp.async can fetch it in 16-byte chunks.
3. **Tile descriptor, 16 B per tile (0.03 b/w):** {u32 value offset (halves), u16 intra-tile offset of
   each warp's segment (4), u16 number of 16 B chunks}.

Total per tile: 512 + 2 nnz + 16 (+ <= 14 padding) bytes = the bitmap format's byte count (BUDGETS.md
section 2): 4612 / 2974 / 1335 B at 50 / 70 / 90% -> 53.1 / 34.2 / 15.4 us DRAM roofline at 957 GB/s for
4096 x 11008, 56.4 / 36.4 / 16.3 at the practical 900 GB/s.

### 2.1 Code -> mma.sp metadata

`mma.sp.m16n8k32.row.col.f32.f16.f16.f32` (PTX ISA 9.7.16.6.2.2, figures 123-125, read off the figures):
lane = 4g + t (g = lane >> 2, t = lane & 3). A-fragment registers (2 fp16 each) of lane (g, t):
reg0 = row g, columns 4t..4t+3; reg1 = row g+8, same columns; reg2 = row g, columns 16+4t..16+4t+3;
reg3 = row g+8, columns 16+4t... Each register holds the two stored values of one 4-group.
Metadata: a 32-bit register per lane; with sparsity selector i (0 or 1) lanes 4g+2i and 4g+2i+1
supply it: lane 4g+2i+h holds nibbles for row g, columns 16h..16h+15 (bits 15..0, group 16h+4j at bits
4j..4j+3) and row g+8, same columns (bits 31..16). Each nibble = two 2-bit column indices (slot 0 in the
low pair, slot 1 in the high pair); 0b0000, 0b0101, 0b1010, 0b1111 (equal indices) are invalid.

Decoding a code nibble c (occupancy, popc <= 2) into a metadata nibble: slot 0 = index of the lowest set
bit (`lo`), slot 1 = index of the highest set bit if popc == 2, else `lo ^ 1` (some other column, whose
stored value is 0). Compactly: `j = hi ^ [lo == hi]`. This is a 4-in / 4-out boolean function, which we
evaluate **bit-sliced on 8 nibbles at once** with masks 0x11111111 (about 20 LOP3/SHF/LEA per 32-bit
word) instead of 8 table lookups. The canonical "slot" for 0/1-nonzero groups is slot 0 (value) and slot 1
(zero); whether the hardware needs slot indices sorted (`lo < j`) is tested in the unit test (STEP 1): if
the plain `mma.sp` (not `::ordered_metadata`) accepts j < lo, the formula above is used as is; otherwise a
1-nonzero group at column 3 moves its value to slot 1 (one extra PRMT per group).

Because the two k32 steps of a 64-wide tile can use selector 0 and selector 1 respectively, every lane
assembles exactly one metadata word per tile: lanes t = 0, 1 for step 0 (columns 0..31) and lanes t = 2,
3 for step 1 (columns 32..63). The input of the bit-sliced map is one PRMT of the lane's two row words.

### 2.2 Values: prefix counts and the per-lane variable-length fetch

Per tile each lane reads its quad's two row code words (2 x LDS.64, conflict-free: one 64 B block per
warp). Row nonzero counts come from popc of the two 32-bit halves; the warp's segment base of each
row-pair (g, g+8) is an exclusive scan over the 8 quads of (cnt_g + cnt_g8): 3 shfl_up + 3 add per lane,
no shared memory and no barrier. Then, per group (4 per lane per k32 step):
P = row base (+ popc of the row's step-0 word for step 1) + popc(step word & ((1 << 4q) - 1)), with the
lane-constant masks precomputed. The value fetch is **smem-staged**: the tile's value stream is
cp.async'd (16 B chunks, block-strided, double-buffered) next to the code words, and each lane does two
LDS.U16 at positions P and P+1 of its warp segment, then zero-fills slot 1 (cnt < 2) and slot 0 (cnt = 0)
with a mask derived from cnt (3 int ops) and packs the two halves with PRMT. Expected 2-3 wavefronts per
LDS (the 8 quads hit 8 random rows, the 4 lanes of a quad hit nearly the same word).
The direct variant (LDG.U16 from global, no smem for values) is recorded in NOTES.md as a variant.

x (the B operand, token-major, k contiguous) is cp.async'd into a swizzled N_TB x 64 smem tile and read
with ldmatrix.x4 (four 8x8 matrices = k 0..31 of 8 tokens), exactly the m16n8k32 B fragment; N <= 8 pads
to 8 (N_TB = 8), N = 16 and 32 use 2 and 4 n-fragments.

### 2.3 Instruction budget (per lane per 64x64 tile, static estimate)

metadata 23 (1 PRMT + bit-sliced map + 2 SEL) + row scan 14 + 8 groups x 10 (3 prefix, 1 LEA, 2 LDS,
3 mask, 1 PRMT) = 80 + 2 LDS.64 + descriptor/cp.async/barriers ~20 + 2 x (NFRAG ldmatrix.x4 + NFRAG
mma.sp) = ~145 per warp-tile at N <= 8 (RANKING.md's hand count: ~210 issue, ~145 int); ~580 per tile
against the 90% issue budget of 1593 and int budget of 796 (BUDGETS.md): 36% / ~60%.

## 3. Prior art (lit/OCCUPIED.md M3 row, lit/PATTERN_GAPS.md gap G1) and the delta

* **Lu et al., DAC'26** (2:4 layer + PDD-coded slot filling on CUDA cores + CSR residual, wgmma.sp,
  H100, N = 16/32, 50-70%): decomposes an unconstrained mask into three streams; K2 has no residual and
  no slot filling because the pruner is constrained to <= 2-of-4, and it stores the 2:4 layer itself
  below 50% density (the deficit groups are not padded) on sm_89 mma.sp at N = 1..32.
* **MP-SpMM, SC'25** (matching + padding of general sparse matrices into 2:4 / 1:2 windows, mma.sp,
  RTX 4090, SuiteSparse SpMM at N = 32/128): pads every window to the hardware density (9 b/w per
  covered element); K2 removes the padding by storing only the nonzeros plus a 1 b/w code and
  synthesising the metadata on chip.
* **Pool & Yu, NeurIPS'21** (channel permutation so that 2:4 pruning loses less, 50% only): produces
  the mask; K2 is about executing such masks above 50% sparsity, which they run at 2:4 density.
* **nmSPARSE (MLSys'23) / SparseDecoding (2026)** (<= N-of-M, M <= 32, on CUDA cores at N = 1): same
  constraint family; K2 feeds the sparse tensor cores and targets N = 8..32 where CUDA-core SpMV loses.
* **Sparse-Marlin, PPoPP'25** (2:4 + int4, mma.sp m16n8k32, offline fragment reshuffle, stream-K):
  fixed 2:4 density, 3.125 b/w with int4; K2 takes fp16 values of any density <= 50% and derives the
  metadata from a 1 b/w stream instead of storing it (2 b per stored value).
* **cuSPARSELt** (2:4 only, 9 b/w, no SpMV, grid of 32 CTAs on our shapes): K0 is "cuSPARSELt done
  right" (same format, many blocks); K2 is the same tensor-core path at the bitmap's byte count.

**The delta, stated severely.** The mechanism "sparse tensor cores as the execution engine for a
constrained unstructured mask" is occupied (SparTA 2022 -> Lu 2026); the mask family "<= N of M" is
occupied on CUDA cores (nmSPARSE); storing 2:4 in fragment order with offline reshuffle is Sparse-Marlin.
What is not in the literature (PATTERN_GAPS G1, 15+ searches) is the *combination*: a <= 2-of-4 mask
stored at 1 + 16(1-s) b/w (no padding to 50%, no residual), with the mma.sp metadata synthesised in
registers from a 1 b/w code stream, in the decode regime (N = 1..32) on a consumer sm_89 GPU, evaluated
on LLM weights at 70-90%. If a reviewer regards that as "SpInfer's bitmap decode applied to mma.sp
instead of mma" (OCCUPIED.md M2 gap (c)), the delta is an engineering one and the paper must stand on the
measured numbers and the instruction-budget analysis (M20), not on the mechanism. The pruning-quality
delta of the <= 2-of-4 cap at 70-90% vs unstructured Wanda is not ours; it is the weights agent's.

## 4. Predicted times (RANKING.md Level 3, 4096 x 11008, us; "x 1.06" = expected measurement)

| | 50% | 70% | 90% |
|---|---|---|---|
| K2, N = 8 | 52.3 (55) | 35.1 (37) | 17.8 (19) |
| K2, N = 32 | 52.6 (56) | 35.3 (37) | 20.6 (22) |
| K0 "2:4 done right", N = 8 (9 b/w, any sparsity) | 57.8 (61) | | |
| format roofline @957 / @900 | 53.1 / 56.4 | 34.2 / 36.4 | 15.4 / 16.3 |
| best measured baseline, N = 8 (harness_validation.csv) | bitmap 61.6 | bitmap 52.2 | Tiled-CSL 29.6 |
| official SpInfer, N = 8 (baselines/BASELINES.md) | 61.4 | 43.9 | 33.7 |
| official Flash-LLM, N = 8 (BASELINES.md) | - | 63.5 | 26.6 |
| cuSPARSELt 2:4, N = 8 (harness 72.3; BASELINES.md best alg 78.0; 31.7 at 4096x4096) | 72-78 | - | - |

Risks (RANKING.md): the per-fragment decode count (+-20% on the int count moves 90% between DRAM-bound
and ~20 us); POPC pipe assignment; the mask family's accuracy. Aim: within 15% of the format roofline at
N = 8..32 for 70-90%.

## 5. W4 variant (k2_comp24_w4): the same code stream, 4-bit values

Why: BUDGETS.md section 2 point 3: fp16 values cannot beat dense int4 (4.25 b/w, 25 us at 4096 x 11008) below
~78% sparsity; a reviewer will ask why not just dense int4. K2's code stream is independent of the value width,
so the natural answer is the same kernel with int4 values.

Quantisation (documented choice: symmetric RTN, no zero point): per row and per 128-column tile, s = max|w| / 7
over the nonzeros (fp16), u = clamp(round(w / s) + 8, 0, 15) (u = 0 unused), w_hat = (u - 8) s. One fp16 scale per
(row, 128 columns) = 0.125 b/w. Asymmetric with zero point would cost a second fp16 per group (0.25 b/w) for a
small accuracy gain on the nonzeros' skewed distributions; not taken.

Storage: the value stream holds ONE BYTE PER NONEMPTY GROUP (low nibble = first nonzero in column order, high
nibble = second nonzero or 8, which dequantises to 0). A 1-nonzero group therefore costs 8 bits, not 4: at 90%
(iid) 0.29 of the groups hold 1 and 0.05 hold 2 nonzeros, so the stream costs 2 (1 - (1-p)^4) b/w = 0.69 b/w
instead of the pure-nibble 4 (1-s) = 0.40 b/w. The reason is the decode budget: the pure nibble stream needs a
variable 4-bit funnel shift and a second zero-fill per group (~4 more ALU ops per group) and the fp16 kernel is
already ALU-bound at 90%; the byte-per-group stream is one aligned LDS.U8 and the group's second slot is zero
by construction. bits/w = 1 + 2 (1 - (1-p)^4) + 0.125 + 0.016: 3.14 (2:4) / 2.86 (60%) / 2.66 (70%) / 2.32 (80%) /
1.83 (90%) vs dense int4 4.25 and K2-fp16 9.0 / 7.4 / 5.8 / 4.2 / 2.6. Rooflines @957 GB/s at 4096 x 11008:
18.5 / 16.9 / 15.7 / 13.7 / 10.8 us (dense int4: 25.0).

Decode: unchanged code path (metadata, prefix over nonempty-group flags instead of counts), then per group:
LDS.U8 -> PRMT [b, 0, b, 0] -> LOP3 (keep nibble 0 in the low half and nibble 1 at bits 20..23 of the high half,
OR 0x6400 into both: lo = 1024 + u0, hi = 1024 + 16 u1, exact in fp16) -> SEL (empty group: 0x64806408 = (8, 8))
-> HADD2 (-1032, -1152) -> HMUL2 (s, s/16). The two fp16 ops run on the FMA pipe, not the saturated ALU pipe.
Correctness is checked against an fp32 reference of the dequantised weights (harness `effective_weights()` hook,
new CSV column `quant_rel_err` = max|y(W_hat) - y(W)| / max|y(W)| reported separately).

Prior art and the delta (one sentence each):
* Sparse-Marlin (PPoPP'25): 2:4 + INT4 on mma.sp m16n8k32 with offline-reshuffled fragments, 3.125 b/w at fixed 50%;
  K2-W4 stores the constrained-unstructured mask below 50% density (1.8-2.9 b/w at 60-90%) and synthesises the
  metadata from the 1 b/w code stream instead of storing 2 bits per value.
* Marlin (dense W4A16): the 0x6400 magic-number dequant and the fragment-ordered int4 layout; K2-W4 uses the same
  two-op dequant on a *sparse* value stream fetched at prefix offsets, which Marlin never needs.
* SLiM: 2:4 + 4-bit quantisation with a low-rank correction, executed with Sparse-Marlin; same kernel-level
  limitation (50% only).
* STBLLM: 1-bit weights + N:M structured sparsity with its own kernel; binarisation, not 4-bit, and N:M at 50%.
* SpQR / SqueezeLLM: dense 3-4 bit with fp16 outliers in CSR (< 1% unstructured sparsity as the exception path);
  K2-W4 is the opposite regime (60-90% sparsity as the main path, int4 for the survivors).
* Dense int4 reference: no cheap kernel was available in the harness (torch's _weight_int4pack_mm would need a
  torch-side driver); the comparison uses the dense-int4 byte roofline (4.25 b/w) as the bar, stated as such.
Delta, severely: the int4 dequant is Marlin's and the sparse tensor-core path is Sparse-Marlin's; what is new is
only the combination with the <= 2-of-4 compressed stream (density < 50%) on sm_89 at N <= 32. The accuracy of
Wanda + RTN-int4 under the <= 2-of-4 cap is not measured here (weights agent).

Expected: the per-group decode cost is about that of the fp16 kernel, so the ALU floor (~18 us at 4096 x 11008
for the 128-wide tile) stays, while bytes drop 1.4-3.1x: DRAM-bound only where the roofline exceeds ~18 us,
i.e. at <= 50%; from 60% up the kernel should sit on the ALU floor, well below dense int4's 25 us, but far above
its own roofline at 90% (10.8). Measured numbers: NOTES.md and results/K2w4_*.csv.

## Status

- [x] STEP 1 K0 (kernels/K0_sp24): lane mapping verified (tmp/k2/test_mmasp.cu, 16/16 cases incl. unsorted
      metadata and both selectors); K0 = 55.4 us at every N (915 GB/s of 9 b/w) vs cuSPARSELt 72.3 (1.30x),
      vs the 57.8 Level-3 prediction: measured below prediction (the model's 957 GB/s stream minus ~4%).
- [x] STEP 2 K2 (kernels/K2_comp24): correct at N = 1..32, 50-90% (synthetic le2of4 and real masks);
      4096 x 11008, N = 8: 56.8 (2:4) / 35.4 (70%) / 27.5 (80%) / 18.4 (90%) us; N = 32: 57.6 / 36.8 / 29.8 /
      21.1. Level-3 predicted 52.3 / 35.1 / 17.8 (N = 8) and 52.6 / 35.3 / 20.6 (N = 32): 70% matches within
      1%, 90% is 3% (N = 8) .. 2% (N = 32) above the prediction once the x1.06 DRAM-efficiency factor is
      applied (17.8 x 1.06 = 18.9 vs 18.4 measured; 20.6 x 1.06 = 21.8 vs 21.1). At 50% the prediction
      ignored that the 2:4 point is 9 b/w (56.8 measured vs 56.4 practical roofline). Variants: NOTES.md.
- [x] STEP 3 sweep on wanda_le2of4 masks (manifest_all.json): results/K2_20261125.csv and plots.
- [x] W4 variant (section 5, k2_comp24_w4): correct vs the dequantised reference; 4096 x 11008, N = 8: 21.8 /
      19.3 / 14.1 us at 2:4 / 70% / 90% (dense-int4 byte roofline 25.0; K2-fp16 56.8 / 35.7 / 18.6); real-mask
      sweep results/K2w4_20261125.csv (completed by the queue runner's FULL_le2of4 job if interrupted).
