# Hardware-aware sparsity patterns and pruning/kernel co-design for LLMs (2017-2026)

Agent: lit-patterns. Date: 2026-11-24. Purpose: novelty screen for pattern-constrained pruning + decode
kernels (PLAN.md rule 2). Companion files: PATTERN_GAPS.md (constraint x knowledge table), LIT_INDEX.md.

Verification legend (per entry, field `verif`):
- V  = abstract + relevant tables read from the PDF/HTML (PDF text in tmp/lit_pdfs/).
- A  = arXiv abstract page or official proceedings page read; tables not checked.
- P  = partially verified from search snippets / secondary pages only; numbers may be wrong.
- U  = unverified (could not fetch). Treat as a pointer, not a citation.
"Accuracy vs unstructured" = the paper's own numbers at matched sparsity where they exist; otherwise "n/r".
"2:4 = 50%" throughout. N:M = at most N nonzeros kept out of every M contiguous weights along K.

-------------------------------------------------------------------------------------------------------
## A. N:M sparsity: hardware baseline, training recipes, generalisations
-------------------------------------------------------------------------------------------------------

### A1. Mishra et al., "Accelerating Sparse Deep Neural Networks" (NVIDIA white paper, arXiv 2021)  verif: V
- URL: https://arxiv.org/abs/2104.08378 ; code: Apex ASP (`apex.contrib.sparsity`)
- Constraint: 2:4 — "for each group of 4 values, at least 2 must be zero" (so <=2 nonzeros per aligned
  group of 4 along K). Compressed format: 2 values + 2-bit index per value (metadata = 2 bits/kept value);
  storage ~50% of dense + 12.5% metadata (fp16).
- Accuracy: dense-train -> 2:4 magnitude prune -> retrain recipe; ResNet-50 76.1 (dense) vs 76.2 (2:4, fp16)
  on the NVIDIA blog; the paper reports parity across CV/NLP tasks (Section 4).
- Kernel/HW: Ampere Sparse Tensor Cores (mma.sp), cuSPARSELt; 2x math throughput, SpMM only (no SpMV).
- Speedup: up to 2x per GEMM at large M; see A19/A20 for decode-regime reality (0.85-0.87x at batch 1).

### A2. Zhou et al., "Learning N:M Fine-grained Structured Sparse Neural Networks From Scratch" (ICLR 2021)  verif: V
- URL: https://arxiv.org/abs/2102.04010 ; code: https://github.com/NM-sparsity/NM-sparsity
- Constraint: general N:M (1:4, 2:4, 2:8, 4:8) learned from scratch with SR-STE.
- Accuracy (Table 1, ResNet-50 ImageNet top-1): dense 77.3; 2:4 77.0; 4:8 77.4; 1:4 75.3; 2:8 76.2;
  ResNet50x1.25 at 2:8 77.5. Shows M=8 beats M=4 at equal sparsity (locality constraint matters).
  No unstructured baseline at 75% in the same table.
- Kernel: none beyond 2:4 (they note only 2:4 is hardware-accelerated).

### A3. Pool & Yu, "Channel Permutations for N:M Sparsity" (NeurIPS 2021)  verif: V
- URL: https://proceedings.neurips.cc/paper/2021/hash/6e8404c3b93a9527c8db241a1846599a-Abstract.html ;
  code in Apex ASP (`permutation_search`).
- Constraint: 2:4 after a permutation of input channels (columns of W along K); permutation is folded into the
  previous layer so run time is unaffected.
- Accuracy (Table 2, ImageNet, same fine-tune): default 2:4 deltas vs dense: MobileNet-v2 -1.98, MobileNet-v3-S
  -2.73, SqueezeNet1.0 -4.01, EfficientNet-B0 -1.27, ResNet-50 +0.05; with permutation: +0.01, +0.10, +0.60,
  +0.04, +0.13. Search cost 12s-3min per net (0.01-0.1% of training).
- IMPORTANT for our question: Section 5 "transforming unstructured to structured": for an already unstructured-
  sparse layer, search a permutation such that every aligned group of 4 has <=2 nonzeros; if found, the layer
  runs on 2:4 hardware "transparently" with no new zeros. Figure 4 counts how many ResNet-50 layers become
  transformable at each unstructured sparsity. This is the earliest "<=2 per 4 without re-pruning" idea,
  BUT the result is stored/executed at the fixed 2:4 density (padding zeros into the kept slots): no storage
  or bandwidth gain beyond 50%, and no >50%-sparse kernel.

### A4. Hubara et al., "Accelerated Sparse Neural Training: ... N:M Transposable Masks" (NeurIPS 2021)  verif: A
- URL: https://arxiv.org/abs/2102.08124
- Constraint: N:M mask that is also N:M after transposition (so forward and backward both use sparse TCs);
  min-cost-flow solution + linear-time approximation. ~2x matmul speed, no accuracy loss claimed (vision+NLP).

### A5. N:M training recipes (brief): STEP (Lu et al., ICML 2023, arXiv 2302.01172, Adam-variance precondition
for mask learning); Bi-Mask (Zhang et al., arXiv 2302.06058; 1:16 ResNet-50 71.5% top-1, +5.3 over
transposable masks); Progressive Gradient Flow (Bambhaniya et al., arXiv 2402.04744; decay recipes for 1:16,
1:32).  verif: P (abstracts only). Relevance: evidence that N:M at 75-94% is trainable in CNNs; none has a
GPU kernel beyond 2:4.

### A6. Lin et al., "Efficient GPU Kernels for N:M-Sparse Weights in Deep Learning" (nmSPARSE, MLSys 2023)  verif: V
- URL: https://proceedings.mlsys.org/paper_files/paper/2023/hash/a10deb4d5227a8ea307ea8ff3cb712f4-Abstract-mlsys2023.html ;
  code: https://github.com/microsoft/SparTA/tree/nmsparse
- Constraint: "N:M balanced distribution" applied at three granularities: EW-N:M (elements), VW-N:M (vectors of
  4/32/64 along M-dim), BW-N:M (blocks 4x4, 64x64). M is the "balance window"; M = 32 recommended (covers
  3%-97% sparsity; M > 32 causes bank conflicts). Note: this is exactly a per-window nnz cap (<=N per M).
- Accuracy (Table 2/3, BERT-large SQuAD F1, 3-epoch finetune, first 4 layers dense): fixed 50%: 2:4 90.59,
  4:8 90.81, 8:16 90.76, 16:32 90.95; fixed 75%: 1:4 88.80, 2:8 89.57, 4:16 89.79, 8:32 90.09.
  EW vs EW-N:M(M=32): 50%: 90.72 vs 90.95; 75%: 90.10 vs 90.09; 90%: 86.23 vs 82.02.
  VW4 vs VW4-N:M: 89.26/90.43 (50%), 83.61/87.26 (75%), 79.88/79.91 (90%). I.e. the balance constraint is
  free at <=75% for EW and costs ~4 F1 at 90% in this setup.
- Kernel/HW: CUDA cores (SpMV and SpMM) exploiting balance for conflict-free shared-memory and uniform
  thread workload; Tensor-Core SpMM only for VW/BW granularity. A100.
- Speedup: SpMV up to 5.2x, SpMM up to 6.0x over fastest baseline; vs cuBLAS SpMV 1.4x/2.1x/3.5x avg at
  50/75/90%; EW SpMM beats dense from 75%; VW4 from 50%; cuSPARSELt best at exactly 50%.

### A7. Ma et al., "NM-SpMM: Accelerating Matrix Multiplication Using N:M Sparsity with GPGPU" (IPDPS 2025)  verif: A
- URL: https://arxiv.org/abs/2503.01253 ; code: https://github.com/M-H482/NM-SpMM
- Constraint: vector-based N:M (keep N vectors of every M, multiple vector lengths). CUDA cores, not STC.
- Speedup: 2.1x over nmSPARSE; 1.4x-6.3x over cuBLAS dense GEMM; shows compute->memory-bound transition with
  sparsity. Accuracy: n/r (kernel paper).

### A8. Castro et al., "VENOM: A Vectorized N:M Format for Unleashing the Power of Sparse Tensor Cores" (SC 2023)  verif: V
- URL: https://arxiv.org/abs/2310.02065 ; code: https://github.com/UDC-GAC/venom (Spatha library)
- Constraint V:N:M: split W into V x M blocks (V rows, M columns); in each block keep 4 columns (column-vector
  pruning, shared across the V rows), then apply 2:4 inside the 4 kept columns -> N:M with N=2, effective
  sparsity 1 - 2/M. The 4 kept columns are stored with a per-block "column-loc" index; the 2:4 metadata goes to
  mma.sp. V = 64/128 in experiments.
- Accuracy: second-order (OBS-style) pruner adapted to V:N:M; BERT-base SQuAD F1 drop ~2% at 2:16 (87.5%);
  HiNM (A10) Table 2 reports VENOM BERT-base F1 87.23 (75%) / 84.86 (87.5%). LLM accuracy: not in this paper
  (see A9). Figure 11 compares weight-selection policies: unstructured ideal vs V:N:M vs vector-wise.
- Kernel/HW: Spatha SpMM on RTX 3090 (Ampere) via mma.sp; speedup vs cuBLAS ~4.5x at 2:10 (80%, ideal 5x),
  8.5x/17.5x/37x at 90/95/98%; 1.38x over cuSPARSELt at 2:4; 11x GEMM-time reduction at 2:32 on GPT-3 shapes.
  Prefill/SpMM regime, not decode.

### A9. Zhao et al., "Beyond 2:4: Exploring V:N:M Sparsity for Efficient Transformer Inference on GPUs" (arXiv 2024, v3 2025)  verif: A
- URL: https://arxiv.org/abs/2410.16135
- Constraint: V:N:M as VENOM (prune M-4 columns per VxM block, then 2:4). Contributions: heuristic V,M
  selection, V:N:M-specific channel permutation, three-stage LoRA training.
- Accuracy: DeiT-small lossless at 64:2:5 (60%); DeiT-base holds at 64:2:8 (75%); fine-tuned LLaMA2-7B at
  64:2:5 "comparable or better than training-free 2:4 alternatives" on downstream tasks. States practical 2:4
  speedups are typically only 1.1-1.3x. Speedup numbers vs unstructured: n/r (abstract-level read).

### A10. Yu et al., "Toward Efficient Permutation for Hierarchical N:M Sparsity on GPUs" (arXiv 2024)  verif: V
- URL: https://arxiv.org/abs/2407.20496
- Constraint HiNM: column-wise vector sparsity (prune whole V x 1 column vectors) then row-wise N:M on the
  kept columns; e.g. 50% vector + 2:4 = 75%. Same family as VENOM. Contribution: gyro-permutation (permutes
  both input and output channels; sampling/clustering/assignment) + a GPU kernel.
- Accuracy (one-shot + finetune, ImageNet): at 75% HiNM+gyro ResNet18 68.91% / ResNet50 74.45% vs OVW
  (vector-wise) 65.21/70.91; "comparable to unstructured" (Figures 3-4, 99%/98% of dense). DeiT-base one-shot
  Table 1: HiNM 81.37 (50%) 81.14 (75%) 75.30 (87.5%). BERT-base gradual: +0.81/+0.93 F1 over VENOM.
- Follow-up: FlexHiNM-GP (Yi, Lee, Shin, ICLR 2026, https://iclr.cc/virtual/2026/poster/10008881): each layer
  partitioned into dense / vector-pruned / N:M regions with Hard-Concrete gradual masking; "approaches
  unstructured" on vision and language; third-party summary 81.13/79.46% DeiT-B at 75/80%.  verif: P

### A11. Zhang et al., "Jigsaw: Accelerating SpMM with Vector Sparsity on Sparse Tensor Core" (ICPP 2024)  verif: P
- URL: https://dl.acm.org/doi/10.1145/3673038.3673108
- Constraint: vector sparsity (column vectors) executed on STC via multi-granularity reordering into 2:4;
  reorder-aware storage format. Snippet: "reorder the sparse data into a 2:4 pattern when sparsity exceeds 80%".
  Numbers not retrieved (ACM page blocked).

### A12. Chen et al., "Dynamic N:M Fine-grained Structured Sparse Attention Mechanism" (DFSS, PPoPP 2023)  verif: V
- URL: https://arxiv.org/abs/2203.00091 ; code: https://github.com/apuaaChen/DFSS
- Constraint: 1:2 (fp32) or 2:4 (fp16) applied dynamically to the attention score matrix (QK^T), i.e. N:M on
  activations, pruned+encoded on the fly inside a SDDMM kernel; AV then runs on STC.
- Accuracy: BERT-large SQuAD F1 without finetune: full 93.17, 1:2 92.86, 2:4 93.00.
- Speedup: 1.27-1.89x over full attention on A100 at arbitrary sequence length.

### A13. Shao et al., "SlideSparse: Fast and Flexible (2N-2):2N Structured Sparsity" (arXiv 2026-03)  verif: V
- URL: https://arxiv.org/abs/2603.05232 ; code: https://github.com/bcacdwk/vllmbench
- Constraint: (2N-2):2N, i.e. milder than 2:4 (6:8 = 25% sparsity, 4:6 = 33%). Sliding-window decomposition
  rewrites each 2N block as N-1 overlapping 2:4-compliant windows (expansion factor gamma = (2N-2)/N);
  activation lifting folds the re-arrangement into per-token quantization. Theoretical cap N/(N-1).
- Accuracy: Qwen3 reasoning: 2:4 collapses (54% -> 15.3% GSM8K-type avg), 6:8 retains ~51.6%.
- Speedup: 1.33x on compute-bound Qwen2.5-7B at 6:8 (= 4/3 bound); A100/H100/B200/4090/5080; vLLM.
  SpenseGPT (A14) notes SlideSparse's end-to-end gain is only ~1.04x on B200 due to activation expansion.

### A14. Lee, Hwang, Rajbhandari, "SpenseGPT: Practical One-shot Pruning Enabling Sparse and Dense GEMMs" (arXiv 2026-06)  verif: V
- URL: https://arxiv.org/abs/2606.10445
- Constraint: each weight matrix split into one contiguous 2:4 region and one contiguous dense region
  (effective sparsity < 50%); runs with cuSPARSELt + cuBLAS, no custom kernel. Two strategies to select the
  dense region (e.g. first p% of intermediate indices).
- Result: Qwen3-32B, Seed-OSS-36B; up to 1.2x end-to-end vLLM decode speedup on B200 FP8 while preserving
  accuracy; claims first one-shot 2:4-family method with real decode speedup on B200.

### A15. Hourri, Mozaffari, Mehri Dehnavi, "PATCH: Learnable Tile-level Hybrid Sparsity for LLMs" (NeurIPS 2026)  verif: V
- URL: https://arxiv.org/abs/2509.23410 ; code: https://github.com/Paramathic/patch
- Constraint: W partitioned into tiles (default 128x128; 4x4 gives slightly better PPL, Table 3); each tile is
  either dense or 2:4; tile selection learned (Gumbel), non-uniform across layers; global sparsity 0-50%.
  PATCH_Joint also learns the 2:4 mask; PATCH_Tile freezes a MaskLLM/SparseGPT 2:4 mask.
- Accuracy (Table 2, WikiText2 PPL / 8-task avg): LLaMA-2-7B dense 5.12/54.61; MaskLLM 2:4 6.78/48.62;
  PATCH_Tile 45% 6.55/48.99, 35% 6.18/50.08, 25% 5.86/51.58. LLaMA-3.1-8B dense 5.84; MaskLLM 2:4 8.58;
  PATCH 45% 8.20. No unstructured comparison in main tables (Appendix H).
- Kernel/HW: STOICC compiler (Triton-based, mixed dense/2:4 tiles); A6000 batch 16: 1.18x/1.27x/1.38x
  end-to-end at 25/35/45% vs full 2:4 MaskLLM 1.47x (1.40x with cuSPARSELt); A100 narrower (1.16x at 45%).

### A16. Cannistraci et al., "Towards NVIDIA 1:4 Semi-Structured 75% Sparsity via Cannistraci-Hebb N:M" (preprints.org, 2025)  verif: U
- URL: https://www.preprints.org/frontend/manuscript/4382acda3516b1207eddfcb66d0f7329/download_pub (403 for us)
- Claims (snippets): 1:4 sparse pre-training of LLMs approaching dense; explicitly states NVIDIA hardware has
  no native 1:4 execution. No kernel. Do not cite without reading.

### A17. Wu et al., "Samoyeds: Accelerating MoE Models with Structured Sparsity Leveraging Sparse Tensor Cores" (EuroSys 2025)  verif: A
- URL: https://arxiv.org/abs/2503.10725 ; code: https://github.com/LancerLab/Samoyeds
- Constraint: structured (2:4-family) sparsity on both MoE expert weights and activations on STC.
- Speedup: kernel up to 1.99x over VENOM, 18.76x over Sputnik; model 1.58x over vLLM; 4.41x larger max batch.

### A18. Frantar et al., "MARLIN / Sparse-MARLIN" (PPoPP 2025)  verif: A
- URL: https://arxiv.org/abs/2408.11743 ; code: https://github.com/IST-DASLab/marlin , Sparse-Marlin in vLLM
- Constraint: 2:4 + INT4 weights (W4A16), Ampere STC. Dense MARLIN near-ideal 4x up to batch 16-32;
  Sparse-MARLIN adds up to 65% kernel-level over dense MARLIN; Llama-2-7B TPOT 2.8-3.9x on A6000 (both).
  This is the strongest existing "2:4 at small batch" baseline for decode.

### A19. Wang et al., "SparseDecoding: Decoding-Aware Pruning for Accurate and Efficient LLM Inference" (arXiv 2026-10)  verif: V
- URL: https://arxiv.org/abs/2610.12327 ; project page https://wang-qitong.github.io/SparseDecoding ; no code link
- Constraint: N:M with M in {4, 8, 16, 32} at 50% (2:4, 4:8, 8:16, 16:32) and 50% unstructured; Hessian
  (SparseGPT-style) pruning calibrated on self-generated decode activations.
- Kernel/HW: Triton N:M SpMV for decode: bitmask indexing (1 bit per input column instead of a 32-bit index)
  + fixed-step traversal (number of nonzeros per group fixed at compile time -> uniform thread workload),
  inspired by nmSPARSE. A100, GPT-Fast.
- Speedup (Table 3, tokens/s vs dense, batch 1): Llama-3.1-8B 1.42x for all of 2:4/4:8/8:16/16:32;
  Llama-3.3-70B 1.39-1.48x; Qwen3-14B 1.34-1.35x; Qwen3-32B 1.45x. Finding: throughput is independent of M
  because bitmask metadata is identical; cuSPARSELt 2:4 gives 1.31-1.46x in prefill but 0.85-0.87x at decode.
- Accuracy: WritingBench/ClassEval long-generation; 2:4 is far worse than 50% unstructured (e.g. Qwen3-14B
  dense 5.97, 50% 5.35, 2:4 4.18 with their calibration; 1.85 with C4). No >50% results.
- Relevance: closest existing "bitmask N:M decode kernel"; but it stays at 50% and does not use mma.sp.

### A20. Qin, "Is 2:4 Sparsity Still Worth It? Semi-Structured Sparsity versus Quantization in LLM Inference" (arXiv 2026-10)  verif: V
- URL: https://arxiv.org/abs/2610.28947
- Finding: at equal bits (2:4 index bits counted: 2:4+INT(2m) costs m+1 bits/elem) a one-step-lower dense
  precision is both more accurate and faster than adding 2:4, on L40S/H100/RTX PRO 6000; 2:4 only pays at the
  lowest precision the hardware supports (1.3-1.7x linear-layer, FP8 vLLM prefill +27% on H100). Blackwell
  sparse FP4 uses pairwise 4:8. Table 2: 2:4 weights vs FP8 dense: 0.74-0.89x (slower). Useful framing for
  our paper: any pattern must be compared at equal bits/weight including metadata.

-------------------------------------------------------------------------------------------------------
## B. LLM-era N:M mask selection (algorithms; all target cuSPARSELt 2:4 unless noted)
-------------------------------------------------------------------------------------------------------

### B1. Fang et al., "MaskLLM: Learnable Semi-Structured Sparsity for LLMs" (NeurIPS 2024 spotlight)  verif: V
- URL: https://arxiv.org/abs/2409.17481 ; code: https://github.com/NVlabs/MaskLLM
- 2:4 masks learned with Gumbel-softmax on 100k+ samples, weights frozen. LLaMA-2-7B WikiText2 PPL: dense 5.12,
  magnitude 2:4 54.71, SparseGPT 2:4 (with update) 10.42, MaskLLM 6.72. Reported 1.4x acceleration and 27%
  memory reduction (Table 16). Transfer learning of masks across tasks.

### B2. Liu et al. (Amazon), "ProxSparse: Regularized Learning of Semi-Structured Sparsity Masks" (arXiv 2025)  verif: V
- URL: https://arxiv.org/abs/2502.00258 ; code: https://github.com/amazon-science/ProxSparse
- 2:4 via proximal regularizer with a few hundred calibration samples, no weight update. LLaMA-2-7B PPL
  SparseGPT 11.35 vs ProxSparse ~9.2 (PATCH Table 2 lists 9.18); linear-layer speedup 1.3-1.35x.

### B3. Zhang et al., "Plug-and-Play: RIA + Channel Permutation" (ICLR 2024)  verif: A
- URL: https://proceedings.iclr.cc/paper_files/paper/2024/hash/db6ccc979860d7a233ecaf588bb23512-Abstract-Conference.html ;
  code: https://github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning
- Relative-importance metric (Wanda-cost) + channel permutation (linear sum assignment) for N:M; claims 2:4
  LLaMA2-70B with permutation beats dense LLaMA2-70B zero-shot; "practical speed-up on specific hardware".
  DAC'26 paper (D4) Table 1 quotes RIA LLaMA-2-7B WikiText2: 50% unstructured 6.88, 2:4 11.3, 60% 10.4,
  70% 68.8 (dense 5.47) vs Wanda 7.79 / 11.6 / 15.3 / 214.9.

### B4. Zou et al., "PermLLM: Learnable Channel Permutation for N:M Sparse LLMs" (NeurIPS 2025)  verif: A
- URL: https://arxiv.org/abs/2510.10136 . Sinkhorn-relaxed learnable permutation, block-wise to cut cost,
  custom CUDA kernel for the permutation step; plugs into Wanda/RIA; 2:4 on LLaMA/Qwen/OPT.

### B5. Li et al. (AMD), "Learnable Permutation for Structured Sparsity on Transformer Models" (arXiv 2026-01)  verif: A
- URL: https://arxiv.org/abs/2601.22980 . Learnable cost matrix + differentiable bipartite matching for
  channel permutation; vision + language transformers; no kernel.

### B6. Su & Wang, "ROSE: Reordered SparseGPT" (CPAL 2026 oral)  verif: A
- URL: https://arxiv.org/abs/2603.05878 ; code: https://github.com/mingluo-su/ROSE . Reorders column/block
  pruning order inside SparseGPT by estimated pruning loss; LLaMA2/3, Mistral. No kernel.

### B7. Kang et al., "SwiftPrune: Hessian-Free Weight Pruning for LLMs" (EMNLP 2025 Findings)  verif: P
- URL: https://arxiv.org/abs/2501.16376 . Contribution-based metric + EWMA; supports 2:4; pruning-time speedups
  12.29x avg. One snippet mentions 1.48x end-to-end on RTX 4090 for Llama2-7B (unverified).

### B8. Neural Magic + Cerebras, "Enabling High-Sparsity Foundational Llama Models..." (arXiv 2024)  verif: V
- URL: https://arxiv.org/abs/2405.03594 ; models: https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4
- 50% and 70% unstructured LLaMA-2-7B with SparseGPT + sparse pretraining (45B/100B tokens) -> full recovery
  on fine-tuning tasks at 70%; CPU DeepSparse up to 3x (bitmask-expansion format), GPU nm-vllm 1.7x
  (bitmask + tensor cores); sparse+quant CPU up to 8.6x. Later Sparse-Llama-3.1-8B 2:4 recovers 98.37% on
  OpenLLM v1; Red Hat FP8 2:4 kernels for vLLM claim up to 2.5x over BF16 on Hopper (vendor numbers).

### B9. Sun et al., "A Simple and Effective Pruning Approach for LLMs" (Wanda, ICLR 2024)  verif: V (Table 3 via search)
- URL: https://arxiv.org/abs/2306.11695 ; code: https://github.com/locuslab/wanda
- Supports unstructured and N:M (2:4, 4:8) by applying the |W|*||X|| metric per output row within groups of M.
  LLaMA-7B WikiText2 PPL (dense 5.68): 50% unstructured SparseGPT 7.22 / Wanda 7.26; 4:8 8.61 / 8.57;
  2:4 11.00 / 11.53. => 2:4 costs ~+4 PPL over unstructured 50% on a 7B model; 4:8 ~+1.3.
  (PLAN rule 4: Wanda is our allowed pruner.)

### B10. Frantar & Alistarh, "SparseGPT" (ICML 2023)  verif: A (+ appendix table via search)
- URL: https://arxiv.org/abs/2301.00774 ; code: https://github.com/IST-DASLab/sparsegpt
- Mask constraints supported: unstructured, n:m (any n, m via `--prunen/--prunem`, column-block greedy),
  and 50%+4-bit joint. OPT-175B WikiText2: dense 12.01(?), 50% 12.37, 4:8 12.78, 2:4 13.24; C4: 10.13 /
  10.36 / 10.61 / 10.92. Gap 2:4 vs unstructured shrinks with model size. (Background only; rule 4.)

-------------------------------------------------------------------------------------------------------
## C. Balanced / tile / vector / block patterns (hardware-aware, pre-LLM and LLM)
-------------------------------------------------------------------------------------------------------

### C1. Yao et al., "Balanced Sparsity for Efficient DNN Inference on GPU" (AAAI 2019)  verif: V
- URL: https://arxiv.org/abs/1811.00206
- Constraint: each matrix row is split into equal-sized blocks (balance range B, e.g. B = 4 ... row/threads);
  every block has the same number of nonzeros; nonzero positions inside a block free. Balance-aware iterative
  pruning (per-block threshold). Format: values + in-block index per block; each GPU thread handles one block.
- Accuracy: "< 0.2% difference vs fine-grained random sparsity" on VGG-16 ImageNet (top-5 90.3%, >12x
  compression), PTB LSTM (perplexity curve matches random up to 80%), TIMIT CTC. Block sparsity only reaches
  40% (PTB) / 70% (TIMIT) without loss.
- Kernel/HW: custom CUDA GEMV/GEMM (shared-memory, bank-conflict free); 1.4x-3.1x over dense/cuSPARSE/
  blocksparse at 50-97% (Titan X era). Table 1 PTB: dense 294 us, random-sparse 371 us (80%), balanced faster.

### C2. Cao et al., "Efficient and Effective Sparse LSTM on FPGA with Bank-Balanced Sparsity" (FPGA 2019)  verif: A
- URL: https://doi.org/10.1145/3289602.3293898 ; PDF https://zhacmsra.github.io//files/2019-FPGA.pdf
- Constraint: same as C1 (row split into banks, equal nnz per bank) -> decoding-free CSB format; FPGA
  (Arria-10) 750.9 GOPs at batch 1; "negligible accuracy loss". Also the precursor of nmSPARSE's balance window.

### C3. Muralidharan, "Uniform Sparsity in Deep Neural Networks" (MLSys 2023)  verif: V
- URL: https://proceedings.mlsys.org/paper_files/paper/2023/hash/f54c95da33c8572340f2f4b09b784e78-Abstract-mlsys2023.html
- Constraint: constant number of nonzeros per ROW (whole row, not per block) -> ELL format with no padding;
  induced by per-row top-k pruning with LR-rewinding recovery.
- Accuracy: "performs similarly to unstructured sparsity" on a range of networks (CV/NLP, iso-accuracy
  sparsities 50-90%). Kernel: custom ELL SpMM on A100, up to 1.62x over optimized CSR / up to 62% mean over
  cuSparse at iso-accuracy. No tensor cores, no LLM.

### C4. Guo et al., "Accelerating Sparse DNN Models without Hardware-Support via Tile-Wise Sparsity" (SC 2020)  verif: V
- URL: https://arxiv.org/abs/2008.13006 ; extended TC version "Accelerating Sparse DNNs Based on Tiled GEMM"
  (IEEE TC 2024, https://arxiv.org/abs/2402.10876)
- Constraint TW: inside each GEMM tile (G = 64/128 columns) prune whole rows/columns of the tile, with a
  different count per tile (so global irregularity, local regularity); hybrid TEW adds back a small fraction of
  element-wise nonzeros (extra sparse GEMM). Execution = many small dense GEMMs on tensor cores (cuBLAS),
  load imbalance mitigated by batching tiles.
- Accuracy: BERT at 75%: TW G=128 loses ~0.9% (GLUE) / 2.4% (SQuAD), BW loses 4%; EW is the ideal reference.
- Speedup: 1.95x (2.86x) average latency on tensor core (CUDA core) over dense at < 3% acc / < 1 BLEU drop;
  BERT TW-128 2.26x at 75%; 11.6x at 99%. V100.

### C5. Huang et al., "Shfl-BW: Accelerating DNN Inference with Tensor-Core Aware Weight Pruning" (DAC 2022)  verif: V
- URL: https://arxiv.org/abs/2203.05016
- Constraint: vector-wise sparsity (V = 32/64 rows share a column mask) after a row permutation (row shuffle)
  and column permutation, i.e. shuffled block-wise; kernel un-shuffles on the fly.
- Accuracy (Table 1): Transformer BLEU at 80%: BW 26.92, VW 26.97, Shfl-BW 27.23 (unstructured -0.37 vs VW
  -0.63); GNMT 80%: BW 13.83, VW 23.1, Shfl-BW 24.09; ResNet50 80%: 75.51/75.77/76.02.
- Speedup: Transformer GEMM layers 1.81x/4.18x/1.90x on V100/T4/A100 at 75%; unstructured (Sputnik) never
  beats dense even at 95%; cuSPARSELt 2:4 only at 50%.

### C6. Zhu, Zhang, Gu, Xie, "Sparse Tensor Core: Algorithm and Hardware Co-Design for Vector-wise Sparse NNs on Modern GPUs" (MICRO 2019)  verif: P
- URL: https://doi.org/10.1145/3352460.3358269
- Constraint: vector-wise sparsity: each row split into L-length vectors, every vector pruned to the same
  nnz count (e.g. 4 of 16, i.e. 75%) -> balanced per-vector workload + cheap offset indices. New instructions
  SHMMA.FETCHIDX / SHMMA.EXEC with offset registers and a doubled B buffer (simulated hardware).
- Accuracy: "negligible drop" (unverified numbers); speedup 2.57-2.65x over dense Tensor Core (secondary
  sources disagree). This is the conceptual ancestor of NVIDIA 2:4 and of VW-N:M.

### C7. Zhu & Xie, "Taming Unstructured Sparsity on GPUs via Latency-Aware Optimization" (MICRO 2020)  verif: V (abstract)
- URL: https://par.nsf.gov/servlets/purl/10203999
- ExTensor: sparse Tensor Core instructions with variable input tile width L (16 x L chunk of unstructured
  weights, K = 4M), performance model + heuristic to choose the instruction sequence per matrix; 36% better than
  the MICRO'19 vector-wise design. Hardware proposal; motivates "variable-density tiles".

### C8. Castro, Andrade, Fraguela, "Probing the Efficacy of Hardware-Aware Weight Pruning to Optimize the SpMM Routine on Ampere GPUs" (PACT 2022)  verif: P
- URL: https://researchr.org/publication/CastroAF22 ; code: https://github.com/UDC-GAC/CLASP
- Constraint: column-vector sparsity (CVS; vectors along the output dim, pruning-aware SpMM "CLASP" in half
  precision on Ampere tensor cores). Snippets: up to +49% (fp16) / +77% (fp32) over non-performance-aware
  pruning; up to 1.87x / 4.20x over cuBLAS. Full text not retrieved.

### C9. Gray, Radford, Kingma, "GPU Kernels for Block-Sparse Weights" (OpenAI tech report 2017)  verif: A
- URL: https://openai.com/index/block-sparse-gpu-kernels ; code: https://github.com/openai/blocksparse
- Constraint: block sparsity (8x8, 16x16, 32x32 blocks), arbitrary block layout; Titan X Pascal kernels; cost
  scales with number of nonzero blocks. Accuracy: block-sparse LSTMs/PixelCNN++ (2.90 bpd CIFAR-10). No LLM.
  Modern equivalents: cuSPARSE Blocked-ELL (used as BW baseline in nmSPARSE), Triton block-sparse.
  Note: no 2024-26 paper applying block-sparse WEIGHT pruning to LLaMA-class LLMs with a kernel was found;
  block pruning in the LLM literature usually means decoder-block/layer removal (BlockPruner, ShortGPT).

### C10. Lin et al., "1xN Pattern for Pruning Convolutional Neural Networks" (TPAMI 2022)  verif: A
- URL: https://arxiv.org/abs/2105.14713 . Blocks of N consecutive output kernels sharing an input channel
  (1xN) + filter rearrangement; MobileNet-V2 50%: +3.0% top-1 over filter pruning; Cortex-A7 CPU gains.

### C11. Li et al., "GroupMask: Layer-Adaptive Group-wise Sparsity for Semi-Structured LLM Pruning" (arXiv 2026-09, ICLR 2027 submission)  verif: V
- URL: https://arxiv.org/abs/2609.33977 ; code: https://github.com/ZhengaoLi/GroupMask
- Constraint: 1 x 256 (or 32 x 32) groups kept/pruned as a whole, hypernetwork + Gumbel-sigmoid, per-layer
  ratio adaptive under a global budget. LLaMA-2-7B 50% WikiText2 PPL: SparseGPT 2:4 10.17, Wanda 2:4 11.02,
  GroupMask 1x256 8.30 (uniform per-layer 10.02). No kernel reported (Table 1 marks "kernel" column).

### C12. Zeng et al. (ByteDance), "GQSA: Group Quantization and Sparsity for Accelerating LLM Inference" (arXiv 2024-12, v4 2025)  verif: V
- URL: https://arxiv.org/abs/2412.17560
- Constraint: contiguous groups of 16 weights along the row (K dim) kept or pruned as a unit (group-structured
  sparsity, BSR-like storage: rowIndex / group indices / INT4 values); W4 + S20-50%; two-stage block-wise QAT.
- Accuracy (Table 1, LLaMA-2-7B WikiText2): SparseGPT 2:4 fp16 10.95; Wanda 2:4 11.02; GQSA W4S50% 10.64.
- Kernel: GQSKernel, task-centric (Stream-K style) GEMV on RTX 4080; at 50% group sparsity 3x faster than the
  "W4 2:4 sparse mode" and 1.26x faster than W2 (Table 4: seq 128: W4A16 642 ms, W4 2:4 514, GQSA 378).

-------------------------------------------------------------------------------------------------------
## D. Mapping unstructured sparsity onto 2:4 sparse tensor cores (decomposition, padding, hardware)
-------------------------------------------------------------------------------------------------------

### D1. Zheng et al., "SparTA: Deep-Learning Model Sparsity via Tensor-with-Sparsity-Attribute" (OSDI 2022)  verif: A
- URL: https://www.usenix.org/conference/osdi22/presentation/zheng-ningxin ; code: https://github.com/microsoft/SparTA
- TeSA abstraction; relevant mechanism (as described by Flash-LLM / DAC'26 / nmSPARSE): split an unstructured
  matrix into a 2:4 part (cuSPARSELt) + residual (Sputnik); above 50% the 2:4 part must be padded, so it loses
  to Flash-LLM as sparsity grows. 1.7x-8.4x avg over 7 sparse baselines (various models).

### D2. Jeong et al., "Enabling Unstructured Sparse Acceleration on Structured Sparse Accelerators" (TASD, MLSys 2025)  verif: V
- URL: https://arxiv.org/abs/2403.07953
- TASD: A = A_{2:4} + R1, R1 = R_{2:8} + R2, ... (distributive law; "Taylor series" of structured terms; can start
  from 3:4). TASDER searches per-layer series for weights and activations without fine-tuning; TASD Tensor
  Core (TTC) proposed; EDP up to 83% / 74% avg (simulation); up to 39% speedup on a real RTX 3080 with 2:4 STCs.
  Approximation (drops residual tail) -> not exact unless series is complete.

### D3. Dong et al., "Bridging the Gap between Unstructured SpMM and Structured Sparse Tensor Cores" (MP-SpMM, SC 2025)  verif: P
- URL: https://doi.org/10.1145/3712285.3759849 ; code: https://github.com/CGCL-codes/MP-SpMM (Zenodo 15869186)
- Matching-and-padding: within column windows, pair rows/columns via maximum matching (Blossom) so blocks
  become 2:4 or 1:2 compliant with minimal padding; custom format (original col indices of nonzero + padded
  columns per window) and a PTX mma.sp kernel. RTX 4090, N = 32/128, >900 SuiteSparse matrices; avg 1.80x
  (max 1.98x) over its own un-matched variant; RSH-SpMM (2026) reports 1.28x over MP-SpMM. General SpMM, not
  LLM weights, preprocessing offline. This is the closest "decode arbitrary sparsity to mma.sp" kernel found.

### D4. Lu et al., "Accelerating GPU Inference of LLMs with Moderately Unstructured Sparse Weight Matrices" (DAC 2026)  verif: V
- URL: https://arxiv.org/abs/2607.08786 ; code: https://github.com/moui0/cudac
- Three-layer format for 50-70% unstructured LLM weights: (i) Sparse-TC layer = the 2:4-compliant subset of
  each 4-window; (ii) Slot-Filling layer = surplus nonzeros (~17.7% of nnz at 50%) moved into empty 2:4 slots
  with parallel-differential-distance (PDD) positional codes decoded on chip; (iii) CSR residual. Kernel uses
  STC + CUDA cores with pipelining. Claims first to beat dense GEMM on HBM GPUs at ~50%: up to 1.64x kernel over
  SpInfer, 1.41x end-to-end over Flash-LLM. Table 1 (Wanda/RIA PPL) reproduced in B3.

### D5. Joo, Hosseini, Hadidi, Asgari, "Coruscant: Co-Designing GPU Kernel and Sparse Tensor Core to Advocate Unstructured Sparsity in Efficient LLM Inference" (MICRO 2025)  verif: P
- URL: https://doi.org/10.1145/3725843.3756065 ; code: https://github.com/dhjoo98/coruscant
- From snippets/README: tile-wise bitmap format for unstructured weights; a GPU kernel (compared to Flash-LLM;
  slower than cuSPARSELt 2:4 at 70% but faster than Flash-LLM at 80-90%) plus a modified sparse tensor core
  that consumes the compressed format directly (~3x vs conventional GPU software per UMD news). Reports 1:4
  semi-structured accuracy collapsing (0.00) vs unstructured 75% (0.43) on some task. ACM page blocked; read
  the PDF before citing numbers. Follow-ups by the same group: Mustafar (KV cache), Celty (H7).

### D6. Accelerator-side flexible N:M (not GPU kernels): Dual-side Sparse Tensor Core (Wang et al., ISCA 2021,
https://arxiv.org/abs/2105.09564; outer-product + bitmap, weight+activation sparsity, up to 7.49x/8.45x);
TSTC (Wang/Yang et al., ICCAD 2023; coarse unstructured + fine structured, DERN reduction network, 1.24-7.69x);
HighLight (Wu et al., MICRO 2023, https://arxiv.org/abs/2305.12718; hierarchical structured sparsity = stacked
G:H ranks e.g. 3:4 over 2:4, up to 6.4x geomean EDP). verif: A/P. Relevance: prior art for "hierarchical N:M"
as a hardware pattern; none is a GPU kernel.

-------------------------------------------------------------------------------------------------------
## E. Unstructured LLM pruning (background; what mask constraints they support)
-------------------------------------------------------------------------------------------------------

### E1. OWL (Yin et al., ICML 2024)  verif: V
- URL: https://arxiv.org/abs/2310.05175 ; code: https://github.com/luuyin/OWL
- Non-uniform per-block sparsity proportional to outlier ratio (lambda-bounded). Table 3 WikiText2 at 70%:
  LLaMA-7B Wanda 85.77 -> OWL 24.55; SparseGPT 26.30 -> 19.49; 13B 55.90 -> 17.17; 30B 17.37 -> 10.75;
  65B 15.23 -> 8.61; OPT-6.7B 162.92 -> 40.22. DeepSparse CPU decode speedup 2.6x at 70%, 3.9x at 90%
  (Table 7). Orthogonal to any within-layer pattern; our weights/ agent should consider OWL ratios.

### E2. ALPS (Meng et al., NeurIPS 2024)  verif: V
- URL: https://arxiv.org/abs/2406.07831 ; code: https://github.com/mazumder-lab/ALPS
- ADMM + PCG one-shot pruning; supports N:M. Table 3: OPT-30B 2:4 WikiText2: Wanda 13.23, SparseGPT 10.90,
  DSnoT 12.36, ALPS 10.64; 4:8: 10.78/10.30/10.83/10.14. LLaMA2-13B 2:4: 9.02/8.76/9.21/8.14; 4:8:
  7.02/7.01/7.13/6.81. LLaMA3-8B 70% unstructured: 29% PPL reduction vs best prior.

### E3. DSnoT (Zhang et al., ICLR 2024)  verif: A
- URL: https://arxiv.org/abs/2310.08915 ; code: https://github.com/zyxxmu/DSnoT . Training-free prune-and-grow
  refinement; LLaMA-7B 70% WikiText2 Wanda 88.84 -> 62.05; LLaMA-2-7B 75.01 -> 53.12. Supports N:M (ALPS Table 3).

### E4. Sparse Expansion / "Wasserstein Distances, Neuronal Entanglement, and Sparsity" (Sawmya et al., ICLR 2025)  verif: A
- URL: https://arxiv.org/abs/2405.15756 ; code: https://github.com/Shavit-Lab/Sparse-Expansion . Clusters inputs
  and prunes a SparseGPT expert per cluster (input-dependent sparse experts); identifies "Wasserstein neurons"
  that resist sparsification. Not a hardware pattern; relevant to where accuracy is lost.

### E5. SLoPe (Mozaffari et al., ICLR 2025)  verif: A
- URL: https://arxiv.org/abs/2405.16325 . Static N:M (2:4) sparse pretraining with double-pruned (transposable)
  backward and late low-rank adapters; 1.25x training / 1.54x inference speedup (ICLR version; arXiv v3 says
  1.14x/1.34x).

### E6. SPP (Lu et al., ICML 2024)  verif: A
- URL: https://arxiv.org/abs/2405.16057 ; code: https://github.com/Lucky-Lance/SPP . Sparsity-preserving LoRA-
  style fine-tuning for unstructured and N:M masks; biggest gains at 75%.

### E7. Cetin et al. (Sakana AI + NVIDIA), "Sparser, Faster, Lighter Transformer Language Models" (ICML 2026)  verif: V (abstract+figs)
- URL: https://arxiv.org/abs/2603.23198 ; PMLR 306:12240 ; code: https://github.com/SakanaAI/sparser-faster-llms
- L1-regularised pretraining gives >99% unstructured FFN sparsity; new ELL-like tile packing format (values +
  indices + per-tile nonzero counts) and CUDA kernels for memory-bound GEMV and training; forward speedups up
  to 20.5-25.5% vs dense (H100 / RTX 6000; 1.34x on RTX 6000 for some ops), memory -28%. Regime (99%) differs
  from ours (50-90%); the per-tile nonzero-count format is relevant to "variable-density tiles".

-------------------------------------------------------------------------------------------------------
## F. Structured pruning (contrast) and hardware-aware structured
-------------------------------------------------------------------------------------------------------
- SliceGPT (Ashkboos et al., ICLR 2024, https://arxiv.org/abs/2401.15024): PCA rotation + delete rows/cols;
  25% removal keeps 99%/99%/90% zero-shot on LLaMA2-70B/OPT-66B/Phi-2 (abstract; conclusion says 96%/87%);
  LLaMA2-70B compute 66% of dense on A100 with no custom kernels. verif: A
- LLM-Pruner (Ma et al., NeurIPS 2023, https://arxiv.org/abs/2305.11627): gradient-based coupled-structure
  removal + 3h LoRA recovery (LLaMA/Vicuna/ChatGLM). verif: A
- HAPE (Zhao et al., TODAES 2025, DOI 10.1145/3744244): hardware-aware structured (neuron-level, cross-layer
  within a transformer block) post-training pruning of Llama-2-7B with Triton/TorchDynamo compilation in the
  loop; sparsity ratios chosen from measured on-device latency. Not fine-grained. verif: V (abstract)

-------------------------------------------------------------------------------------------------------
## G. Sparse + quantization for inference speed
-------------------------------------------------------------------------------------------------------
- SpQR (Dettmers et al., arXiv 2023 / ICLR 2024, https://arxiv.org/abs/2306.03078): 3-4 bit + unstructured
  fp16 outliers (<1%) in a CSR-like format; 15% faster than fp16 for 33B on one 24GB GPU; ~4.6 bits avg.
  verif: A (venue in comments: "extended preprint"; ICLR 2024 per SqueezeLLM/other citations).
- SqueezeLLM (Kim et al., ICML 2024, https://arxiv.org/abs/2306.07629): dense-and-sparse: 0.45% outliers kept
  fp16 in CSR (balanced kernel variant assigns 10 nnz/thread); 3-bit; up to 2.3x vs fp16 on A6000. verif: V
- JSQ (Guo et al., ICML 2024, https://proceedings.mlr.press/v235/guo24g.html; code github.com/uanu2002/JSQ):
  joint sparsification (SAR metric) + quantization; 7.96x compute reduction on LLaMA (secondary). verif: A
- SDQ (Jeong et al., arXiv 2024, https://arxiv.org/abs/2406.13868): outliers as a 1:4/2:4/3:4 structured
  sparse tensor at 16b + dense low-bit; table of bits/weight incl. N:M metadata (2 bits/nnz for 2:4). verif: V
- SLiM (Mozaffari et al., ICML 2025, https://arxiv.org/abs/2410.09615): one-shot quant + Wanda sparsity
  (unstructured or 2:4) + analytic low-rank; "Is 2:4 worth it" notes SLiM's 2:4+INT4 costs 3.1 bits with
  indices. OATS (Zhang & Papyan, ICLR 2025, https://arxiv.org/abs/2409.13652): sparse + low-rank, CPU 1.37x.
  verif: A
- STBLLM (Dong et al., ICLR 2025): structural binarization with layer-wise varying N:M + CUDA kernel reaching
  ~79.7% of RTX 4090 2:4 STC peak (snippet); 0.55 bits/weight, PPL 11.07. verif: V (abstract) / P (kernel)
- SQ-format (Huang et al., HKUST/Moffett/ByteDance, arXiv 2512.05409): bank-based split of each column into
  high-precision sparse part + low-precision dense part, "general extension of 2:4"; proposes new hardware;
  CUDA kernel for weights on existing GPUs. verif: V (abstract)
- UnionSparse (Jiang et al., TCAD/ESWEEK 2026, https://arxiv.org/abs/2608.09291; code github.com/Victor-Alen/
  UnionSparse): payload-to-metadata ratio (PMR) metric; Index-Efficient Bitmap Encoding where four INT4 payload
  areas share one union bitmap after bitmap-aware row reordering inside a local tile; W4A4, 30-70% sparsity on
  Jetson Orin: 2.30x FlashLLM, 1.43x SpInfer, 1.56x CUTLASS, 3.46x cuBLAS TC. Pruning itself not constrained
  (post-hoc reordering). verif: V
- GQSA: see C12. Sparse-MARLIN: see A18.

-------------------------------------------------------------------------------------------------------
## H. Unstructured-LLM kernels/formats that touch pruning-pattern co-design (kernels.md has the full map)
-------------------------------------------------------------------------------------------------------
- SpInfer (Fan et al., EuroSys 2025, DOI 10.1145/3689031.3717481): TCA-BME, 64-bit bitmap per 8x8 tile, 40-70%;
  no pruning constraint. verif: A
- Endor (Joo et al., arXiv 2024, https://arxiv.org/abs/2406.11674): bitmap format for offloaded weights
  (CPU/SSD -> GPU), 1.70-2.37x over Accelerate; accepts unstructured masks as is. verif: A
- EC-SpMV (Lin et al., arXiv 2025, https://arxiv.org/abs/2507.12205): hierarchical block extraction + EC-CSR
  delta indices for batch-1 SpMV on LLaMA/OPT weights; up to 6.44x (fp16) over SpMV libraries, 55.4% less
  storage than CSR; RTX 4090. Post-hoc; no pruning change. verif: V
- GeneralSparse (Wang et al., USENIX ATC 2025): memory-access/reduction-space abstraction + code generator for
  diverse pruned patterns; up to 20.82x over cuSPARSE, 2.33x end-to-end. verif: V (abstract)
- InferFast (Shen et al., ICS 2026, DOI 10.1145/3797905.3800530; code github.com/MLsys-HPC/InferFast): up to
  1.82x throughput at 70% on OPT-30B/66B, Llama-2-13B. verif: P
- Unified Static-Dynamic Pruning (Kim, Lee, Do, PVLDB 2026, https://arxiv.org/abs/2607.21985): unstructured
  static + dynamic activation skipping; Tiled-CBC bitmap format; CUDA-core SpMSpV decode kernel (HAD-SMBD) +
  TC SpMM prefill; 1.24-1.37x avg over SpInfer. verif: A
- Celty (Yin & Panda, ICCAD 2026, https://arxiv.org/abs/2608.01536; code github.com/RuokaiYin/Celty):
  RLC-CSC format, SpMSpV decode at 70% dual sparsity: kernel 2.8x over cuBLAS, 2.4x over Flash-LLM; with a
  proposed Sparse SIMT Core (pipelined RLC decoder) 5.3x. verif: V
- SMaT (Okanovic et al., SC 2024, https://arxiv.org/abs/2408.11551; code github.com/spcl/smat): BCSR on MMA
  with row permutation to densify blocks (up to 2.5x fewer blocks); beats cuBLAS from 78% sparsity (A100).
  Post-hoc permutation, not pruning. verif: V
- RSH-SpMM (Li et al., arXiv 2026-02, https://arxiv.org/abs/2603.08734): row-structured hybrid TC/CUDA SpMM,
  1.27-6.13x; 1.28x over MP-SpMM. General SpMM. verif: V (abstract)
- Flash-LLM (Xia et al., VLDB 2024, https://arxiv.org/abs/2309.10285): Tiled-CSL, load-as-sparse compute-as-
  dense; the program's main baseline. Not a pruning paper.

-------------------------------------------------------------------------------------------------------
## I. One-paragraph synthesis (details in PATTERN_GAPS.md)
-------------------------------------------------------------------------------------------------------
Every pattern that has a shipped GPU kernel falls in one of five families: (1) fixed 2:4 on mma.sp and its
relaxations toward LOWER sparsity (SlideSparse, Spense, PATCH); (2) HIGHER sparsity on mma.sp only via
column-vector pre-pruning (VENOM/HiNM/Jigsaw/Beyond-2:4: V:N:M) or via padding/decomposition of an
unstructured matrix into 2:4 pieces (SparTA, TASD, MP-SpMM, DAC'26 slot-filling); (3) balanced-count
constraints executed on CUDA cores (Balanced Sparsity, bank-balanced, Uniform Sparsity ELL, nmSPARSE EW-N:M with
M = 32, SparseDecoding bitmask N:M SpMV); (4) coarse vector/block/tile patterns on dense tensor cores (TW,
Shfl-BW, CLASP, blocksparse, GQSA groups); (5) hardware proposals (MICRO'19/20, Coruscant, TSTC, HighLight,
Dual-side). Nobody evaluated, with a kernel, an "at-most-2-of-4" (or at-most-N-of-M) element-wise mask at
60-90% sparsity whose EMPTY/UNDERFULL groups are compressed away and re-expanded on chip into mma.sp
metadata; Pool & Yu (2021) get the mask by permutation but keep 2:4 density, MP-SpMM pads general matrices
to 2:4 windows (no pruning co-design, no LLM), nmSPARSE/SparseDecoding use the same constraint family but on
CUDA cores. Likewise nobody constrains LLM pruning to a fixed nonzero count per TILE of a bitmap/Tiled-CSL
format (the 2019/2023 balanced/uniform works are pre-LLM, CUDA-core, row- or row-segment-level).
