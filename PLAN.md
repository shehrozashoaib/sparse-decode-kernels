# Sparse decode kernels: research program (target: ICML 2027)

Owner: Shehroz (PhD applicant; GPU/LLM inference). Orchestrated by Claude with background agents.
Workspace: /home/shehroz/sparse_llm/research. Read this file fully before doing anything.

## Goal
A new technique for running unstructured-sparse (and, if useful, pattern-constrained) LLM weight matrices
in the decode phase (small batch N = 1..32) that uses the GPU more fully than Flash-LLM (SC'23),
SpInfer (EuroSys'25), Sputnik, cuSPARSE, and cuSPARSELt 2:4, across sparsity 50-90%, on at least two
models' real pruned weights, with results that would survive ICML review. Two admissible directions:
  (1) move the compressed weights from DRAM to the SMs faster / use idle resources (latency hiding,
      occupancy, L2, instruction budget, async copies, register-level decode);
  (2) multiply the sparse weights directly with the inputs without reconstructing dense tiles
      (SpMV/SpMM on CUDA cores for tiny N, sparse tensor cores (mma.sp) for unstructured patterns, math
      reformulations). Harder; needs the maths worked out, then a kernel.

## Non-negotiable rules
1. HONESTY. Report measured numbers as they are. A negative result is a result. Never present a
   re-implementation of a published idea as new. Every idea document names the closest prior work and
   states, in one sentence, the exact delta. If the delta is thin, say so.
2. NOVELTY CHECK BEFORE BUILDING. No kernel is written until `lit/` has been searched for the mechanism
   and the check is recorded in `ideas/<idea>.md` under "Prior art". Search venues: NeurIPS, ICML, ICLR,
   MLSys, SC, PPoPP, ASPLOS, EuroSys, MICRO, ISCA, OSDI, arXiv (2019-2026), plus GitHub.
3. NO CODE COPYING. Third-party repos are cloned under `baselines/` and run AS-IS as baselines. Our
   kernels under `kernels/` are written from scratch. Reading their code to understand it is fine; cite.
4. SparseGPT is the owner's own learning project: do NOT implement SparseGPT here. For pruned weights
   use Wanda, magnitude pruning, or publicly released pruned checkpoints.
5. GPU ACCESS. One RTX 4090, shared. Every GPU-touching command runs through `./gpu_run.sh <cmd>`
   (flock). Compile without the lock. Keep lock holds short where possible (minutes, not hours).
   `ncu` needs sudo (not available to agents): append wanted profiling commands to
   `profile_queue/QUEUE.md` and the owner runs them later. Use timing, SASS counts (cuobjdump -sass),
   and the SM model (profile/sparse_model.py) instead.
6. JOURNAL. Append to JOURNAL.md when you finish a unit of work (protocol at the top of that file).
7. Environment: `source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312` (torch 2.10+cu128,
   transformers 4.57, datasets, safetensors). nvcc 12.4, arch sm_89. No HF token (use ungated models).
   Scratch for temporary files: use a subfolder of the workspace (`tmp/`), not /tmp.

## Machine facts (measured, see ../profile/results/)
RTX 4090: 128 SMs, 72 MB L2, 24 GB GDDR6X. Read-only streaming bandwidth 957 GB/s (copy 891);
ncu peak 983 GB/s; dense fp16 GEMV/GEMM kernels reach 886-908 GB/s. DRAM latency 219 ns = 488 cycles at
2.23 GHz (ncu base clock; the bench runs at ~2.7 GHz boost). L2-hit latency 117 ns = 260 cycles. Shared
load latency 30 cycles. 4 schedulers/SM, 1 warp-instruction per scheduler per cycle: whole-GPU issue rate
1.14e12 warp-instr/s at 2.23 GHz = about 1.2 warp-instructions per DRAM byte at full bandwidth (this
is the "decode budget": a format whose decode costs more than that per byte cannot be DRAM-bound).
IMAD 2 cycles per warp-instr per scheduler (16-lane int pipe); HMMA m16n8k16 f32-acc 32 cycles per
warp-instr per scheduler (GeForce half rate = 165 TFLOPS fp16 dense). smem up to 100 KB/SM, 48 warps/SM,
64K regs/SM. cp.async available (sm_89), no TMA (that is sm_90).

## Reference shapes (N = batch tokens; weight W is M x K, y = W x)
LLaMA-2-7B: 4096x4096 (q,k,v,o), 11008x4096 (gate, up), 4096x11008 (down).
OPT-6.7B:   4096x4096 (qkvo), 16384x4096 (fc1), 4096x16384 (fc2).
A second model family of a different size is also required (e.g. OPT-1.3B 2048x2048/8192x2048, or
Qwen2.5-7B 3584x18944). Batch N in {1, 2, 4, 8, 16, 32}. Sparsity {50, 60, 70, 80, 90}% plus 2:4.

## Measurement protocol (same for every kernel; the harness enforces it)
- Weights fp16, activations fp16, fp32 accumulation. Correctness: max |err| vs fp32 reference < 1e-2 x
  max|y| and mean rel err reported.
- L2 defeated: either rotate >= 300 MB of weight replicas or read a 256 MB flush buffer between runs
  (reading, not writing: dirty lines inflate the next kernel by ~40%).
- Timing: CUDA events, >= 20 timed runs after 5 warm-ups, report median and p10/p90.
- Report: us, effective GB/s of the stored format, dense-equivalent GB/s (16 bits/w), speedup vs cuBLAS
  dense and vs official Flash-LLM, format bits/weight. Record GPU clock (nvidia-smi) with each run.

## Workspace layout
lit/            literature maps (kernels.md, patterns.md, LIT_INDEX.md with one line per paper)
baselines/      third-party repos built for sm_89 + runner scripts + BASELINES.md with their numbers
weights/        pruned weights: <model>/<layer>.dense.bin (fp16 row-major M x K) + <layer>.s<pct>.mask.bin
                (1 byte per weight, row-major; 1 = kept) + manifest.json with shapes, method, nnz stats
harness/        common benchmark harness; kernel plugin interface (pack + launch), Python driver, plots
ideas/          one file per candidate approach: mechanism, analytic cost at 50-90% & N=1-32, prior art
                (closest 3 papers and the delta), predicted bottleneck from the SM model, status
kernels/<idea>/ our implementations
results/        CSVs and figures from sweeps
profile_queue/  ncu commands for the owner to run with sudo

## Waves
1. Literature maps + baselines + weights + harness + analytic design-space (parallel).
2. Idea generation from the measured bottlenecks and budgets; adversarial novelty screen per idea.
3. Implement the 3-4 best-screened ideas in parallel on the harness; first sweep at one shape.
4. Full sweeps (two models, all shapes, sparsity grid, N grid) vs all baselines; failure analysis.
5. Iterate on the leader(s); second novelty pass on the final mechanism; write RESULTS.md.
