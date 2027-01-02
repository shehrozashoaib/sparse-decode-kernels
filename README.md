# Sparse decode kernels on three GPUs

Two kernels for multiplying pruned weights during LLM decoding, measured on the real pruned weights of LLaMA-2-7B and
OPT-6.7B against seven published and vendor kernels, on an RTX 4090, an RTX A6000 and an RTX PRO 6000. The weights always
come from main memory (not from the cache), and every result is checked. The write-up is the paper in
[`paper/main.pdf`](paper/main.pdf) (source in `paper/main.tex`). Runs on the PRO 6000 are not finished: missing results are dashes.

**What the paper says.**

- K1 (1-bit mask + fp16 values, CUDA cores, any mask) is 1.6 to 4.6x faster than dense cuBLAS at batch 1 and 50 to 90%
  sparsity. Against MACKO-SpMV it is 1.06 to 1.12x faster on the RTX 4090 and 1.20 to 1.30x on the A6000. It is too slow at batch 16 and above.
- K2 (same bytes, sparse tensor cores, at most 2 survivors in every group of 4) is 1.1 to 1.5x faster than the best
  published kernel on the RTX 4090 and 1.2 to 1.8x on the A6000, at batch 1 to 32.
- At equal model quality (perplexity) K2 and the best kernel without the mask rule are equal at batch 1. At batch 8 K2 is
  1.03 to 1.07x faster on the RTX 4090 and 1.3x on the A6000; at batch 32 1.1 to 1.2x and 1.4 to 1.5x. Over dense cuBLAS: 2.2 to 2.5x.
- Inside the whole models at batch 1, K2 at 70% sparsity makes a token 2.0 to 2.1x faster than dense on the RTX 4090,
  about 2.1x on the A6000 and 1.8 to 1.9x on the PRO 6000.
- Flash-LLM is silently wrong on 180 of 588 real cases; SpInfer crashes on 28.

## Layout

| path | what it is |
|---|---|
| `paper/` | the paper: `main.tex`, `main.pdf` (build: `tectonic main.tex`, or `pdflatex main` twice); `gen/*.tex` are the measured tables and speed figures, made by the three scripts below |
| `e2e/` | whole-model decode: the kernels inside every decoder Linear of LLaMA-2-7B / OPT-6.7B, CUDA-graph timed, logits checked (`README.md`) |
| `results/` | `<GPU>/` and `<GPU>_*.csv`: the cluster data behind the paper, `<GPU>/report/`: all tables per GPU. Older, from the first RTX 4090 workstation and no longer used for the paper's speeds: `RESULTS.md` (`make_results.py`), `ISO_PPL.md` + `iso_ppl.py` (accuracy-matched analysis), `E2E_DECODE.md` + `E2E_*.csv` (whole-model decode), `tables/*.csv`, `fig/*.png`, raw sweep CSVs `FULL_*.csv`, `ISO_*.csv` |
| `kernels/` | `K0_sp24` (2:4 on `mma.sp`, many blocks), `K1_rowgather` (CUDA-core gather), `K2_comp24` (compressed <=2-of-4 on `mma.sp`; the int4 variant K2-w4 is in the same plugin); design notes in `ideas/` and per-kernel `NOTES.md` |
| `harness/` | shared timing harness: `bench.cu`, `sweep.py`, baseline plugins in `plugins/` (cuBLAS, cuSPARSE, cuSPARSELt, Flash-LLM re-implementations), cold-cache / CUDA-graph timing, correctness check (`README.md`) |
| `flash_llm/` | our Tiled-CSL, bitmap and dense tensor-core kernels (`kernels.cuh`, `formats.h`) that the `flashllm_*` harness plugins include, plus their standalone `flash_bench` (`README.md`) |
| `baselines/` | drivers, build scripts, notes and failure analyses for Flash-LLM, SpInfer, Sputnik, cuSPARSE, cuSPARSELt, MACKO-SpMV, GeneralSparse, DASP; merged results in `baselines/results/` |
| `weights/` | `PPL.md`, `STATS.md`, `ppl_results.jsonl`, mask manifests, and `scripts/` (Wanda, the constraint-aware SparseGPT, permutation search, perplexity eval, mask export) |
| `lit/` | literature index, occupied-mechanism table, and the two novelty reviews that bound the claims |
| `ideas/` | mechanism catalogue, decode budgets, candidate ranking, K1/K2 design documents |
| `microbench/` | issue-rate, shared-memory, cp.async and loaded-latency microbenchmarks that give the machine constants |
| `queue/` | the unattended job runner and the scripts and logs of every sweep that produced the results |
| `PLAN.md`, `JOURNAL.md`, `HANDOFF.md` | the brief, the day-by-day record (including negative results), and the current state and open items |

## Three GPUs (cluster runs, January 2027)

The same benchmarks on all three GPUs, with cuSPARSELt 0.8.0. To rebuild every table and speed figure after new results arrive:

```
python results/per_gpu.py && python results/make_multi_gpu.py && python results/make_paper.py
cd paper && tectonic main.tex
```

| data | RTX 4090 | RTX A6000 | RTX PRO 6000 |
|---|---|---|---|
| single layer, random masks (`results/<GPU>_synthetic_*.csv`) | done | done | done |
| whole-model decode (`results/<GPU>_E2E_*.csv`) | done | done | done except cuSPARSELt on LLaMA-2-7B |
| real masks, our kernels (`results/<GPU>/{FULL,ISO}_*.csv`) | done | done | queued |
| bitmap and Tiled-CSL kernels (`results/<GPU>/FLASH_*.csv`) | done | done | queued |
| published kernels (`results/<GPU>/baselines_*.csv`) | done | done | queued |

`slurm/` has the job scripts (`slurm/masks/` re-creates the pruned masks and checks them against `weights/manifest*.json` and
`weights/ppl_results.jsonl`). In `baselines_real.csv` and
`synthetic_cusparselt.csv` the kernels `cusparselt_24` and `cusparselt_24_best` go through torch, which bundles cuSPARSELt 0.7.1: use the 0.8.0
harness rows (`FULL_2of4.csv`, `ISO_sgpt_2of4.csv`, `<GPU>_synthetic_24.csv`) instead. The `cutlass_24` rows are not affected. Fixed on the way: `e2e/sparse_lib.py` kept a cuSPARSELt plan for the wrong batch size when N changed back to an earlier value.
In the `*_E2E_decode.csv` files the column `roofline_ms_957GBps` uses the RTX 4090 bandwidth on every GPU.

## What is not in the repository, and how to get it back

- **Pruned weights and masks** (`weights/<model>/`, about 60 GB). Re-create with `weights/scripts/wanda_prune.py`,
  `weights/scripts/sparsegpt_prune.py` and `weights/scripts/export_iso.py`; the manifests in `weights/*.json`
  list every mask that was measured. Base checkpoints: `neuralmagic/Llama-2-7b-pruned50-retrained`,
  `neuralmagic/Llama-2-7b-pruned70-retrained`, `facebook/opt-6.7b`, `facebook/opt-1.3b`.
- **Third-party baseline code.** The official repositories are cloned, unmodified, under `baselines/<name>/`
  by each `build.sh`; the exact commits are in `baselines/<name>/NOTES.md` and in the paper's appendix.
- **Compiled binaries, Nsight reports, per-layer PNGs** (about 1,200 plots that `results/make_results.py`
  regenerates from the CSVs). `results/fig/` is kept.
- **The GPU (SM) model** lives with the model it extends, in
  [`w4a16-cuda/sparse_model/`](https://github.com/shehrozashoaib/w4a16-cuda/tree/main/sparse_model):
  the Level 2 / Level 3 cycle model (`sparse_model.py`), its predictions and Nsight scorecard, and copies
  of the decode budget (`ideas/BUDGETS.md`, `ideas/budgets.py`, `ideas/model_candidates.py` here) and the
  measured machine constants (`microbench/RESULTS.md` here). `PLAN.md` refers to the model by its old
  path, `profile/sparse_model.py`.

## Environment

RTX 4090 (128 SMs, 72 MB L2, 24 GB), CUDA 12.4, `sm_89`; conda env with torch 2.10.0+cu128 and
transformers 4.57.1. Every GPU-touching command goes through `./gpu_run.sh` (a flock on the shared GPU).
Hardware-counter profiling needs `sudo ncu`; the pending commands are in `profile_queue/QUEUE.md`.
