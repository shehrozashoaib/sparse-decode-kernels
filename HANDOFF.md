# HANDOFF: how to continue this program without any agent context (updated 2026-11-25 21:15)

**Update 2027-01-02.** The paper now uses the three-GPU cluster data. Open: the PRO 6000 real-mask runs (`slurm/remaining.sh PRO6000`).
When they finish: copy `results/PRO6000/` and the `PRO6000_E2E_lt080_*` cuSPARSELt rows in, run `results/per_gpu.py`, `results/make_multi_gpu.py`,
`results/make_paper.py`, rebuild `paper/main.tex`, and update the sentences that say the PRO 6000 is not finished. The rest of this file is older.

State of play: see JOURNAL.md (append-only, newest at bottom) and PLAN.md "Waves". Wave 3 kernels exist and are
measured; wave 4 (full sweeps) runs unattended through queue/; wave 5 (consolidation + write-up) is next.

## Unattended execution (survives agent/API outages)
- `queue/runner.sh` runs `queue/pending/*.sh` in name order, one at a time, forever. Started with
  `setsid nohup bash queue/runner.sh > queue/logs/runner.log 2>&1 &`. Check it is alive: `pgrep -af queue/runner.sh`.
  If dead, restart with the same command. Jobs move pending -> running -> done|failed; logs in queue/logs/<job>.log.
- Every sweep uses `harness/sweep.py --resume`, so a killed job can simply be re-queued (copy from done/failed
  back to pending) and continues where it stopped. All GPU work goes through gpu_run.sh (flock), so agent-run
  jobs and queue jobs interleave safely.
- Queued final sweeps (results/FULL_*.csv + plots): 10 wanda masks all kernels; 20 le2of4 (+perm) masks;
  30 sparsegpt_retrained masks; 40 2:4 masks (cuSPARSELt vs K0/K2); 50 synthetic iid + le2of4 all shapes;
  60 tile-balanced variants. Add a job: drop a self-contained bash script into queue/pending/.

## What exists
kernels/K0_sp24 (2:4 on mma.sp, many blocks: 1.3x cuSPARSELt), kernels/K1_rowgather (CUDA-core gather, any
mask, N<=8), kernels/K2_comp24 (compressed <=2-of-4 on mma.sp, fp16 and w4 variants). Baselines (official
Flash-LLM, SpInfer, Sputnik, cuSPARSE, cuSPARSELt; MACKO/GeneralSparse/DASP in progress) in baselines/.
Weights + accuracy: weights/PPL.md, STATS.md (permutation experiment "wanda_le2of4_perm" in progress).
Novelty reviews: lit/NOVELTY_REVIEW_K2.md (combination with measured gap; 15 may-not-claim items),
lit/NOVELTY_REVIEW_K1.md (standalone K1 is re-implementation-adjacent: GeneralSparse ATC'25, MACKO 2025;
defensible only as the small-N decoder of one 1 b/w format with the model predicting the crossover).

## Next steps (wave 5), in order
1. When results/FULL_*.csv are complete: write results/RESULTS.md: per model x method x sparsity x N, median
   over layers of us and speedup vs cuBLAS / SpInfer / Flash-LLM / GeneralSparse / MACKO; roofline fraction;
   correctness pass rates incl. baseline failures (Flash-LLM wrong at 50%, SpInfer faults on dense tiles).
2. Model-vs-measurement table for K1/K2 (ideas/model_candidates.py Level-3 predictions vs FULL_* numbers).
3. Accuracy table: weights/PPL.md incl. permutation rows; decide the paper's leading claim from it.
4. Owner runs profile_queue/QUEUE.md (sudo ncu) for the limiter figures.
5. Paper framing per the two novelty reviews; honest claims list.

## Update 2026-11-26 12:40
- 15_baselines_new.sh is in queue/failed on purpose (killed: GeneralSparse cold check had the wrong reference; see JOURNAL
  2026-11-26 and baselines/generalsparse/gs_coldify.py docstring). Do not re-queue it; its work is split into
  70_baselines_real_nogs.sh (MACKO/DASP real masks) and 95_gs_all.sh (GeneralSparse, ~15-20 h, resumable).
- When 95 finishes, results/RESULTS.md is regenerated automatically (make_results.py is the last step). If the runner died
  mid-way, restart it (command above) and copy 95_gs_all.sh from running/ back to pending/; newbase_done.txt makes it skip
  finished cases.
- W4 perplexity rows landed (weights/PPL.md "W4"): quote k2_comp24_w4 speedups as accuracy-matched for LLaMA only.

## Update 2026-11-27 18:50
- GeneralSparse column of RESULTS.md (14:56 regeneration) is INVALID (three bugs in the cold re-timing, see JOURNAL
  2026-11-27 entries). 96_gs_rerun.sh regenerates everything (~20-25 h) and reruns make_results.py twice. If the runner
  dies, restart it and move 96_gs_rerun.sh from running/ back to pending/; it resumes from results/newbase_done.txt.
- MACKO on real masks is in (baselines_real.csv, 238 rows): K1 beats it by only 1.06-1.12x at N=1 (geomean, 39 layers).


## Update 2026-11-29 22:45 (iso-perplexity study)
Jobs 97_iso_ppl.sh and 98_iso_masks.sh are in the queue (runner pid 3804191). They produce weights/ppl_results.jsonl rows on the
fine sparsity grid, weights/manifest_iso.json + masks at 55/65/75%, results/ISO_wanda.csv, results/ISO_le2of4.csv, official-prior rows
at 55/65/75 in baselines/results/baselines_real.csv, and results/ISO_PPL.md (+ tables/iso_ppl_speedups.csv, fig/iso_ppl_*.png) via
results/iso_ppl.py, which can be re-run any time on whatever data exists. If a job fails: move it from failed/ back to pending/ (all steps resume).
Open decision (user's): constraint-aware reconstruction pruner (SparseGPT with the <=2-of-4 rule) to shrink the le2of4 perplexity gap.
Do NOT implement SparseGPT; the user writes it (weights/scripts is the place for the mask rule: maskstats.le2of4_rows_mask).

## Update 2026-11-30 14:00 — iso-perplexity chain done; MACKO fill-in (99d) queued
- Jobs 97/98/99a/99c all DONE (logs clean apart from the known SpInfer crashes). results/ISO_PPL.md, tables/iso_ppl_*.csv,
  fig/iso_ppl_*.png are regenerated by `results/iso_ppl.py` (re-runnable any time, reads csvs + weights/ppl_results.jsonl).
- RESULTS.md section 8 now contains an "Accuracy-matched (iso-perplexity) comparison" table + paragraph and the sgpt /
  sgpt_le2of4 ppl columns; section 11's accuracy-matched bullet is data-driven (make_results.py, backup .bak_20261130).
  Numbers quoted inline in those paragraphs (0.96-1.06x at N<=8, 1.1-1.2x at N=32, "2.5-3 sparsity points") are typed
  ranges: re-check them against the table if the data change.
- GAP being fixed by queue/pending/99d_macko_iso.sh: MACKO-SpMV had never been run on sgpt masks or on wanda 55/65/75%
  masks, so the N=1 "best official prior" row of ISO_PPL.md (07:02 version) is wrong (cuSPARSE fallback / bad
  interpolation). baselines/run_new_baselines.py now takes --manifest, --methods, --sparsities (same semantics as
  run_real.py). 99d re-runs merge -> iso_ppl.py -> make_results.py at the end. Expected: K2 vs "best prior" at N=1 drops
  from 2.4x/1.8x to ~1.0-1.1x (MACKO ~= K1 at N=1); nothing else moves.
- SparseGPT pruner: weights/scripts/sparsegpt_prune.py (ours; see JOURNAL 2026-11-29 23:40 for validation and the
  OPT-1.3B anomaly). Grid runs are resumable (`have()` in 99a); re-exporting masks needs --export.

## Update 2026-12-29 — whole-model decode done (e2e/)
- e2e/decode_bench.py measures the kernels inside the complete LLaMA-2-7B / OPT-6.7B (see e2e/README.md and JOURNAL 2026-12-29).
  Results in results/E2E_decode.csv, E2E_breakdown.csv, E2E_DECODE.md (regenerate: `python e2e/make_e2e_results.py`); the paper's
  tables 9/10 come from `python e2e/paper_tables.py` -> paper/e2e_tables_*.tex. The paper's "end-to-end not measured" item is closed.
- Still open: ncu profiles (sudo); a second GPU (A6000 now, RTX PRO 6000 later: build with ARCH=sm_86 / sm_120 + CUDA >= 12.8;
  run microbench/ first and write the budget predictions before measuring).
