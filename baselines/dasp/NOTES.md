# DASP (official) — baseline notes

Repo: https://github.com/SuperScientificSoftwareLaboratory/DASP, commit 8ce8363 (2024-06-18), cloned to `DASP/`. Paper: Lu &
Liu, "DASP: Specific Dense Matrix Multiply-Accumulate Units Accelerated General Sparse Matrix-Vector Multiplication", SC'23.
fp16 SpMV on tensor cores (rows grouped into long / medium / short classes, each fed to MMA tiles). N = 1 only.

## Build (no source patches)
`Makefile` hardcodes `/usr/local/cuda-12.0`, gcc 12.2 and sm_80; `build.sh` invokes the same nvcc line with the CUDA 12.4
toolkit, the system g++ and `-gencode arch=compute_89,code=sm_89`.

## How it is measured (and why these are WARM-L2 numbers)
`spmv_all()` in `src/dasp_f16.h` is monolithic: it preprocesses, runs 100 warm-ups and 1000 back-to-back launches per kernel
variant (rowloop 1/2/4, two kernels each) and prints the mean per launch (gettimeofday). It cannot be re-timed cold without
rewriting its host code (which we do not copy), so `run_dasp.py` records its self-reported best variant as `dasp_fp16` with
`notes = WARM-L2 self-timed ...`; it also records the cuSPARSE SpMV that DASP times the same way, so the warm/cold gap can be
read against our cold `cusparse_csr_spmv` rows (expect the warm numbers to be optimistic by up to ~1.5x for formats that fit in
the 72 MB L2). us_p10/us_p90, bits/weight and SM clock are not available (left 0/empty). Input: our matrices written as
MatrixMarket pattern files by `make_mtx` (DASP re-randomises the values itself: `initVec(csrValA)`).

## Findings (synthetic iid, N = 1; results/newbase.csv, kernel `dasp_fp16`)
- Builds and runs for sm_89, but **its own verification fails on every one of the 25 synthetic matrices** (`verify_new`: |DASP -
  cuSPARSE| > 1 on some rows; the random fp16 values of 1000-5000-long rows evidently overflow / lose precision in its fp16 MMA
  accumulation, which SuiteSparse rows never exercise). Rows carry `verify=FAILED` in notes; treat the times as unverified.
- Self-timed WARM-L2 (see above): 22.9 / 15.7 / 9.3 us at 4096x4096 50 / 70 / 90% and 150 / 91 / 16.8 us at 4096x11008. Its warm
  cuSPARSE SpMV is 20.4 us at 4096x4096/70% where our cold cuSPARSE SpMV is 40.3 us (2x), so the cold DASP number would be
  roughly 1.5-2x the quoted one; MACKO-SpMV (cold, correct) is 18.1 us at the same point.
- Not run on real masks beyond what queue/15_baselines_new.sh adds (same warm caveat).
