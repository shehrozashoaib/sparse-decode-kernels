# Baselines on RTX 4090 (sm_89, CUDA 12.4), cold L2

All numbers: median latency in microseconds of one launch (>= 20 timed launches after warm-ups, every launch reading a different replica of the weights, >= 300 MB rotated; torch rows use a 256 MB read-flush instead). fp16 weights and activations, fp32 accumulation. Random weights with exactly the stated fraction of zeros at uniformly random positions (2:4 rows: magnitude 2:4, fixed 50%). `!` = the kernel returned a wrong result (see notes column / NOTES.md); `-` = not supported or not run. Full data with p10/p90, bits/weight, GB/s and SM clock: `results/baselines.csv`. Per-baseline build/patch notes: `<name>/NOTES.md`.

Supported N: Flash-LLM and SpInfer dispatch only N in {8,16,32,64,128,k*128} (N = 1, 2, 4 unsupported); cuSPARSELt needs N % 8 == 0; Sputnik fp16 needs even N; our flash_bench reports N in {1, 8, 16, 32}.


## W = 4096 x 4096  (dense fp16 = 33.6 MB)

| kernel (sparsity-independent) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| cuBLAS dense fp16 (cublasGemmEx) | 40.7 | 39.9 | 39.9 | 39.9 | 40.1 | 42.9 |
| cuBLAS dense fp16 (torch) | 41.0 | 41.9 | 42.1 | 42.0 | 41.8 | 42.1 |
| cuSPARSELt 2:4 (best alg) | - | - | - | 31.7 | 31.7 | 31.7 |
| cuSPARSELt 2:4 (default alg) | - | - | - | 46.1 | 46.1 | 50.2 |
| CUTLASS 2:4 (torch) | - | - | - | 58.1 | 57.3 | 57.3 |
| dense GEMM (ours) | 37.0 | - | - | 37.0 | 37.0 | 38.0 |

**N = 1** (cuBLAS dense: 40.7 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM re-impl (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 11.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 11.0 | 9.61 |
| MACKO-SpMV official (N=1, CUDA cores) | 27.3 | 22.5 | 18.1 | 14.3 | 11.3 | 6.03 |
| DASP official (N=1, TC; WARM-L2 self-timed) | 22.9 | 19.6 | 15.7 | 13.3 | 9.3 | - |
| bitmap (ours) | 23.0 | 21.0 | 20.0 | 18.0 | 17.0 | 5.82 |
| Sputnik fp32 | 111.5 | 91.1 | 68.6 | 46.1 | 25.2 | 19.22 |
| cuSPARSE CSR ALG3 | 62.6 | 52.2 | 42.0 | 30.7 | 23.5 | 14.41 |
| cuSPARSE CSR ALG2 | 64.3 | 52.2 | 39.9 | 28.7 | 19.5 | 14.41 |
| cuSPARSE CSR default/ALG1 | 64.5 | 52.2 | 40.0 | 29.5 | 19.5 | 14.41 |
| cuSPARSE CSR SpMV (N=1) | 64.4 | 52.2 | 40.3 | 29.3 | 19.5 | 14.41 |

**N = 2** (cuBLAS dense: 39.9 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 53.2 | 42.8 | 33.4 | 23.6 | 14.5 | 9.62 |
| Sputnik fp32 | 97.1 | 77.8 | 58.5 | 37.1 | 19.5 | 19.22 |
| cuSPARSE CSR ALG3 | 75.8 | 61.4 | 46.9 | 30.5 | 16.7 | 14.41 |
| cuSPARSE CSR ALG2 | 384.1 | 307.5 | 242.7 | 162.0 | 85.9 | 14.41 |
| cuSPARSE CSR default/ALG1 | 2746.4 | 1772.5 | 1005.4 | 449.5 | 109.6 | 14.41 |

**N = 4** (cuBLAS dense: 39.9 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 53.2 | 43.0 | 33.7 | 24.2 | 15.4 | 9.62 |
| Sputnik fp32 | 98.3 | 79.9 | 60.4 | 38.6 | 21.2 | 19.22 |
| cuSPARSE CSR ALG3 | 75.8 | 62.5 | 47.1 | 31.7 | 19.2 | 14.41 |
| cuSPARSE CSR ALG2 | 448.5 | 367.6 | 273.7 | 176.1 | 87.8 | 14.41 |
| cuSPARSE CSR default/ALG1 | 3284.0 | 2054.1 | 1232.9 | 544.4 | 140.4 | 14.41 |

**N = 8** (cuBLAS dense: 39.9 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 43.8! | 35.8 | 27.6 | 20.5 | 13.3 | 9.61 |
| Flash-LLM official (no reorder) | 43.0! | 35.8 | 27.6 | 21.3 | 14.1 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 43.3 | 36.9 | 27.9 | 21.3 | 14.3 | 9.61 |
| Flash-LLM re-impl (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 11.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 11.0 | 9.61 |
| SpInfer official | 26.6 | 23.6 | 20.4 | 17.4 | 16.1 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 75.8 | 62.5 | 50.5 | 37.2 | 25.6 | 9.61 |
| bitmap (ours) | 24.0 | 21.0 | 20.0 | 18.0 | 17.0 | 5.82 |
| Sputnik fp16 | 53.4 | 43.7 | 34.8 | 25.6 | 17.1 | 9.62 |
| Sputnik fp32 | 98.0 | 79.9 | 60.4 | 38.7 | 22.5 | 19.22 |
| cuSPARSE CSR ALG3 | 81.9 | 68.6 | 54.3 | 41.0 | 25.6 | 14.41 |
| cuSPARSE CSR ALG2 | 473.1 | 376.2 | 278.5 | 186.4 | 95.2 | 14.41 |
| cuSPARSE CSR default/ALG1 | 3325.3 | 2106.1 | 1175.5 | 568.3 | 152.6 | 14.41 |

**N = 16** (cuBLAS dense: 40.1 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 45.1! | 36.6 | 27.6 | 21.2 | 14.2 | 9.61 |
| Flash-LLM official (no reorder) | 44.0! | 36.7 | 28.6 | 21.4 | 14.3 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 44.0 | 36.9 | 28.7 | 21.7 | 14.3 | 9.61 |
| Flash-LLM re-impl (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 12.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 37.0 | 30.0 | 23.0 | 16.0 | 12.0 | 9.61 |
| SpInfer official | 26.6 | 24.3 | 20.5 | 18.1 | 16.4 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 155.7 | 126.8 | 97.3 | 66.8 | 33.8 | 9.63 |
| bitmap (ours) | 24.0 | 22.0 | 20.0 | 19.0 | 18.0 | 5.82 |
| Sputnik fp16 | 52.3 | 42.2 | 33.8 | 25.5 | 19.5 | 9.62 |
| Sputnik fp32 | 100.3 | 81.3 | 61.4 | 39.9 | 23.6 | 19.22 |
| cuSPARSE CSR ALG3 | 146.2 | 121.0 | 94.9 | 72.4 | 42.9 | 14.41 |
| cuSPARSE CSR ALG2 | 599.0 | 479.2 | 361.5 | 260.5 | 150.3 | 14.41 |
| cuSPARSE CSR default/ALG1 | 3589.8 | 2303.7 | 1321.0 | 625.6 | 235.6 | 14.41 |

**N = 32** (cuBLAS dense: 42.9 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 45.9! | 37.9 | 29.7 | 22.5 | 17.4 | 9.61 |
| Flash-LLM official (no reorder) | 46.1! | 37.9 | 29.7 | 22.2 | 17.4 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 45.1 | 37.9 | 29.7 | 22.5 | 17.4 | 9.61 |
| Flash-LLM re-impl (ours) | 38.0 | 31.0 | 24.0 | 18.0 | 14.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 38.0 | 31.0 | 24.0 | 18.0 | 14.0 | 9.61 |
| SpInfer official | 27.8 | 24.6 | 21.5 | 19.5 | 18.4 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 140.3 | 107.7 | 81.9 | 54.3 | 27.6 | 9.63 |
| bitmap (ours) | 25.0 | 23.0 | 22.0 | 21.0 | 20.0 | 5.82 |
| Sputnik fp16 | 56.3 | 45.9 | 35.8 | 27.4 | 19.5 | 9.62 |
| Sputnik fp32 | 105.5 | 85.0 | 65.4 | 44.0 | 31.9 | 19.22 |
| cuSPARSE CSR ALG3 | 286.7 | 236.4 | 183.6 | 136.9 | 80.9 | 14.41 |
| cuSPARSE CSR ALG2 | 1067.9 | 1053.5 | 993.5 | 802.8 | 516.1 | 14.41 |
| cuSPARSE CSR default/ALG1 | 7090.0 | 4447.1 | 2547.4 | 1194.0 | 440.0 | 14.41 |

## W = 4096 x 11008  (dense fp16 = 90.2 MB)

| kernel (sparsity-independent) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| cuBLAS dense fp16 (cublasGemmEx) | 100.1 | 100.3 | 100.3 | 100.6 | 101.4 | 114.0 |
| cuBLAS dense fp16 (torch) | 99.6 | 101.4 | 101.4 | 108.5 | 108.5 | 106.5 |
| cuSPARSELt 2:4 (best alg) | - | - | - | 78.0 | 76.8 | 74.8 |
| cuSPARSELt 2:4 (default alg) | - | - | - | 118.8 | 119.8 | 124.9 |
| CUTLASS 2:4 (torch) | - | - | - | 143.4 | 143.4 | 145.0 |
| dense GEMM (ours) | 99.0 | - | - | 100.0 | 101.0 | 103.0 |

**N = 1** (cuBLAS dense: 100.1 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM re-impl (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 27.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 27.0 | 9.61 |
| MACKO-SpMV official (N=1, CUDA cores) | 64.5 | 53.2 | 40.9 | 29.6 | 20.4 | 6.02 |
| DASP official (N=1, TC; WARM-L2 self-timed) | 150.0 | 122.4 | 91.3 | 24.5 | 16.8 | - |
| bitmap (ours) | 59.0 | 53.0 | 49.0 | 46.0 | 44.0 | 5.82 |
| Sputnik fp32 | 307.5 | 247.6 | 185.3 | 123.7 | 62.1 | 19.21 |
| cuSPARSE CSR ALG3 | 151.5 | 122.9 | 94.9 | 66.6 | 38.9 | 14.40 |
| cuSPARSE CSR ALG2 | 313.3 | 197.4 | 116.7 | 69.6 | 36.9 | 14.40 |
| cuSPARSE CSR default/ALG1 | 313.0 | 197.4 | 116.8 | 69.6 | 36.9 | 14.40 |
| cuSPARSE CSR SpMV (N=1) | 313.1 | 197.5 | 116.7 | 69.6 | 36.9 | 14.40 |

**N = 2** (cuBLAS dense: 100.3 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 146.6 | 119.8 | 87.0 | 58.3 | 30.7 | 9.61 |
| Sputnik fp32 | 269.3 | 223.2 | 163.8 | 108.2 | 53.1 | 19.21 |
| cuSPARSE CSR ALG3 | 216.1 | 175.1 | 129.0 | 85.9 | 42.0 | 14.40 |
| cuSPARSE CSR ALG2 | 1124.3 | 884.7 | 650.2 | 419.0 | 218.1 | 14.40 |
| cuSPARSE CSR default/ALG1 | 32895.8 | 20694.8 | 10520.6 | 3156.9 | 807.5 | 14.40 |

**N = 4** (cuBLAS dense: 100.3 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 148.3 | 120.8 | 89.0 | 59.0 | 31.6 | 9.61 |
| Sputnik fp32 | 275.5 | 228.1 | 166.6 | 111.5 | 54.6 | 19.21 |
| cuSPARSE CSR ALG3 | 219.9 | 178.1 | 130.9 | 86.0 | 44.0 | 14.40 |
| cuSPARSE CSR ALG2 | 1124.3 | 885.8 | 651.3 | 417.8 | 221.2 | 14.40 |
| cuSPARSE CSR default/ALG1 | 33114.3 | 20866.0 | 10745.9 | 3196.7 | 854.0 | 14.40 |

**N = 8** (cuBLAS dense: 100.6 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 106.1! | 84.6 | 63.5 | 44.9 | 26.6 | 9.61 |
| Flash-LLM official (no reorder) | 106.2! | 84.9 | 63.5 | 44.9 | 26.6 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 106.4 | 85.0 | 64.3 | 45.8 | 26.9 | 9.61 |
| Flash-LLM re-impl (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 27.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 27.0 | 9.61 |
| SpInfer official | 61.4 | 52.2 | 43.9 | 36.6 | 33.7 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 187.4 | 158.7 | 128.7 | 95.1 | 58.4 | 9.60 |
| bitmap (ours) | 59.0 | 53.0 | 49.0 | 46.0 | 44.0 | 5.82 |
| Sputnik fp16 | 150.5 | 123.6 | 91.1 | 60.4 | 33.8 | 9.61 |
| Sputnik fp32 | 276.5 | 228.4 | 166.9 | 111.6 | 55.3 | 19.21 |
| cuSPARSE CSR ALG3 | 226.5 | 184.3 | 139.0 | 97.3 | 57.2 | 14.40 |
| cuSPARSE CSR ALG2 | 1287.9 | 1007.5 | 739.2 | 487.4 | 279.6 | 14.40 |
| cuSPARSE CSR default/ALG1 | 33308.7 | 21274.4 | 11297.6 | 3803.1 | 980.0 | 14.40 |

**N = 16** (cuBLAS dense: 101.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 108.5! | 86.0 | 63.5 | 45.1 | 27.2 | 9.61 |
| Flash-LLM official (no reorder) | 108.5! | 85.8 | 64.2 | 45.1 | 27.0 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 107.5 | 85.9 | 64.5 | 45.7 | 27.6 | 9.61 |
| Flash-LLM re-impl (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 29.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 97.0 | 78.0 | 59.0 | 40.0 | 29.0 | 9.61 |
| SpInfer official | 61.4 | 52.1 | 43.0 | 36.9 | 34.7 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 436.2 | 358.1 | 270.6 | 176.1 | 87.0 | 9.86 |
| bitmap (ours) | 60.0 | 55.0 | 51.0 | 48.0 | 46.0 | 5.82 |
| Sputnik fp16 | 148.5 | 118.8 | 87.7 | 59.4 | 37.9 | 9.61 |
| Sputnik fp32 | 285.7 | 235.7 | 174.1 | 114.7 | 57.5 | 19.21 |
| cuSPARSE CSR ALG3 | 396.3 | 325.0 | 252.8 | 176.1 | 96.9 | 14.40 |
| cuSPARSE CSR ALG2 | 1631.0 | 1311.7 | 1040.4 | 800.7 | 534.5 | 14.40 |
| cuSPARSE CSR default/ALG1 | 33054.7 | 21166.1 | 11886.4 | 4775.7 | 1195.0 | 14.40 |

**N = 32** (cuBLAS dense: 114.0 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 112.6! | 88.0 | 65.5 | 46.1 | 34.8 | 9.61 |
| Flash-LLM official (no reorder) | 112.6! | 87.9 | 65.5 | 46.1 | 34.8 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 109.4 | 88.1 | 65.5 | 46.8 | 34.8 | 9.61 |
| Flash-LLM re-impl (ours) | 98.0 | 78.0 | 60.0 | 42.0 | 33.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 98.0 | 78.0 | 60.0 | 42.0 | 33.0 | 9.61 |
| SpInfer official | 62.2 | 53.1 | 44.4 | 39.9 | 38.5 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 428.4 | 328.8 | 236.5 | 158.7 | 74.8 | 9.61 |
| bitmap (ours) | 61.0 | 56.0 | 53.0 | 51.0 | 50.0 | 5.82 |
| Sputnik fp16 | 157.7 | 126.7 | 92.2 | 62.5 | 40.8 | 9.61 |
| Sputnik fp32 | 303.1 | 253.9 | 186.3 | 132.2 | 86.8 | 19.21 |
| cuSPARSE CSR ALG3 | 788.5 | 644.1 | 498.4 | 345.1 | 186.1 | 14.40 |
| cuSPARSE CSR ALG2 | 3625.0 | 4299.8 | 4194.7 | 3101.7 | 1704.9 | 14.40 |
| cuSPARSE CSR default/ALG1 | 69961.0 | 45052.9 | 25003.0 | 9712.8 | 2411.5 | 14.40 |

## W = 11008 x 4096  (dense fp16 = 90.2 MB)

| kernel (sparsity-independent) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| cuBLAS dense fp16 (cublasGemmEx) | 99.0 | 102.4 | 103.2 | 100.6 | 102.1 | 102.4 |
| cuBLAS dense fp16 (torch) | 98.3 | 110.6 | 110.6 | 111.6 | 99.4 | 100.3 |
| cuSPARSELt 2:4 (best alg) | - | - | - | 62.1 | 62.0 | 62.5 |
| cuSPARSELt 2:4 (default alg) | - | - | - | 66.6 | 67.6 | 67.6 |
| CUTLASS 2:4 (torch) | - | - | - | 65.7 | 65.5 | 65.5 |
| dense GEMM (ours) | 100.0 | - | - | 101.0 | 105.0 | 110.0 |

**N = 1** (cuBLAS dense: 99.0 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM re-impl (ours) | 101.0 | 81.0 | 59.0 | 40.0 | 31.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 101.0 | 80.0 | 59.0 | 40.0 | 31.0 | 9.61 |
| MACKO-SpMV official (N=1, CUDA cores) | 66.4 | 53.9 | 41.0 | 31.5 | 21.5 | 6.03 |
| DASP official (N=1, TC; WARM-L2 self-timed) | 156.2 | 129.8 | 94.4 | 28.4 | 17.4 | - |
| bitmap (ours) | 74.0 | 68.0 | 63.0 | 60.0 | 58.0 | 5.82 |
| Sputnik fp32 | 271.4 | 220.2 | 163.8 | 108.5 | 55.3 | 19.22 |
| cuSPARSE CSR ALG3 | 151.6 | 123.0 | 95.1 | 66.7 | 38.9 | 14.41 |
| cuSPARSE CSR ALG2 | 155.7 | 122.0 | 92.2 | 63.5 | 34.8 | 14.41 |
| cuSPARSE CSR default/ALG1 | 155.7 | 122.7 | 92.8 | 63.5 | 34.8 | 14.41 |
| cuSPARSE CSR SpMV (N=1) | 155.7 | 122.6 | 92.5 | 63.5 | 34.8 | 14.41 |

**N = 2** (cuBLAS dense: 102.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 171.9 | 129.0 | 96.3 | 62.3 | 32.0 | 9.62 |
| Sputnik fp32 | 280.7 | 227.3 | 168.9 | 109.5 | 55.3 | 19.22 |
| cuSPARSE CSR ALG3 | 219.1 | 175.3 | 133.0 | 87.0 | 44.0 | 14.41 |
| cuSPARSE CSR ALG2 | 1032.1 | 806.9 | 606.2 | 421.9 | 213.2 | 14.41 |
| cuSPARSE CSR default/ALG1 | 7521.5 | 4811.0 | 2694.1 | 1197.3 | 280.4 | 14.41 |

**N = 4** (cuBLAS dense: 103.2 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 171.0 | 128.0 | 97.3 | 62.5 | 32.5 | 9.62 |
| Sputnik fp32 | 268.0 | 214.8 | 160.6 | 105.4 | 51.2 | 19.22 |
| cuSPARSE CSR ALG3 | 220.1 | 176.1 | 134.0 | 88.1 | 46.1 | 14.41 |
| cuSPARSE CSR ALG2 | 1127.1 | 873.5 | 635.9 | 428.0 | 216.2 | 14.41 |
| cuSPARSE CSR default/ALG1 | 8893.4 | 5578.4 | 3005.3 | 1332.0 | 344.1 | 14.41 |

**N = 8** (cuBLAS dense: 100.6 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 106.3! | 84.0 | 63.4 | 44.9 | 28.6 | 9.61 |
| Flash-LLM official (no reorder) | 106.1! | 84.1 | 63.4 | 44.8 | 28.6 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 105.5 | 84.0 | 63.4 | 44.7 | 28.7 | 9.61 |
| Flash-LLM re-impl (ours) | 101.0 | 81.0 | 59.0 | 40.0 | 31.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 101.0 | 80.0 | 59.0 | 40.0 | 31.0 | 9.61 |
| SpInfer official | 61.2 | 52.0 | 43.0 | 36.5 | 33.0 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 186.6 | 153.6 | 122.9 | 88.1 | 56.4 | 9.61 |
| bitmap (ours) | 74.0 | 68.0 | 63.0 | 60.0 | 58.0 | 5.82 |
| Sputnik fp16 | 167.9 | 129.0 | 97.3 | 63.4 | 33.6 | 9.62 |
| Sputnik fp32 | 268.2 | 216.0 | 161.8 | 106.3 | 52.1 | 19.22 |
| cuSPARSE CSR ALG3 | 234.5 | 191.8 | 146.4 | 102.6 | 61.3 | 14.41 |
| cuSPARSE CSR ALG2 | 1306.8 | 1013.7 | 724.0 | 460.6 | 236.5 | 14.41 |
| cuSPARSE CSR default/ALG1 | 9368.5 | 5678.1 | 3083.0 | 1320.7 | 439.3 | 14.41 |

**N = 16** (cuBLAS dense: 102.1 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 108.2! | 85.8 | 63.5 | 45.1 | 30.4 | 9.61 |
| Flash-LLM official (no reorder) | 108.2! | 85.7 | 63.5 | 45.1 | 29.7 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 107.7 | 85.0 | 63.5 | 45.1 | 30.5 | 9.61 |
| Flash-LLM re-impl (ours) | 105.0 | 86.0 | 67.0 | 49.0 | 36.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 105.0 | 86.0 | 67.0 | 48.0 | 36.0 | 9.61 |
| SpInfer official | 61.4 | 52.3 | 44.0 | 37.0 | 34.1 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 361.5 | 291.8 | 214.0 | 135.2 | 55.4 | 9.64 |
| bitmap (ours) | 76.0 | 70.0 | 66.0 | 63.0 | 61.0 | 5.82 |
| Sputnik fp16 | 139.3 | 110.4 | 82.9 | 54.3 | 28.7 | 9.62 |
| Sputnik fp32 | 305.1 | 248.6 | 184.3 | 120.8 | 60.2 | 19.22 |
| cuSPARSE CSR ALG3 | 428.0 | 351.3 | 274.3 | 191.7 | 113.7 | 14.41 |
| cuSPARSE CSR ALG2 | 1638.1 | 1301.3 | 974.0 | 655.4 | 375.8 | 14.41 |
| cuSPARSE CSR default/ALG1 | 11587.5 | 7137.3 | 4182.0 | 1921.7 | 674.7 | 14.41 |

**N = 32** (cuBLAS dense: 102.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 112.6! | 88.1 | 65.4 | 49.2 | 41.0 | 9.61 |
| Flash-LLM official (no reorder) | 112.5! | 88.1 | 65.4 | 49.2 | 41.1 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 110.5 | 87.8 | 65.4 | 49.5 | 41.2 | 9.61 |
| Flash-LLM re-impl (ours) | 107.0 | 87.0 | 69.0 | 51.0 | 41.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 107.0 | 88.0 | 68.0 | 51.0 | 41.0 | 9.61 |
| SpInfer official | 62.5 | 54.3 | 47.4 | 42.0 | 39.9 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 351.2 | 266.2 | 196.5 | 118.6 | 56.3 | 9.63 |
| bitmap (ours) | 77.0 | 72.0 | 68.0 | 67.0 | 65.0 | 5.82 |
| Sputnik fp16 | 145.4 | 115.6 | 86.0 | 55.3 | 32.4 | 9.62 |
| Sputnik fp32 | 283.6 | 228.1 | 173.1 | 109.6 | 55.3 | 19.22 |
| cuSPARSE CSR ALG3 | 780.3 | 641.1 | 499.7 | 349.9 | 200.7 | 14.41 |
| cuSPARSE CSR ALG2 | 3013.9 | 3053.6 | 2894.8 | 2258.1 | 1306.6 | 14.41 |
| cuSPARSE CSR default/ALG1 | 24296.5 | 14743.5 | 8431.6 | 3948.5 | 1270.8 | 14.41 |

## W = 4096 x 16384  (dense fp16 = 134.2 MB)

| kernel (sparsity-independent) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| cuBLAS dense fp16 (cublasGemmEx) | 146.0 | 151.3 | 151.4 | 151.6 | 152.6 | 163.8 |
| cuBLAS dense fp16 (torch) | 145.8 | 150.3 | 150.5 | 159.7 | 159.7 | 156.8 |
| cuSPARSELt 2:4 (best alg) | - | - | - | 113.7 | 109.6 | 110.6 |
| cuSPARSELt 2:4 (default alg) | - | - | - | 171.0 | 171.9 | 177.1 |
| CUTLASS 2:4 (torch) | - | - | - | 214.2 | 214.7 | 205.0 |
| dense GEMM (ours) | 147.0 | - | - | 148.0 | 149.0 | 152.0 |

**N = 1** (cuBLAS dense: 146.0 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 39.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 39.0 | 9.61 |
| MACKO-SpMV official (N=1, CUDA cores) | 95.2 | 75.9 | 58.4 | 41.8 | 27.4 | 6.02 |
| DASP official (N=1, TC; WARM-L2 self-timed) | 219.5 | 176.6 | 135.5 | 90.3 | 22.1 | - |
| bitmap (ours) | 87.0 | 78.0 | 72.0 | 68.0 | 64.0 | 5.82 |
| Sputnik fp32 | 460.8 | 367.6 | 281.6 | 186.2 | 92.2 | 19.21 |
| cuSPARSE CSR ALG3 | 220.2 | 178.0 | 136.1 | 94.2 | 52.2 | 14.40 |
| cuSPARSE CSR ALG2 | 678.9 | 441.3 | 247.8 | 116.3 | 52.2 | 14.40 |
| cuSPARSE CSR default/ALG1 | 677.9 | 441.9 | 248.7 | 115.7 | 52.2 | 14.40 |
| cuSPARSE CSR SpMV (N=1) | 678.9 | 442.4 | 247.8 | 115.9 | 52.2 | 14.40 |

**N = 2** (cuBLAS dense: 151.3 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 217.1 | 179.2 | 132.1 | 86.0 | 44.0 | 9.61 |
| Sputnik fp32 | 403.5 | 321.5 | 255.0 | 163.8 | 78.8 | 19.21 |
| cuSPARSE CSR ALG3 | 322.6 | 262.1 | 194.6 | 130.1 | 62.1 | 14.40 |
| cuSPARSE CSR ALG2 | 1715.2 | 1350.7 | 995.3 | 643.2 | 325.7 | 14.40 |
| cuSPARSE CSR default/ALG1 | 75064.3 | 47509.5 | 25966.6 | 10257.0 | 1755.3 | 14.40 |

**N = 4** (cuBLAS dense: 151.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 219.1 | 180.9 | 133.1 | 87.0 | 44.7 | 9.61 |
| Sputnik fp32 | 412.7 | 327.6 | 261.1 | 167.9 | 80.9 | 19.21 |
| cuSPARSE CSR ALG3 | 325.3 | 264.2 | 198.5 | 131.4 | 62.5 | 14.40 |
| cuSPARSE CSR ALG2 | 1965.1 | 1541.1 | 1124.3 | 719.9 | 345.1 | 14.40 |
| cuSPARSE CSR default/ALG1 | 79033.3 | 50663.5 | 28275.5 | 11803.6 | 2210.1 | 14.40 |

**N = 8** (cuBLAS dense: 151.6 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 154.4! | 123.9 | 93.8 | 62.5 | 35.8 | 9.61 |
| Flash-LLM official (no reorder) | 154.5! | 123.9 | 93.9 | 63.1 | 35.8 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 153.2 | 124.9 | 94.2 | 63.5 | 36.5 | 9.61 |
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 39.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 39.0 | 9.61 |
| SpInfer official | 89.1 | 74.4 | 60.4 | 50.2 | 46.1 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 275.5 | 231.4 | 184.3 | 137.2 | 85.0 | 9.60 |
| bitmap (ours) | 88.0 | 78.0 | 72.0 | 67.0 | 64.0 | 5.82 |
| Sputnik fp16 | 222.1 | 182.6 | 136.1 | 88.8 | 47.1 | 9.61 |
| Sputnik fp32 | 412.4 | 328.7 | 260.0 | 170.0 | 81.7 | 19.21 |
| cuSPARSE CSR ALG3 | 343.1 | 280.6 | 210.8 | 145.0 | 78.8 | 14.40 |
| cuSPARSE CSR ALG2 | 2229.4 | 1741.8 | 1257.5 | 840.7 | 497.4 | 14.40 |
| cuSPARSE CSR default/ALG1 | 79303.7 | 51112.6 | 28730.4 | 12368.9 | 2504.7 | 14.40 |

**N = 16** (cuBLAS dense: 152.6 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 156.3! | 125.6 | 94.9 | 63.5 | 35.8 | 9.61 |
| Flash-LLM official (no reorder) | 155.7! | 125.6 | 94.5 | 63.5 | 36.5 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 154.6 | 126.0 | 94.4 | 63.5 | 36.9 | 9.61 |
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 43.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 42.0 | 9.61 |
| SpInfer official | 90.1 | 74.5 | 61.1 | 51.2 | 48.1 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 657.4 | 542.7 | 404.5 | 268.3 | 129.0 | 9.83 |
| bitmap (ours) | 89.0 | 80.0 | 74.0 | 70.0 | 67.0 | 5.82 |
| Sputnik fp16 | 215.0 | 180.3 | 132.8 | 86.0 | 53.9 | 9.61 |
| Sputnik fp32 | 426.0 | 340.0 | 266.3 | 175.1 | 86.0 | 19.21 |
| cuSPARSE CSR ALG3 | 596.8 | 487.4 | 373.8 | 258.1 | 140.3 | 14.40 |
| cuSPARSE CSR ALG2 | 2510.8 | 2028.5 | 1664.7 | 1320.0 | 870.1 | 14.40 |
| cuSPARSE CSR default/ALG1 | 78651.4 | 50909.9 | 28837.9 | 12715.3 | 2720.5 | 14.40 |

**N = 32** (cuBLAS dense: 163.8 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 159.8! | 129.0 | 98.0 | 64.5 | 47.1 | 9.61 |
| Flash-LLM official (no reorder) | 159.8! | 129.0 | 98.1 | 64.5 | 47.1 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 157.7 | 129.0 | 97.5 | 64.5 | 47.1 | 9.61 |
| Flash-LLM re-impl (ours) | 144.0 | 116.0 | 88.0 | 60.0 | 47.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 144.0 | 116.0 | 88.0 | 60.0 | 47.0 | 9.61 |
| SpInfer official | 92.2 | 76.4 | 62.4 | 55.1 | 53.1 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 616.6 | 495.6 | 372.7 | 243.7 | 111.6 | 9.61 |
| bitmap (ours) | 90.0 | 82.0 | 77.0 | 74.0 | 72.0 | 5.82 |
| Sputnik fp16 | 232.2 | 191.9 | 141.3 | 92.2 | 59.6 | 9.61 |
| Sputnik fp32 | 458.8 | 385.1 | 305.9 | 210.9 | 134.1 | 19.21 |
| cuSPARSE CSR ALG3 | 1179.7 | 963.3 | 737.3 | 507.7 | 274.4 | 14.40 |
| cuSPARSE CSR ALG2 | 5593.1 | 6924.3 | 6916.0 | 5047.1 | 2647.9 | 14.40 |
| cuSPARSE CSR default/ALG1 | 156422.1 | 102268.9 | 58217.5 | 26286.1 | 6070.3 | 14.40 |

## W = 16384 x 4096  (dense fp16 = 134.2 MB)

| kernel (sparsity-independent) | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| cuBLAS dense fp16 (cublasGemmEx) | 144.4 | 145.7 | 146.3 | 146.4 | 147.5 | 152.9 |
| cuBLAS dense fp16 (torch) | 144.4 | 146.5 | 147.5 | 152.2 | 149.5 | 148.5 |
| cuSPARSELt 2:4 (best alg) | - | - | - | 89.1 | 88.1 | 88.8 |
| cuSPARSELt 2:4 (default alg) | - | - | - | 94.2 | 92.2 | 93.2 |
| CUTLASS 2:4 (torch) | - | - | - | 93.2 | 92.4 | 92.2 |
| dense GEMM (ours) | 148.0 | - | - | 150.0 | 152.0 | 156.0 |

**N = 1** (cuBLAS dense: 144.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 86.0 | 59.0 | 39.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 40.0 | 9.61 |
| MACKO-SpMV official (N=1, CUDA cores) | 95.9 | 77.6 | 59.6 | 44.0 | 28.9 | 6.03 |
| DASP official (N=1, TC; WARM-L2 self-timed) | 230.8 | 191.1 | 138.7 | 111.2 | 23.8 | - |
| bitmap (ours) | 87.0 | 78.0 | 71.0 | 68.0 | 64.0 | 5.82 |
| Sputnik fp32 | 402.4 | 323.6 | 241.7 | 160.8 | 81.1 | 19.22 |
| cuSPARSE CSR ALG3 | 220.2 | 178.1 | 136.3 | 94.2 | 52.2 | 14.41 |
| cuSPARSE CSR ALG2 | 221.2 | 178.2 | 134.9 | 91.9 | 48.1 | 14.41 |
| cuSPARSE CSR default/ALG1 | 221.2 | 178.2 | 134.9 | 92.0 | 48.5 | 14.41 |
| cuSPARSE CSR SpMV (N=1) | 221.2 | 178.2 | 134.8 | 91.9 | 48.3 | 14.41 |

**N = 2** (cuBLAS dense: 145.7 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 201.7 | 160.8 | 120.8 | 79.9 | 41.8 | 9.62 |
| Sputnik fp32 | 405.5 | 326.7 | 242.9 | 158.7 | 79.9 | 19.22 |
| cuSPARSE CSR ALG3 | 325.7 | 260.3 | 196.3 | 130.1 | 65.5 | 14.41 |
| cuSPARSE CSR ALG2 | 1521.6 | 1188.9 | 883.8 | 623.6 | 314.1 | 14.41 |
| cuSPARSE CSR default/ALG1 | 9883.0 | 6734.8 | 3770.4 | 1676.2 | 364.5 | 14.41 |

**N = 4** (cuBLAS dense: 146.3 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Sputnik fp16 | 202.5 | 160.8 | 121.7 | 80.1 | 41.9 | 9.62 |
| Sputnik fp32 | 399.4 | 323.6 | 242.5 | 161.8 | 80.6 | 19.22 |
| cuSPARSE CSR ALG3 | 325.6 | 262.9 | 196.6 | 130.7 | 66.6 | 14.41 |
| cuSPARSE CSR ALG2 | 1559.5 | 1216.5 | 890.9 | 619.5 | 315.2 | 14.41 |
| cuSPARSE CSR default/ALG1 | 11051.0 | 6705.1 | 3708.6 | 1776.6 | 436.9 | 14.41 |

**N = 8** (cuBLAS dense: 146.4 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 154.6! | 121.9 | 91.1 | 62.8 | 35.8 | 9.61 |
| Flash-LLM official (no reorder) | 154.6! | 121.9 | 91.1 | 63.2 | 35.8 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 151.4 | 121.9 | 91.1 | 62.7 | 35.8 | 9.61 |
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 39.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 38.0 | 9.61 |
| SpInfer official | 88.3 | 73.6 | 59.4 | 48.1 | 44.0 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 273.4 | 225.3 | 178.2 | 128.0 | 82.9 | 9.61 |
| bitmap (ours) | 87.0 | 78.0 | 71.0 | 67.0 | 64.0 | 5.82 |
| Sputnik fp16 | 203.8 | 161.8 | 121.9 | 80.6 | 42.9 | 9.62 |
| Sputnik fp32 | 409.6 | 331.8 | 248.8 | 166.9 | 82.8 | 19.22 |
| cuSPARSE CSR ALG3 | 338.7 | 269.4 | 204.8 | 138.1 | 80.8 | 14.41 |
| cuSPARSE CSR ALG2 | 1828.9 | 1435.5 | 1055.0 | 656.4 | 344.1 | 14.41 |
| cuSPARSE CSR default/ALG1 | 12739.6 | 7968.5 | 4585.5 | 2071.5 | 609.3 | 14.41 |

**N = 16** (cuBLAS dense: 147.5 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 154.6! | 123.5 | 92.2 | 63.5 | 36.6 | 9.61 |
| Flash-LLM official (no reorder) | 154.6! | 123.5 | 92.2 | 63.5 | 36.5 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 152.4 | 122.9 | 92.2 | 63.5 | 36.5 | 9.61 |
| Flash-LLM re-impl (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 42.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 143.0 | 115.0 | 87.0 | 59.0 | 42.0 | 9.61 |
| SpInfer official | 89.1 | 73.7 | 60.3 | 49.1 | 45.9 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 528.8 | 427.0 | 316.4 | 200.9 | 87.0 | 9.63 |
| bitmap (ours) | 88.0 | 80.0 | 74.0 | 70.0 | 67.0 | 5.82 |
| Sputnik fp16 | 222.2 | 180.1 | 134.3 | 90.0 | 48.1 | 9.62 |
| Sputnik fp32 | 410.3 | 331.8 | 248.8 | 164.9 | 80.8 | 19.22 |
| cuSPARSE CSR ALG3 | 573.4 | 471.8 | 366.6 | 258.1 | 152.7 | 14.41 |
| cuSPARSE CSR ALG2 | 2434.1 | 1934.3 | 1447.9 | 964.8 | 542.7 | 14.41 |
| cuSPARSE CSR default/ALG1 | 15175.7 | 9655.4 | 5862.4 | 2801.7 | 864.3 | 14.41 |

**N = 32** (cuBLAS dense: 152.9 us): us at sparsity 50 / 60 / 70 / 80 / 90 %

| kernel | 50% | 60% | 70% | 80% | 90% | bits/w @70% |
|---|---|---|---|---|---|---|
| Flash-LLM official (reorder) | 161.8! | 129.0 | 96.9 | 65.2 | 47.1 | 9.61 |
| Flash-LLM official (no reorder) | 161.8! | 129.0 | 96.9 | 65.2 | 47.2 | 9.61 |
| Flash-LLM (SpInfer-bundled copy) | 153.7 | 129.0 | 98.3 | 65.2 | 47.2 | 9.61 |
| Flash-LLM re-impl (ours) | 144.0 | 116.0 | 88.0 | 60.0 | 48.0 | 9.61 |
| Flash-LLM re-impl + reorder (ours) | 144.0 | 115.0 | 88.0 | 60.0 | 47.0 | 9.61 |
| SpInfer official | 91.1 | 75.8 | 62.5 | 55.2 | 53.2 | 5.85 |
| GeneralSparse official (ATC'25, CUDA cores) | 519.0 | 397.3 | 291.8 | 174.1 | 79.9 | 9.63 |
| bitmap (ours) | 89.0 | 82.0 | 77.0 | 75.0 | 72.0 | 5.82 |
| Sputnik fp16 | 241.3 | 192.5 | 145.4 | 94.1 | 57.3 | 9.62 |
| Sputnik fp32 | 509.9 | 420.9 | 321.5 | 227.2 | 118.8 | 19.22 |
| cuSPARSE CSR ALG3 | 1137.4 | 935.6 | 728.8 | 509.9 | 285.7 | 14.41 |
| cuSPARSE CSR ALG2 | 4253.3 | 4339.5 | 4179.9 | 3272.5 | 1916.9 | 14.41 |
| cuSPARSE CSR default/ALG1 | 32292.0 | 20525.0 | 11859.0 | 5512.8 | 1746.8 | 14.41 |

## Observations (RTX 4090, cold L2, random sparsity)

- **cuBLAS dense** is 100-101 us for the 90 MB LLaMA MLP shapes at N <= 16 (~900 GB/s, DRAM-bound), 114 us at N=32.
- **Official Flash-LLM** beats dense only from 60% sparsity on (63.5 us at 70%, 26.6 us at 90% for 4096x11008 N=8:
  710-850 GB/s of its 9.6-bit/weight format). At **50% it is both slower than cuBLAS and wrong** (register-tile
  overflow, see flash_llm/NOTES.md). N = 1, 2, 4 are not supported. Reordering makes no difference here.
- **SpInfer** is the strongest published kernel at 50-80% (61 / 44 / 37 us at 50 / 70 / 80% for 4096x11008 N=8, with a
  5.9-bit/weight format at 70%) but flattens at 90% (33.7 us, 2.65 bits/weight = only ~440 GB/s of format: it becomes
  compute/issue-bound, and Flash-LLM overtakes it at 90%).
- **Sputnik fp16** (CUDA cores) is 1.4x slower than Flash-LLM at 70% and never beats cuBLAS below 80%; it does support
  all N >= 2 with flat cost. **cuSPARSE CSR**: only ALG3 is usable for N >= 2 and its cost grows ~linearly with N
  (2x dense at N=8/70%); ALG_DEFAULT/ALG1 are 100-300x slower than dense (fp16 atomics). At N = 1 cuSPARSE SpMV is
  bandwidth-bound on 14.4 bits/weight (117 us at 70% vs 100 us dense).
- **cuSPARSELt 2:4** (best algorithm from the search) is 75-78 us for the 90 MB shapes at N in {8,16,32}: 1.3x over dense
  with a 9.0 bit/weight format (~650 GB/s); torch's default algorithm id is 1.5x slower than the searched one; the
  CUTLASS 2:4 path is slower than dense.
- **Our re-implementation vs official Flash-LLM** (table below): ours is 7% faster in the median (ratio 0.93), 10-25%
  faster at 4096x4096 and at 50-80% elsewhere, and 0-20% slower at 90% for the tall/wide shapes (where the official
  kernel's Split_K=8 and 2x larger M-tile hide latency better). So the Flash-LLM numbers measured so far in this program
  were slightly optimistic for Flash-LLM at <= 80% and slightly pessimistic at 90%; the bottleneck conclusions hold.
  Both our bitmap kernel and SpInfer's bitmap format are 5.8-5.9 bits/weight at 70%; SpInfer is faster than our bitmap
  kernel at 70-90% (43.9 vs 49 us, 33.7 vs 44 us) and equal at 50%.


## Our Flash-LLM re-implementation vs the official kernel

Ratio = ours / official (median us). < 1: ours faster. Official = `flashllm` (with reordering) at its best Split_K; ours = `flashllm_reimpl` (Tiled-CSL, BLOCKS_PER_SM=4). Both read the same random matrix.

| shape | N | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|
| 4096x4096 | 8 | 37.0 / 43.8! = 0.84 | 30.0 / 35.8 = 0.84 | 23.0 / 27.6 = 0.83 | 16.0 / 20.5 = 0.78 | 11.0 / 13.3 = 0.83 |
| 4096x4096 | 16 | 37.0 / 45.1! = 0.82 | 30.0 / 36.6 = 0.82 | 23.0 / 27.6 = 0.83 | 16.0 / 21.2 = 0.75 | 12.0 / 14.2 = 0.84 |
| 4096x4096 | 32 | 38.0 / 45.9! = 0.83 | 31.0 / 37.9 = 0.82 | 24.0 / 29.7 = 0.81 | 18.0 / 22.5 = 0.80 | 14.0 / 17.4 = 0.80 |
| 4096x11008 | 8 | 97.0 / 106.1! = 0.91 | 78.0 / 84.6 = 0.92 | 59.0 / 63.5 = 0.93 | 40.0 / 44.9 = 0.89 | 27.0 / 26.6 = 1.01 |
| 4096x11008 | 16 | 97.0 / 108.5! = 0.89 | 78.0 / 86.0 = 0.91 | 59.0 / 63.5 = 0.93 | 40.0 / 45.1 = 0.89 | 29.0 / 27.2 = 1.07 |
| 4096x11008 | 32 | 98.0 / 112.6! = 0.87 | 78.0 / 88.0 = 0.89 | 60.0 / 65.5 = 0.92 | 42.0 / 46.1 = 0.91 | 33.0 / 34.8 = 0.95 |
| 11008x4096 | 8 | 101.0 / 106.3! = 0.95 | 81.0 / 84.0 = 0.96 | 59.0 / 63.4 = 0.93 | 40.0 / 44.9 = 0.89 | 31.0 / 28.6 = 1.08 |
| 11008x4096 | 16 | 105.0 / 108.2! = 0.97 | 86.0 / 85.8 = 1.00 | 67.0 / 63.5 = 1.06 | 49.0 / 45.1 = 1.09 | 36.0 / 30.4 = 1.19 |
| 11008x4096 | 32 | 107.0 / 112.6! = 0.95 | 87.0 / 88.1 = 0.99 | 69.0 / 65.4 = 1.05 | 51.0 / 49.2 = 1.04 | 41.0 / 41.0 = 1.00 |
| 4096x16384 | 8 | 143.0 / 154.4! = 0.93 | 115.0 / 123.9 = 0.93 | 87.0 / 93.8 = 0.93 | 59.0 / 62.5 = 0.94 | 39.0 / 35.8 = 1.09 |
| 4096x16384 | 16 | 143.0 / 156.3! = 0.91 | 115.0 / 125.6 = 0.92 | 87.0 / 94.9 = 0.92 | 59.0 / 63.5 = 0.93 | 43.0 / 35.8 = 1.20 |
| 4096x16384 | 32 | 144.0 / 159.8! = 0.90 | 116.0 / 129.0 = 0.90 | 88.0 / 98.0 = 0.90 | 60.0 / 64.5 = 0.93 | 47.0 / 47.1 = 1.00 |
| 16384x4096 | 8 | 143.0 / 154.6! = 0.92 | 115.0 / 121.9 = 0.94 | 87.0 / 91.1 = 0.95 | 59.0 / 62.8 = 0.94 | 39.0 / 35.8 = 1.09 |
| 16384x4096 | 16 | 143.0 / 154.6! = 0.92 | 115.0 / 123.5 = 0.93 | 87.0 / 92.2 = 0.94 | 59.0 / 63.5 = 0.93 | 42.0 / 36.6 = 1.15 |
| 16384x4096 | 32 | 144.0 / 161.8! = 0.89 | 116.0 / 129.0 = 0.90 | 88.0 / 96.9 = 0.91 | 60.0 / 65.2 = 0.92 | 48.0 / 47.1 = 1.02 |

Over 60 (shape, N, sparsity) points with a correct official result: ours/official median 0.93, min 0.75, max 1.20.

# Real pruned weights (weights/manifest_all.json)

Same cold-L2 protocol as above, on the exported layers of OPT-6.7B (blocks 0/16/31: q,k,v,out 4096x4096, fc1 16384x4096, fc2 4096x16384) and LLaMA-2-7B (neuralmagic pruned50-retrained; blocks 0/16/31: q,k,v,o, gate/up 11008x4096, down 4096x11008), masks from Wanda at 50-90% (per-output-row: every row has exactly the same nnz), the SparseGPT-retrained masks of the neuralmagic 50% and 70% checkpoints, and Wanda 2:4 for cuSPARSELt/CUTLASS. Cells: median over layers of the per-layer median latency (us) / median over layers of the speedup vs cuBLAS dense on the same layer. `!` = wrong result on at least one layer. Full rows: results/baselines_real.csv.


## llama2-7b-nm50, sgpt 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | all 12 wrong | all 12 wrong | all 12 wrong | 12 |
| SpInfer official | 4096x4096 | - | - | - | 26.6 / 1.50x (3 crashed) | 27.3 / 1.46x (3 crashed) | 27.6 / 1.55x (3 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 28.0 / 1.45x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 66.1 / 0.60x | 67.0 / 0.60x | 68.5 / 0.58x | 63.5 / 0.63x | 70.7 / 0.60x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 62.7 / 0.65x | 90.6 / 0.44x | 92.4 / 0.43x | 112.2 / 0.36x | 162.7 / 0.25x | 312.8 / 0.14x | 12 |
| cuSPARSE SpMV | 4096x4096 | 64.5 / 0.63x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x11008 | - | - | - | 61.4 / 1.65x | 61.4 / 1.65x | 62.5 / 1.84x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 65.5 / 1.53x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 189.2 / 0.53x | 191.5 / 0.52x | 196.6 / 0.51x | 177.2 / 0.57x | 194.6 / 0.59x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 151.5 / 0.66x | 256.0 / 0.39x | 260.4 / 0.39x | 285.7 / 0.35x | 473.1 / 0.21x | 880.6 / 0.13x | 3 |
| cuSPARSE SpMV | 4096x11008 | 311.3 / 0.32x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | all 6 wrong | all 6 wrong | all 6 wrong | 6 |
| SpInfer official | 11008x4096 | - | - | - | 61.4 / 1.64x | 61.7 / 1.65x | 63.0 / 1.62x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 66.1 / 1.50x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 164.4 / 0.62x | 164.3 / 0.63x | 161.8 / 0.62x | 150.5 / 0.68x | 157.2 / 0.65x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 151.6 / 0.65x | 219.2 / 0.47x | 220.4 / 0.47x | 243.0 / 0.41x | 453.6 / 0.22x | 835.4 / 0.12x | 6 |
| cuSPARSE SpMV | 11008x4096 | 155.7 / 0.64x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt 55%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 39.3 / 1.02x (10 wrong) | 39.9 / 1.00x (10 wrong) | 41.9 / 1.02x (10 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 25.5 / 1.57x (3 crashed) | 25.6 / 1.57x (3 crashed) | 26.3 / 1.62x (3 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 25.6 / 1.57x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 62.9 / 0.63x | 63.3 / 0.63x | 65.0 / 0.61x | 60.5 / 0.66x | 68.1 / 0.63x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 57.3 / 0.71x | 84.0 / 0.48x | 85.5 / 0.47x | 106.9 / 0.37x | 149.0 / 0.27x | 285.2 / 0.15x | 12 |
| cuSPARSE SpMV | 4096x4096 | 58.5 / 0.69x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 96.1 / 1.05x | 97.3 / 1.04x | 100.3 / 1.14x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 56.3 / 1.79x | 56.3 / 1.80x | 57.4 / 2.00x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 60.1 / 1.67x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 170.8 / 0.59x | 172.2 / 0.58x | 177.1 / 0.57x | 157.7 / 0.64x | 175.1 / 0.66x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 137.2 / 0.73x | 233.5 / 0.43x | 237.5 / 0.42x | 264.0 / 0.38x | 431.1 / 0.24x | 804.8 / 0.14x | 3 |
| cuSPARSE SpMV | 4096x11008 | 251.1 / 0.40x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 96.3 / 1.04x | 97.5 / 1.04x | 100.3 / 1.02x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 56.7 / 1.77x | 57.3 / 1.77x | 59.1 / 1.73x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 60.4 / 1.64x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 150.7 / 0.68x | 151.1 / 0.68x | 150.4 / 0.67x | 132.6 / 0.77x | 139.2 / 0.74x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 137.2 / 0.72x | 198.7 / 0.52x | 200.0 / 0.52x | 220.8 / 0.46x | 414.2 / 0.25x | 762.5 / 0.13x | 6 |
| cuSPARSE SpMV | 11008x4096 | 139.3 / 0.71x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt 60%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 35.8 / 1.12x (5 wrong) | 36.6 / 1.09x (5 wrong) | 37.9 / 1.13x (5 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 23.6 / 1.70x (2 crashed) | 23.6 / 1.70x (2 crashed) | 24.6 / 1.74x (2 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 23.6 / 1.71x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 58.8 / 0.68x | 60.2 / 0.66x | 61.4 / 0.65x | 56.8 / 0.70x | 64.5 / 0.66x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 52.2 / 0.78x | 77.8 / 0.51x | 79.8 / 0.50x | 103.4 / 0.39x | 135.3 / 0.30x | 257.0 / 0.17x | 12 |
| cuSPARSE SpMV | 4096x4096 | 53.0 / 0.77x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 84.3 / 1.20x | 86.0 / 1.18x | 88.9 / 1.29x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 52.2 / 1.93x | 52.2 / 1.94x | 53.2 / 2.15x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 55.2 / 1.81x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 159.7 / 0.63x | 162.8 / 0.62x | 166.9 / 0.61x | 148.7 / 0.68x | 164.9 / 0.70x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 122.9 / 0.81x | 217.2 / 0.46x | 220.2 / 0.46x | 246.8 / 0.41x | 402.4 / 0.25x | 739.3 / 0.16x | 3 |
| cuSPARSE SpMV | 4096x11008 | 196.2 / 0.51x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 84.0 / 1.20x | 85.8 / 1.19x | 88.1 / 1.16x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 52.2 / 1.93x | 52.9 / 1.92x | 55.0 / 1.86x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 54.4 / 1.82x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 126.2 / 0.81x | 127.4 / 0.81x | 127.4 / 0.79x | 118.1 / 0.86x | 124.4 / 0.82x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 123.1 / 0.80x | 175.7 / 0.58x | 177.0 / 0.58x | 198.1 / 0.51x | 374.3 / 0.27x | 688.0 / 0.15x | 6 |
| cuSPARSE SpMV | 11008x4096 | 122.0 / 0.81x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt 65%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 32.5 / 1.23x (3 wrong) | 32.8 / 1.22x (3 wrong) | 34.8 / 1.23x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 22.3 / 1.80x (1 crashed) | 22.1 / 1.80x (1 crashed) | 22.8 / 1.88x (1 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 21.5 / 1.87x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 55.3 / 0.72x | 56.3 / 0.71x | 58.3 / 0.69x | 52.7 / 0.76x | 61.5 / 0.69x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 47.1 / 0.86x | 71.5 / 0.56x | 73.3 / 0.54x | 98.2 / 0.41x | 120.6 / 0.33x | 229.2 / 0.19x | 12 |
| cuSPARSE SpMV | 4096x4096 | 46.1 / 0.88x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 73.6 / 1.37x | 73.7 / 1.38x | 75.8 / 1.51x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 47.1 / 2.14x | 47.1 / 2.15x | 49.0 / 2.34x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 49.4 / 2.03x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 149.5 / 0.67x | 153.6 / 0.65x | 156.7 / 0.65x | 138.0 / 0.73x | 153.6 / 0.75x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 108.8 / 0.92x | 197.6 / 0.51x | 200.7 / 0.50x | 224.3 / 0.45x | 366.4 / 0.28x | 665.6 / 0.17x | 3 |
| cuSPARSE SpMV | 4096x11008 | 152.6 / 0.66x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 73.4 / 1.37x | 73.7 / 1.38x | 75.5 / 1.36x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 48.1 / 2.09x | 48.4 / 2.10x | 51.2 / 2.00x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 48.6 / 2.03x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 111.0 / 0.92x | 113.0 / 0.91x | 112.1 / 0.90x | 105.0 / 0.97x | 111.1 / 0.92x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 109.3 / 0.90x | 154.6 / 0.66x | 155.6 / 0.66x | 175.4 / 0.57x | 332.3 / 0.31x | 612.4 / 0.17x | 6 |
| cuSPARSE SpMV | 11008x4096 | 107.2 / 0.92x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt 70%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 27.6 / 1.44x (3 wrong) | 28.5 / 1.40x (3 wrong) | 29.7 / 1.44x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 20.5 / 1.96x | 20.8 / 1.92x | 21.5 / 1.99x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 19.5 / 2.08x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 50.5 / 0.79x | 51.2 / 0.78x | 53.2 / 0.75x | 49.5 / 0.81x | 57.8 / 0.74x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 42.0 / 0.97x | 64.7 / 0.62x | 67.3 / 0.59x | 93.5 / 0.43x | 105.4 / 0.38x | 200.7 / 0.21x | 12 |
| cuSPARSE SpMV | 4096x4096 | 39.9 / 1.01x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 63.5 / 1.59x | 64.3 / 1.58x | 65.5 / 1.75x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 43.0 / 2.35x | 43.0 / 2.36x | 44.7 / 2.57x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 43.3 / 2.31x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 136.2 / 0.74x | 140.3 / 0.72x | 143.4 / 0.71x | 123.9 / 0.82x | 139.3 / 0.82x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 94.6 / 1.06x | 180.2 / 0.56x | 184.2 / 0.54x | 208.9 / 0.48x | 328.7 / 0.31x | 588.8 / 0.19x | 3 |
| cuSPARSE SpMV | 4096x11008 | 116.7 / 0.86x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 63.5 / 1.59x | 63.5 / 1.60x | 65.4 / 1.57x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 43.5 / 2.31x | 44.2 / 2.30x | 48.0 / 2.13x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 43.1 / 2.29x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 96.8 / 1.06x | 95.1 / 1.09x | 95.2 / 1.06x | 94.1 / 1.08x | 100.9 / 1.02x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 95.0 / 1.04x | 132.6 / 0.77x | 133.5 / 0.77x | 152.6 / 0.66x | 290.4 / 0.35x | 534.9 / 0.19x | 6 |
| cuSPARSE SpMV | 11008x4096 | 92.2 / 1.07x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt 75%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 24.3 / 1.64x (2 wrong) | 24.6 / 1.62x (2 wrong) | 25.6 / 1.67x (2 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 18.4 / 2.17x | 19.1 / 2.09x | 20.5 / 2.09x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 17.4 / 2.30x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 46.1 / 0.87x | 47.2 / 0.85x | 49.1 / 0.81x | 45.6 / 0.88x | 53.8 / 0.79x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 36.9 / 1.11x | 57.2 / 0.70x | 59.9 / 0.67x | 85.5 / 0.47x | 90.1 / 0.44x | 171.8 / 0.25x | 12 |
| cuSPARSE SpMV | 4096x4096 | 34.8 / 1.17x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 54.2 / 1.86x | 54.3 / 1.87x | 56.0 / 2.05x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 38.9 / 2.60x | 39.7 / 2.55x | 41.8 / 2.73x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 37.9 / 2.64x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 123.0 / 0.82x | 127.6 / 0.79x | 130.1 / 0.78x | 111.6 / 0.91x | 128.0 / 0.90x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 80.6 / 1.24x | 160.9 / 0.62x | 164.9 / 0.61x | 194.6 / 0.52x | 297.9 / 0.34x | 514.8 / 0.22x | 3 |
| cuSPARSE SpMV | 4096x11008 | 89.1 / 1.12x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 54.0 / 1.86x | 54.3 / 1.87x | 55.9 / 1.83x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 39.9 / 2.52x | 39.9 / 2.54x | 44.8 / 2.28x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 37.9 / 2.61x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 81.9 / 1.25x | 82.3 / 1.25x | 83.4 / 1.21x | 81.7 / 1.24x | 89.7 / 1.14x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 80.9 / 1.22x | 109.5 / 0.94x | 110.6 / 0.93x | 129.7 / 0.78x | 246.8 / 0.41x | 455.1 / 0.22x | 6 |
| cuSPARSE SpMV | 11008x4096 | 77.9 / 1.27x | - | - | - | - | - | 6 |

## llama2-7b-nm50, sgpt_2of4 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 39.9 | 39.9 | 42.8 | 12 |
| cuSPARSELt 2:4 (best alg) | 4096x4096 | 32.8 / 1.22x | 32.8 / 1.22x | 32.8 / 1.31x | 12 |
| CUTLASS 2:4 | 4096x4096 | 58.9 / 0.68x | 58.4 / 0.68x | 58.4 / 0.73x | 12 |
| cuBLAS dense fp16 | 4096x11008 | 101.0 | 101.4 | 114.7 | 3 |
| cuSPARSELt 2:4 (best alg) | 4096x11008 | 78.2 / 1.29x | 78.8 / 1.29x | 78.1 / 1.47x | 3 |
| CUTLASS 2:4 | 4096x11008 | 149.2 / 0.68x | 149.2 / 0.68x | 148.6 / 0.77x | 3 |
| cuBLAS dense fp16 | 11008x4096 | 100.6 | 101.6 | 102.4 | 6 |
| cuSPARSELt 2:4 (best alg) | 11008x4096 | 61.4 / 1.64x | 61.4 / 1.65x | 61.4 / 1.67x | 6 |
| CUTLASS 2:4 | 11008x4096 | 66.6 / 1.51x | 66.6 / 1.53x | 66.6 / 1.54x | 6 |

## llama2-7b-nm50, sparsegpt_retrained 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | all 12 wrong | all 12 wrong | all 12 wrong | 12 |
| SpInfer official | 4096x4096 | - | - | - | 26.6 / 1.50x (3 crashed) | 26.6 / 1.50x (3 crashed) | 27.7 / 1.54x (3 crashed) | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 74.8 / 0.54x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 28.3 / 1.44x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 22.8 / 1.78x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 66.2 / 0.60x | 67.1 / 0.60x | 68.6 / 0.58x | 63.5 / 0.63x | 71.1 / 0.60x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 62.8 / 0.64x | 91.1 / 0.44x | 92.7 / 0.43x | 112.9 / 0.36x | 162.7 / 0.25x | 312.8 / 0.14x | 12 |
| cuSPARSE SpMV | 4096x4096 | 65.2 / 0.63x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x11008 | - | - | - | 61.3 / 1.65x | 61.4 / 1.65x | 62.5 / 1.84x | 3 |
| GeneralSparse official | 4096x11008 | - | - | - | 188.4 / 0.54x | - | - | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 65.5 / 1.53x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 150.1 / 0.66x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 189.3 / 0.53x | 191.5 / 0.52x | 196.6 / 0.51x | 178.2 / 0.57x | 194.6 / 0.59x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 151.5 / 0.66x | 255.2 / 0.39x | 261.1 / 0.38x | 286.9 / 0.35x | 474.1 / 0.21x | 886.8 / 0.13x | 3 |
| cuSPARSE SpMV | 4096x11008 | 312.3 / 0.32x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | all 6 wrong | all 6 wrong | all 6 wrong | 6 |
| SpInfer official | 11008x4096 | - | - | - | 61.4 / 1.64x | 62.3 / 1.63x | 63.0 / 1.63x | 6 |
| GeneralSparse official | 11008x4096 | - | - | - | 183.3 / 0.55x | - | - | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 66.2 / 1.49x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 156.6 / 0.63x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 165.3 / 0.62x | 164.2 / 0.63x | 161.8 / 0.62x | 150.5 / 0.68x | 157.7 / 0.65x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 151.6 / 0.65x | 219.3 / 0.47x | 220.3 / 0.47x | 242.8 / 0.41x | 453.6 / 0.22x | 835.6 / 0.12x | 6 |
| cuSPARSE SpMV | 11008x4096 | 155.7 / 0.64x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 38.9 / 1.03x (10 wrong) | 39.9 / 1.00x (10 wrong) | 41.6 / 1.03x (11 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 25.6 / 1.56x | 25.6 / 1.56x | 26.6 / 1.60x | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 68.6 / 0.58x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 25.9 / 1.55x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 21.7 / 1.88x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 49.6 / 0.81x | 49.6 / 0.81x | 50.6 / 0.79x | 49.0 / 0.82x | 53.7 / 0.80x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 58.3 / 0.69x | 72.3 / 0.55x | 72.7 / 0.55x | 83.8 / 0.48x | 155.7 / 0.26x | 293.5 / 0.15x | 12 |
| cuSPARSE SpMV | 4096x4096 | 59.4 / 0.68x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x11008 | - | - | - | 60.4 / 1.67x | 60.4 / 1.68x | 61.8 / 1.85x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 64.3 / 1.55x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 149.5 / 0.67x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 144.7 / 0.69x | 147.5 / 0.68x | 149.2 / 0.68x | 144.4 / 0.70x | 155.7 / 0.73x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 150.5 / 0.66x | 215.0 / 0.47x | 218.1 / 0.46x | 228.6 / 0.44x | 423.9 / 0.24x | 839.8 / 0.14x | 3 |
| cuSPARSE SpMV | 4096x11008 | 307.2 / 0.32x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | all 6 wrong | all 6 wrong | all 6 wrong | 6 |
| SpInfer official | 11008x4096 | - | - | - | 60.4 / 1.67x | 60.7 / 1.68x | 62.2 / 1.65x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 63.6 / 1.55x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 146.8 / 0.67x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 159.7 / 0.64x | 161.2 / 0.64x | 156.3 / 0.64x | 134.7 / 0.76x | 140.3 / 0.73x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 148.1 / 0.67x | 213.4 / 0.48x | 214.9 / 0.48x | 238.5 / 0.42x | 447.0 / 0.23x | 820.7 / 0.12x | 6 |
| cuSPARSE SpMV | 11008x4096 | 151.7 / 0.65x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 55%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 37.8 / 1.06x (6 wrong) | 38.2 / 1.04x (6 wrong) | 39.7 / 1.08x (6 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 24.6 / 1.63x | 24.6 / 1.63x | 25.6 / 1.67x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 24.4 / 1.67x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 46.1 / 0.87x | 46.1 / 0.87x | 47.1 / 0.85x | 46.1 / 0.87x | 49.5 / 0.86x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 55.3 / 0.74x | 67.6 / 0.59x | 68.5 / 0.58x | 76.7 / 0.52x | 143.3 / 0.28x | 276.8 / 0.15x | 12 |
| cuSPARSE SpMV | 4096x4096 | 55.3 / 0.73x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 96.3 / 1.05x | 98.0 / 1.03x | 100.3 / 1.14x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 56.3 / 1.79x | 56.3 / 1.80x | 57.5 / 1.99x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 59.2 / 1.68x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 131.0 / 0.77x | 133.0 / 0.75x | 135.2 / 0.75x | 130.1 / 0.78x | 141.2 / 0.81x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 137.2 / 0.73x | 197.6 / 0.51x | 198.7 / 0.51x | 209.9 / 0.48x | 389.2 / 0.26x | 768.8 / 0.15x | 3 |
| cuSPARSE SpMV | 4096x11008 | 252.9 / 0.39x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 96.3 / 1.05x | 97.3 / 1.04x | 100.2 / 1.02x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 56.3 / 1.78x | 57.3 / 1.77x | 58.7 / 1.74x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 60.3 / 1.64x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 156.5 / 0.65x | 158.7 / 0.65x | 159.1 / 0.63x | 126.0 / 0.81x | 130.2 / 0.79x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 136.8 / 0.72x | 192.0 / 0.53x | 194.5 / 0.53x | 220.2 / 0.46x | 418.3 / 0.24x | 763.8 / 0.13x | 6 |
| cuSPARSE SpMV | 11008x4096 | 138.8 / 0.71x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 60%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 34.8 / 1.15x (2 wrong) | 35.7 / 1.12x (2 wrong) | 37.3 / 1.15x (2 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 23.3 / 1.71x | 23.6 / 1.70x | 24.5 / 1.75x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 22.0 / 1.83x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 19.6 / 2.07x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 41.0 / 0.98x | 41.0 / 0.98x | 42.2 / 0.95x | 41.4 / 0.97x | 44.3 / 0.97x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 51.4 / 0.79x | 60.3 / 0.66x | 60.8 / 0.66x | 69.3 / 0.58x | 129.0 / 0.31x | 251.5 / 0.17x | 12 |
| cuSPARSE SpMV | 4096x4096 | 50.8 / 0.80x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 84.8 / 1.19x | 85.9 / 1.18x | 89.0 / 1.29x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 51.9 / 1.95x | 52.2 / 1.94x | 53.2 / 2.15x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 53.1 / 1.88x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 123.4 / 0.81x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 117.8 / 0.85x | 119.8 / 0.84x | 121.9 / 0.83x | 118.5 / 0.86x | 125.7 / 0.91x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 123.0 / 0.81x | 176.8 / 0.57x | 178.1 / 0.56x | 189.4 / 0.53x | 354.3 / 0.29x | 696.3 / 0.16x | 3 |
| cuSPARSE SpMV | 4096x11008 | 196.6 / 0.51x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 84.0 / 1.20x | 85.3 / 1.19x | 88.1 / 1.16x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 52.2 / 1.93x | 53.0 / 1.92x | 55.0 / 1.86x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 53.4 / 1.85x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 129.7 / 0.76x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 134.1 / 0.76x | 134.2 / 0.77x | 134.6 / 0.75x | 109.4 / 0.93x | 112.9 / 0.91x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 122.9 / 0.81x | 167.2 / 0.61x | 169.1 / 0.61x | 197.6 / 0.51x | 377.5 / 0.27x | 688.2 / 0.15x | 6 |
| cuSPARSE SpMV | 11008x4096 | 122.0 / 0.81x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 65%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 30.7 / 1.30x (2 wrong) | 31.6 / 1.26x (2 wrong) | 33.1 / 1.29x (2 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 21.5 / 1.86x | 21.5 / 1.86x | 22.6 / 1.89x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 19.5 / 2.06x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 36.3 / 1.10x | 36.7 / 1.09x | 36.9 / 1.08x | 35.8 / 1.11x | 39.0 / 1.10x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 46.6 / 0.87x | 53.2 / 0.75x | 53.9 / 0.75x | 61.4 / 0.65x | 115.6 / 0.35x | 225.3 / 0.19x | 12 |
| cuSPARSE SpMV | 4096x4096 | 45.1 / 0.90x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 73.7 / 1.37x | 74.4 / 1.36x | 75.8 / 1.51x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 47.1 / 2.14x | 47.1 / 2.15x | 48.9 / 2.35x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 47.1 / 2.12x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 99.3 / 1.01x | 101.4 / 0.99x | 103.1 / 0.98x | 99.3 / 1.02x | 105.3 / 1.09x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 108.7 / 0.92x | 152.5 / 0.66x | 156.6 / 0.64x | 165.2 / 0.61x | 313.3 / 0.32x | 618.5 / 0.19x | 3 |
| cuSPARSE SpMV | 4096x11008 | 153.6 / 0.65x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 73.6 / 1.37x | 73.7 / 1.38x | 75.7 / 1.35x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 48.0 / 2.09x | 48.4 / 2.10x | 51.3 / 2.00x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 47.1 / 2.10x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 118.8 / 0.86x | 118.8 / 0.87x | 119.5 / 0.84x | 94.2 / 1.08x | 97.3 / 1.05x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 109.4 / 0.91x | 146.2 / 0.70x | 147.5 / 0.70x | 175.1 / 0.57x | 335.9 / 0.30x | 613.6 / 0.17x | 6 |
| cuSPARSE SpMV | 11008x4096 | 107.0 / 0.93x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 70%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 27.6 / 1.45x (1 wrong) | 27.6 / 1.44x (1 wrong) | 29.5 / 1.45x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 20.5 / 1.96x | 20.5 / 1.95x | 21.5 / 1.99x | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 48.3 / 0.83x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 17.4 / 2.34x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 15.6 / 2.61x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 31.7 / 1.26x | 31.7 / 1.26x | 32.8 / 1.22x | 31.7 / 1.26x | 34.7 / 1.23x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 41.9 / 0.97x | 46.0 / 0.87x | 46.1 / 0.87x | 54.3 / 0.74x | 101.4 / 0.39x | 197.6 / 0.22x | 12 |
| cuSPARSE SpMV | 4096x4096 | 39.9 / 1.01x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 63.5 / 1.59x | 64.3 / 1.58x | 65.5 / 1.75x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 43.0 / 2.35x | 43.0 / 2.36x | 45.1 / 2.55x | 3 |
| GeneralSparse official | 4096x11008 | - | - | - | 142.5 / 0.71x | - | - | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 39.9 / 2.50x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 88.6 / 1.13x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 85.0 / 1.18x | 86.0 / 1.17x | 87.3 / 1.16x | 84.8 / 1.20x | 90.0 / 1.27x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 94.6 / 1.05x | 129.0 / 0.78x | 131.1 / 0.77x | 144.3 / 0.70x | 273.4 / 0.37x | 535.5 / 0.21x | 3 |
| cuSPARSE SpMV | 4096x11008 | 117.4 / 0.85x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 63.4 / 1.59x | 63.5 / 1.60x | 65.4 / 1.57x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 43.7 / 2.30x | 44.2 / 2.30x | 47.9 / 2.14x | 6 |
| GeneralSparse official | 11008x4096 | - | - | - | 118.3 / 0.85x | - | - | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 40.8 / 2.42x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 93.4 / 1.06x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 100.3 / 1.02x | 100.3 / 1.03x | 102.2 / 0.99x | 79.9 / 1.27x | 82.7 / 1.24x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 95.1 / 1.04x | 124.9 / 0.82x | 126.8 / 0.81x | 153.4 / 0.66x | 294.8 / 0.35x | 536.6 / 0.19x | 6 |
| cuSPARSE SpMV | 11008x4096 | 92.3 / 1.07x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 75%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 24.4 / 1.64x (1 wrong) | 24.6 / 1.62x (1 wrong) | 25.6 / 1.67x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 18.4 / 2.17x | 19.1 / 2.09x | 20.5 / 2.09x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 16.4 / 2.47x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 25.9 / 1.54x | 26.1 / 1.53x | 27.6 / 1.45x | 26.1 / 1.53x | 28.6 / 1.50x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 36.8 / 1.11x | 36.7 / 1.09x | 37.7 / 1.06x | 47.1 / 0.85x | 87.7 / 0.46x | 169.4 / 0.25x | 12 |
| cuSPARSE SpMV | 4096x4096 | 34.8 / 1.17x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 54.3 / 1.86x | 54.9 / 1.85x | 56.3 / 2.04x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 38.9 / 2.60x | 39.9 / 2.54x | 42.0 / 2.73x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 34.7 / 2.88x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 61.4 / 1.63x | 62.1 / 1.61x | 63.5 / 1.59x | 61.4 / 1.65x | 67.6 / 1.69x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 80.8 / 1.23x | 105.4 / 0.95x | 106.5 / 0.94x | 123.9 / 0.82x | 234.2 / 0.43x | 457.7 / 0.25x | 3 |
| cuSPARSE SpMV | 4096x11008 | 89.1 / 1.12x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 54.0 / 1.86x | 54.3 / 1.87x | 56.0 / 1.83x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 39.8 / 2.53x | 39.9 / 2.54x | 44.8 / 2.28x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 36.9 / 2.68x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 75.6 / 1.36x | 75.4 / 1.37x | 76.3 / 1.32x | 60.4 / 1.68x | 65.9 / 1.55x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 80.9 / 1.22x | 99.3 / 1.03x | 102.4 / 1.01x | 131.3 / 0.77x | 253.3 / 0.40x | 460.7 / 0.22x | 6 |
| cuSPARSE SpMV | 11008x4096 | 77.9 / 1.27x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 80%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 21.1 / 1.89x (1 wrong) | 21.1 / 1.89x (1 wrong) | 22.5 / 1.90x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 17.4 / 2.30x | 17.4 / 2.29x | 19.5 / 2.20x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 14.3 / 2.85x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 13.4 / 3.04x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 23.6 / 1.70x | 23.6 / 1.69x | 25.6 / 1.57x | 25.5 / 1.57x | 26.6 / 1.61x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 31.5 / 1.29x | 29.7 / 1.34x | 30.7 / 1.30x | 39.6 / 1.01x | 73.4 / 0.54x | 141.3 / 0.30x | 12 |
| cuSPARSE SpMV | 4096x4096 | 29.4 / 1.39x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 44.7 / 2.26x | 45.1 / 2.25x | 46.7 / 2.45x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 35.8 / 2.82x | 36.9 / 2.75x | 39.9 / 2.87x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 28.7 / 3.48x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 24.4 / 4.07x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 57.1 / 1.76x | 57.6 / 1.74x | 59.2 / 1.71x | 57.3 / 1.77x | 61.1 / 1.88x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 66.6 / 1.50x | 86.0 / 1.17x | 87.0 / 1.15x | 99.5 / 1.01x | 191.5 / 0.53x | 374.8 / 0.31x | 3 |
| cuSPARSE SpMV | 4096x11008 | 69.6 / 1.43x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 44.9 / 2.24x | 45.1 / 2.25x | 50.9 / 2.01x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 35.8 / 2.81x | 37.6 / 2.72x | 42.0 / 2.44x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 31.4 / 3.15x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 28.7 / 3.45x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 71.5 / 1.43x | 71.5 / 1.44x | 71.4 / 1.41x | 55.3 / 1.84x | 56.3 / 1.82x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 66.6 / 1.48x | 79.8 / 1.28x | 82.7 / 1.25x | 107.8 / 0.93x | 206.8 / 0.49x | 376.4 / 0.27x | 6 |
| cuSPARSE SpMV | 11008x4096 | 63.5 / 1.56x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda 90%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 13.3 / 3.00x (1 wrong) | 14.1 / 2.82x (1 wrong) | 17.4 / 2.46x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 16.1 / 2.48x | 16.4 / 2.44x | 18.4 / 2.32x | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 24.9 / 1.60x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 10.2 / 3.92x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 9.4 / 4.28x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 14.0 / 2.85x | 14.2 / 2.82x | 15.4 / 2.60x | 17.0 / 2.35x | 17.2 / 2.48x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 23.6 / 1.72x | 16.4 / 2.44x | 18.6 / 2.15x | 23.8 / 1.68x | 43.0 / 0.93x | 80.9 / 0.53x | 12 |
| cuSPARSE SpMV | 4096x4096 | 19.5 / 2.08x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 99.7 | 100.3 | 100.3 | 101.0 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 26.6 / 3.80x | 27.4 / 3.71x | 34.8 / 3.27x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 33.0 / 3.06x | 34.8 / 2.91x | 38.9 / 2.95x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 19.8 / 5.05x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 16.9 / 5.90x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 29.4 / 3.41x | 29.7 / 3.38x | 31.7 / 3.18x | 31.7 / 3.19x | 33.8 / 3.37x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 38.9 / 2.56x | 41.1 / 2.44x | 43.1 / 2.33x | 56.3 / 1.79x | 102.4 / 0.99x | 199.7 / 0.57x | 3 |
| cuSPARSE SpMV | 4096x11008 | 36.9 / 2.71x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 99.0 | 102.4 | 103.3 | 100.6 | 101.6 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 28.7 / 3.50x | 30.7 / 3.31x | 41.7 / 2.46x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 33.5 / 3.00x | 34.7 / 2.93x | 39.9 / 2.56x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 20.4 / 4.84x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 17.5 / 5.65x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 32.0 / 3.20x | 32.8 / 3.15x | 33.8 / 2.97x | 27.6 / 3.67x | 35.7 / 2.87x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 38.9 / 2.54x | 41.7 / 2.46x | 45.0 / 2.30x | 62.4 / 1.61x | 116.5 / 0.87x | 210.1 / 0.49x | 6 |
| cuSPARSE SpMV | 11008x4096 | 34.8 / 2.84x | - | - | - | - | - | 6 |

## llama2-7b-nm50, wanda_2of4 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 39.9 | 39.9 | 42.8 | 12 |
| cuSPARSELt 2:4 (best alg) | 4096x4096 | 32.9 / 1.21x | 32.8 / 1.22x | 32.8 / 1.31x | 12 |
| CUTLASS 2:4 | 4096x4096 | 59.3 / 0.67x | 58.5 / 0.68x | 58.4 / 0.73x | 12 |
| cuBLAS dense fp16 | 4096x11008 | 101.0 | 101.4 | 114.7 | 3 |
| cuSPARSELt 2:4 (best alg) | 4096x11008 | 78.1 / 1.29x | 76.8 / 1.32x | 77.8 / 1.47x | 3 |
| CUTLASS 2:4 | 4096x11008 | 148.7 / 0.68x | 148.1 / 0.68x | 148.6 / 0.77x | 3 |
| cuBLAS dense fp16 | 11008x4096 | 100.6 | 101.6 | 102.4 | 6 |
| cuSPARSELt 2:4 (best alg) | 11008x4096 | 61.4 / 1.64x | 61.4 / 1.65x | 61.4 / 1.67x | 6 |
| CUTLASS 2:4 | 11008x4096 | 66.6 / 1.51x | 66.6 / 1.53x | 66.6 / 1.54x | 6 |

## llama2-7b-nm70, sparsegpt_retrained 70%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.7 | 39.9 | 39.9 | 39.9 | 40.0 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 28.4 / 1.41x (3 wrong) | 28.7 / 1.40x (3 wrong) | 29.7 / 1.44x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 20.5 / 1.95x | 20.5 / 1.95x | 21.5 / 1.99x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 19.5 / 2.08x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 18.3 / 2.24x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 50.2 / 0.80x | 51.6 / 0.78x | 53.2 / 0.75x | 49.9 / 0.81x | 58.8 / 0.73x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 42.0 / 0.97x | 64.1 / 0.62x | 67.1 / 0.60x | 93.2 / 0.43x | 105.5 / 0.38x | 201.6 / 0.21x | 12 |
| cuSPARSE SpMV | 4096x4096 | 40.3 / 1.00x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x11008 | 100.0 | 100.3 | 100.3 | 100.7 | 101.4 | 114.7 | 3 |
| Flash-LLM official | 4096x11008 | - | - | - | 63.5 / 1.59x | 64.5 / 1.57x | 65.5 / 1.75x | 3 |
| SpInfer official | 4096x11008 | - | - | - | 43.0 / 2.34x | 43.0 / 2.36x | 45.0 / 2.55x | 3 |
| MACKO-SpMV official (N=1) | 4096x11008 | 42.9 / 2.33x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x11008 | 91.9 / 1.09x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x11008 | - | 138.1 / 0.73x | 141.0 / 0.71x | 143.4 / 0.70x | 125.9 / 0.81x | 140.3 / 0.82x | 3 |
| cuSPARSE CSR ALG3 | 4096x11008 | 95.0 / 1.05x | 180.2 / 0.56x | 183.2 / 0.55x | 210.7 / 0.48x | 331.7 / 0.31x | 590.6 / 0.19x | 3 |
| cuSPARSE SpMV | 4096x11008 | 117.8 / 0.85x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 11008x4096 | 98.6 | 102.4 | 103.4 | 100.8 | 102.1 | 102.4 | 6 |
| Flash-LLM official | 11008x4096 | - | - | - | 63.5 / 1.59x | 63.5 / 1.60x | 65.5 / 1.56x | 6 |
| SpInfer official | 11008x4096 | - | - | - | 43.5 / 2.31x | 44.2 / 2.31x | 48.1 / 2.13x | 6 |
| MACKO-SpMV official (N=1) | 11008x4096 | 43.1 / 2.30x | - | - | - | - | - | 6 |
| DASP official (N=1, warm-L2 self-timed) | 11008x4096 | 99.5 / 0.99x | - | - | - | - | - | 6 |
| Sputnik fp16 | 11008x4096 | - | 96.9 / 1.06x | 95.2 / 1.09x | 96.1 / 1.05x | 94.1 / 1.08x | 101.4 / 1.01x | 6 |
| cuSPARSE CSR ALG3 | 11008x4096 | 95.1 / 1.04x | 132.2 / 0.77x | 133.6 / 0.77x | 152.6 / 0.66x | 290.9 / 0.35x | 535.5 / 0.19x | 6 |
| cuSPARSE SpMV | 11008x4096 | 92.2 / 1.07x | - | - | - | - | - | 6 |

## opt-6.7b, sgpt 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | all 12 wrong | all 12 wrong | all 12 wrong | 12 |
| SpInfer official | 4096x4096 | - | - | - | 26.7 / 1.49x | 26.6 / 1.50x | 27.6 / 1.54x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 27.4 / 1.47x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 60.6 / 0.66x | 60.9 / 0.66x | 62.0 / 0.64x | 59.3 / 0.67x | 64.0 / 0.67x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 62.8 / 0.64x | 84.6 / 0.47x | 85.8 / 0.47x | 101.9 / 0.39x | 163.0 / 0.25x | 313.4 / 0.14x | 12 |
| cuSPARSE SpMV | 4096x4096 | 64.5 / 0.63x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x16384 | - | - | - | 89.1 / 1.70x | 90.1 / 1.69x | 92.2 / 1.78x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 96.3 / 1.52x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 270.3 / 0.56x | 278.3 / 0.54x | 289.6 / 0.52x | 263.2 / 0.58x | 295.9 / 0.55x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 220.2 / 0.66x | 381.6 / 0.40x | 404.5 / 0.37x | 484.1 / 0.31x | 733.1 / 0.21x | 1340.3 / 0.12x | 3 |
| cuSPARSE SpMV | 4096x16384 | 677.1 / 0.22x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 16384x4096 | - | - | - | 89.1 / 1.64x | 90.5 / 1.63x | 93.2 / 1.64x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 96.3 / 1.50x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 202.8 / 0.72x | 204.7 / 0.72x | 204.6 / 0.72x | 221.2 / 0.67x | 242.7 / 0.63x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 220.2 / 0.66x | 323.6 / 0.45x | 325.6 / 0.45x | 343.3 / 0.43x | 624.6 / 0.24x | 1217.7 / 0.13x | 3 |
| cuSPARSE SpMV | 16384x4096 | 221.3 / 0.65x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt 55%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 38.9 / 1.03x (11 wrong) | 39.9 / 1.02x (11 wrong) | 41.6 / 1.03x (11 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 24.9 / 1.60x | 25.6 / 1.56x | 26.4 / 1.62x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 25.6 / 1.59x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 56.1 / 0.71x | 56.3 / 0.71x | 57.5 / 0.69x | 54.8 / 0.73x | 60.1 / 0.71x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 57.3 / 0.71x | 78.4 / 0.51x | 79.3 / 0.50x | 95.2 / 0.42x | 150.0 / 0.27x | 287.1 / 0.15x | 12 |
| cuSPARSE SpMV | 4096x4096 | 58.4 / 0.70x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 137.8 / 1.10x (1 wrong) | 140.1 / 1.09x (1 wrong) | 143.5 / 1.14x (1 wrong) | 3 |
| SpInfer official | 4096x16384 | - | - | - | 80.9 / 1.87x | 81.9 / 1.86x | 83.7 / 1.96x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 87.9 / 1.66x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 268.3 / 0.56x | 275.5 / 0.55x | 283.7 / 0.53x | 256.2 / 0.59x | 285.7 / 0.57x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 199.7 / 0.73x | 362.3 / 0.42x | 379.9 / 0.40x | 464.6 / 0.33x | 697.3 / 0.22x | 1250.0 / 0.13x | 3 |
| cuSPARSE SpMV | 4096x16384 | 553.0 / 0.26x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 138.2 / 1.06x | 140.3 / 1.05x | 144.2 / 1.06x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 81.9 / 1.79x | 81.9 / 1.80x | 84.0 / 1.82x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 87.2 / 1.66x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 184.3 / 0.79x | 184.3 / 0.79x | 185.3 / 0.79x | 201.7 / 0.73x | 221.2 / 0.69x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 198.8 / 0.73x | 292.6 / 0.50x | 294.0 / 0.50x | 313.1 / 0.47x | 571.4 / 0.26x | 1110.8 / 0.14x | 3 |
| cuSPARSE SpMV | 16384x4096 | 199.7 / 0.72x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt 60%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 35.8 / 1.11x (3 wrong) | 35.8 / 1.11x (3 wrong) | 37.9 / 1.13x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 23.6 / 1.70x | 23.6 / 1.70x | 24.6 / 1.74x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 23.3 / 1.74x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 52.1 / 0.77x | 52.7 / 0.76x | 53.8 / 0.74x | 50.7 / 0.79x | 55.8 / 0.77x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 52.2 / 0.78x | 70.5 / 0.57x | 72.1 / 0.55x | 89.5 / 0.45x | 136.5 / 0.29x | 260.6 / 0.16x | 12 |
| cuSPARSE SpMV | 4096x4096 | 52.2 / 0.78x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 123.7 / 1.22x | 125.1 / 1.22x | 129.9 / 1.26x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 73.7 / 2.06x | 74.6 / 2.04x | 75.8 / 2.16x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 80.1 / 1.82x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 255.0 / 0.59x | 264.1 / 0.57x | 272.7 / 0.56x | 243.3 / 0.63x | 275.1 / 0.60x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 178.1 / 0.82x | 346.8 / 0.44x | 363.5 / 0.42x | 447.2 / 0.34x | 654.3 / 0.23x | 1154.0 / 0.14x | 3 |
| cuSPARSE SpMV | 4096x16384 | 440.3 / 0.33x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 123.9 / 1.18x | 126.8 / 1.16x | 131.1 / 1.17x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 73.7 / 1.99x | 74.6 / 1.98x | 75.8 / 2.02x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 79.9 / 1.81x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 163.5 / 0.89x | 163.9 / 0.89x | 165.2 / 0.89x | 178.5 / 0.83x | 197.6 / 0.77x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 178.2 / 0.81x | 259.9 / 0.56x | 263.2 / 0.56x | 280.6 / 0.52x | 518.0 / 0.28x | 1003.9 / 0.15x | 3 |
| cuSPARSE SpMV | 16384x4096 | 178.2 / 0.81x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt 65%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 32.2 / 1.24x (2 wrong) | 32.8 / 1.22x (2 wrong) | 34.6 / 1.24x (2 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 21.5 / 1.86x | 21.5 / 1.86x | 23.0 / 1.86x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 20.9 / 1.93x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 47.5 / 0.84x | 48.1 / 0.83x | 49.7 / 0.80x | 46.1 / 0.87x | 51.7 / 0.83x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 47.1 / 0.86x | 63.4 / 0.63x | 64.6 / 0.62x | 83.4 / 0.48x | 123.4 / 0.32x | 232.4 / 0.18x | 12 |
| cuSPARSE SpMV | 4096x4096 | 45.4 / 0.89x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 108.5 / 1.40x | 109.7 / 1.39x | 113.5 / 1.44x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 66.6 / 2.28x | 67.4 / 2.26x | 68.6 / 2.39x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 73.5 / 1.99x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 246.8 / 0.61x | 253.8 / 0.60x | 263.4 / 0.58x | 229.4 / 0.66x | 263.0 / 0.62x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 157.7 / 0.93x | 322.6 / 0.47x | 342.0 / 0.44x | 419.9 / 0.36x | 604.2 / 0.25x | 1046.2 / 0.16x | 3 |
| cuSPARSE SpMV | 4096x16384 | 337.8 / 0.43x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 109.4 / 1.34x | 111.3 / 1.33x | 114.7 / 1.33x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 66.6 / 2.20x | 67.6 / 2.18x | 68.6 / 2.23x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 70.7 / 2.04x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 143.0 / 1.02x | 143.2 / 1.02x | 143.4 / 1.02x | 156.4 / 0.94x | 172.3 / 0.89x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 156.9 / 0.92x | 229.4 / 0.64x | 230.4 / 0.64x | 249.6 / 0.59x | 461.8 / 0.32x | 893.8 / 0.17x | 3 |
| cuSPARSE SpMV | 16384x4096 | 155.9 / 0.93x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt 70%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 27.6 / 1.44x (1 wrong) | 28.6 / 1.40x (1 wrong) | 29.7 / 1.42x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 20.5 / 1.95x | 20.5 / 1.95x | 21.5 / 1.99x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 18.8 / 2.15x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 43.1 / 0.93x | 44.0 / 0.91x | 45.3 / 0.88x | 41.8 / 0.96x | 47.9 / 0.89x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 42.0 / 0.97x | 55.8 / 0.72x | 57.6 / 0.69x | 76.3 / 0.52x | 109.9 / 0.36x | 205.1 / 0.21x | 12 |
| cuSPARSE SpMV | 4096x4096 | 39.9 / 1.02x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 93.3 / 1.62x | 94.4 / 1.61x | 98.3 / 1.67x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 60.4 / 2.51x | 61.1 / 2.50x | 62.5 / 2.62x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 65.8 / 2.22x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 228.3 / 0.66x | 237.4 / 0.64x | 243.5 / 0.62x | 210.9 / 0.72x | 248.8 / 0.66x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 136.1 / 1.07x | 298.0 / 0.51x | 318.6 / 0.48x | 399.4 / 0.38x | 562.2 / 0.27x | 945.0 / 0.17x | 3 |
| cuSPARSE SpMV | 4096x16384 | 247.1 / 0.59x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 94.2 / 1.55x | 96.2 / 1.54x | 99.4 / 1.54x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 60.3 / 2.43x | 61.1 / 2.41x | 62.5 / 2.45x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 61.5 / 2.35x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 121.9 / 1.20x | 122.7 / 1.19x | 122.7 / 1.19x | 137.2 / 1.07x | 148.3 / 1.03x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 136.3 / 1.06x | 196.4 / 0.74x | 197.6 / 0.74x | 217.1 / 0.67x | 403.5 / 0.37x | 781.3 / 0.20x | 3 |
| cuSPARSE SpMV | 16384x4096 | 134.1 / 1.08x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt 75%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 24.6 / 1.63x | 24.6 / 1.62x | 25.7 / 1.66x | 12 |
| SpInfer official | 4096x4096 | - | - | - | 18.4 / 2.17x | 19.1 / 2.09x | 20.5 / 2.09x | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 16.6 / 2.44x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 38.9 / 1.03x | 39.6 / 1.01x | 41.5 / 0.96x | 38.2 / 1.05x | 43.7 / 0.98x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 36.9 / 1.10x | 48.5 / 0.82x | 50.2 / 0.80x | 70.1 / 0.57x | 96.6 / 0.41x | 175.8 / 0.24x | 12 |
| cuSPARSE SpMV | 4096x4096 | 34.8 / 1.17x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 76.8 / 1.97x | 78.5 / 1.94x | 80.9 / 2.02x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 54.3 / 2.79x | 55.2 / 2.76x | 57.3 / 2.86x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 58.4 / 2.50x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 210.9 / 0.71x | 218.2 / 0.69x | 225.1 / 0.67x | 193.2 / 0.79x | 229.4 / 0.71x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 115.0 / 1.27x | 262.9 / 0.57x | 285.7 / 0.53x | 371.6 / 0.41x | 473.8 / 0.32x | 802.5 / 0.20x | 3 |
| cuSPARSE SpMV | 4096x16384 | 171.0 / 0.86x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 77.5 / 1.89x | 77.8 / 1.89x | 80.5 / 1.90x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 54.3 / 2.70x | 55.3 / 2.67x | 57.3 / 2.66x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 53.2 / 2.71x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 101.4 / 1.44x | 102.2 / 1.43x | 102.4 / 1.43x | 113.6 / 1.30x | 123.9 / 1.24x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 115.7 / 1.25x | 164.9 / 0.88x | 165.9 / 0.88x | 184.3 / 0.79x | 345.1 / 0.43x | 666.6 / 0.23x | 3 |
| cuSPARSE SpMV | 16384x4096 | 113.5 / 1.27x | - | - | - | - | - | 3 |

## opt-6.7b, sgpt_2of4 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 39.9 | 39.9 | 42.8 | 12 |
| cuSPARSELt 2:4 (best alg) | 4096x4096 | 32.9 / 1.21x | 32.8 / 1.22x | 32.8 / 1.31x | 12 |
| CUTLASS 2:4 | 4096x4096 | 59.0 / 0.68x | 58.4 / 0.68x | 58.4 / 0.73x | 12 |
| cuBLAS dense fp16 | 4096x16384 | 151.6 | 152.5 | 163.8 | 3 |
| cuSPARSELt 2:4 (best alg) | 4096x16384 | 114.1 / 1.33x | 113.7 / 1.34x | 114.7 / 1.43x | 3 |
| CUTLASS 2:4 | 4096x16384 | 219.1 / 0.69x | 219.1 / 0.70x | 219.1 / 0.75x | 3 |
| cuBLAS dense fp16 | 16384x4096 | 146.4 | 147.5 | 153.2 | 3 |
| cuSPARSELt 2:4 (best alg) | 16384x4096 | 88.7 / 1.65x | 88.1 / 1.67x | 88.1 / 1.74x | 3 |
| CUTLASS 2:4 | 16384x4096 | 93.0 / 1.57x | 91.4 / 1.62x | 91.5 / 1.68x | 3 |

## opt-6.7b, wanda 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | all 12 wrong | all 12 wrong | all 12 wrong | 12 |
| SpInfer official | 4096x4096 | - | - | - | 26.6 / 1.50x (3 crashed) | 26.7 / 1.50x (3 crashed) | 27.6 / 1.54x (3 crashed) | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 67.6 / 0.59x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 27.6 / 1.47x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 21.8 / 1.86x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 48.0 / 0.83x | 47.6 / 0.84x | 47.8 / 0.83x | 47.1 / 0.85x | 49.1 / 0.87x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 62.6 / 0.65x | 74.8 / 0.53x | 75.3 / 0.53x | 85.0 / 0.47x | 159.7 / 0.25x | 314.1 / 0.14x | 12 |
| cuSPARSE SpMV | 4096x4096 | 62.5 / 0.65x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x16384 | - | - | - | 89.1 / 1.70x | 90.0 / 1.69x | 92.2 / 1.78x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 95.2 / 1.54x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x16384 | 216.2 / 0.68x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 186.3 / 0.81x | 186.0 / 0.81x | 188.4 / 0.80x | 187.4 / 0.81x | 200.6 / 0.82x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 220.0 / 0.66x | 326.7 / 0.46x | 330.8 / 0.46x | 354.3 / 0.43x | 644.3 / 0.24x | 1278.0 / 0.13x | 3 |
| cuSPARSE SpMV | 4096x16384 | 650.2 / 0.22x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 16384x4096 | - | - | - | 89.1 / 1.64x | 90.5 / 1.63x | 93.2 / 1.64x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 95.2 / 1.52x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 16384x4096 | 217.7 / 0.66x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 159.7 / 0.91x | 159.7 / 0.92x | 161.8 / 0.91x | 187.4 / 0.79x | 189.2 / 0.81x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 220.1 / 0.66x | 300.9 / 0.48x | 304.9 / 0.48x | 333.5 / 0.44x | 625.7 / 0.24x | 1241.2 / 0.12x | 3 |
| cuSPARSE SpMV | 16384x4096 | 219.5 / 0.66x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 55%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 39.9 / 1.00x (4 wrong) | 39.9 / 1.00x (4 wrong) | 41.2 / 1.04x (4 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 25.4 / 1.57x (3 crashed) | 25.6 / 1.57x (3 crashed) | 26.4 / 1.63x (3 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 24.6 / 1.64x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 48.1 / 0.83x | 48.1 / 0.83x | 49.0 / 0.82x | 48.1 / 0.83x | 51.2 / 0.83x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 57.3 / 0.71x | 71.7 / 0.56x | 72.4 / 0.55x | 77.5 / 0.52x | 144.4 / 0.28x | 282.8 / 0.15x | 12 |
| cuSPARSE SpMV | 4096x4096 | 58.3 / 0.70x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | all 3 wrong | all 3 wrong | all 3 wrong | 3 |
| SpInfer official | 4096x16384 | - | - | - | 80.9 / 1.87x | 81.9 / 1.86x | 83.9 / 1.95x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 84.0 / 1.74x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 198.5 / 0.76x | 199.7 / 0.76x | 202.7 / 0.75x | 198.3 / 0.77x | 210.9 / 0.78x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 199.7 / 0.73x | 294.9 / 0.51x | 300.1 / 0.50x | 314.4 / 0.48x | 579.9 / 0.26x | 1146.9 / 0.14x | 3 |
| cuSPARSE SpMV | 4096x16384 | 556.0 / 0.26x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 138.2 / 1.06x | 140.3 / 1.05x | 144.4 / 1.06x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 81.7 / 1.79x | 81.9 / 1.80x | 84.0 / 1.82x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 87.7 / 1.65x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 174.8 / 0.83x | 175.1 / 0.84x | 176.1 / 0.83x | 199.7 / 0.74x | 215.7 / 0.71x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 198.8 / 0.73x | 281.6 / 0.52x | 282.6 / 0.52x | 301.1 / 0.49x | 565.2 / 0.26x | 1118.0 / 0.14x | 3 |
| cuSPARSE SpMV | 16384x4096 | 199.7 / 0.72x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 60%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 35.8 / 1.11x (3 wrong) | 36.6 / 1.09x (3 wrong) | 37.9 / 1.13x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 23.6 / 1.70x (3 crashed) | 23.6 / 1.70x (3 crashed) | 24.6 / 1.74x (3 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 22.4 / 1.81x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 19.6 / 2.07x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 41.0 / 0.98x | 41.1 / 0.97x | 42.7 / 0.94x | 41.7 / 0.96x | 44.3 / 0.97x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 52.2 / 0.78x | 61.2 / 0.65x | 61.4 / 0.65x | 69.0 / 0.58x | 130.0 / 0.31x | 253.9 / 0.17x | 12 |
| cuSPARSE SpMV | 4096x4096 | 52.1 / 0.78x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 123.9 / 1.22x | 126.0 / 1.21x | 130.1 / 1.26x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 73.7 / 2.06x | 73.7 / 2.07x | 75.8 / 2.16x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 75.8 / 1.93x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x16384 | 176.4 / 0.83x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 183.3 / 0.82x | 187.4 / 0.81x | 190.1 / 0.80x | 182.3 / 0.84x | 197.2 / 0.83x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 178.0 / 0.82x | 263.2 / 0.57x | 268.3 / 0.56x | 288.8 / 0.52x | 519.2 / 0.29x | 1031.5 / 0.16x | 3 |
| cuSPARSE SpMV | 4096x16384 | 441.3 / 0.33x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 123.9 / 1.18x | 127.0 / 1.16x | 130.4 / 1.17x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 73.7 / 1.99x | 74.4 / 1.98x | 75.7 / 2.02x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 76.8 / 1.88x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 16384x4096 | 191.0 / 0.76x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 149.5 / 0.97x | 150.2 / 0.97x | 151.6 / 0.97x | 173.1 / 0.85x | 183.0 / 0.84x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 178.1 / 0.81x | 246.6 / 0.59x | 245.8 / 0.60x | 268.1 / 0.55x | 505.6 / 0.29x | 1002.5 / 0.15x | 3 |
| cuSPARSE SpMV | 16384x4096 | 178.2 / 0.81x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 65%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 31.7 / 1.26x (3 wrong) | 31.7 / 1.26x (3 wrong) | 33.8 / 1.27x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 22.3 / 1.79x (3 crashed) | 21.5 / 1.86x (3 crashed) | 22.8 / 1.86x (3 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 19.8 / 2.03x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 36.5 / 1.10x | 36.8 / 1.09x | 36.9 / 1.08x | 35.8 / 1.11x | 39.1 / 1.09x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 47.1 / 0.86x | 53.9 / 0.74x | 54.3 / 0.74x | 61.4 / 0.65x | 115.7 / 0.35x | 226.2 / 0.19x | 12 |
| cuSPARSE SpMV | 4096x4096 | 45.2 / 0.89x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 108.7 / 1.39x | 110.6 / 1.38x | 114.7 / 1.43x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 66.6 / 2.28x | 67.5 / 2.26x | 68.6 / 2.39x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 67.4 / 2.17x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 152.4 / 0.99x | 154.4 / 0.98x | 157.7 / 0.96x | 154.6 / 0.98x | 165.9 / 0.99x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 157.7 / 0.93x | 225.3 / 0.67x | 229.2 / 0.66x | 245.8 / 0.62x | 461.8 / 0.33x | 909.3 / 0.18x | 3 |
| cuSPARSE SpMV | 4096x16384 | 338.9 / 0.43x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 109.6 / 1.34x | 111.5 / 1.32x | 115.4 / 1.33x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 66.6 / 2.20x | 67.6 / 2.18x | 68.6 / 2.23x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 67.6 / 2.14x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 129.3 / 1.12x | 129.8 / 1.13x | 131.1 / 1.12x | 151.2 / 0.98x | 160.5 / 0.96x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 157.3 / 0.92x | 213.0 / 0.69x | 215.0 / 0.68x | 236.2 / 0.62x | 450.4 / 0.33x | 891.9 / 0.17x | 3 |
| cuSPARSE SpMV | 16384x4096 | 155.7 / 0.93x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 70%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 27.6 / 1.44x (3 wrong) | 28.5 / 1.40x (3 wrong) | 29.7 / 1.44x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 20.5 / 1.95x (2 crashed) | 20.8 / 1.92x (2 crashed) | 21.5 / 1.99x (2 crashed) | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 49.1 / 0.81x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 17.4 / 2.30x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 15.5 / 2.62x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 31.7 / 1.26x | 31.8 / 1.26x | 32.8 / 1.22x | 31.7 / 1.26x | 34.7 / 1.23x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 42.0 / 0.97x | 46.1 / 0.87x | 46.9 / 0.85x | 54.3 / 0.74x | 101.4 / 0.39x | 198.5 / 0.22x | 12 |
| cuSPARSE SpMV | 4096x4096 | 40.3 / 1.00x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 94.1 / 1.61x | 94.5 / 1.61x | 98.3 / 1.67x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 60.4 / 2.51x | 61.1 / 2.49x | 62.5 / 2.62x | 3 |
| GeneralSparse official | 4096x16384 | - | - | - | 179.2 / 0.85x | - | - | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 59.1 / 2.47x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x16384 | 136.7 / 1.07x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 130.5 / 1.16x | 131.2 / 1.15x | 135.2 / 1.12x | 132.1 / 1.15x | 142.3 / 1.15x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 136.1 / 1.07x | 197.3 / 0.77x | 199.7 / 0.76x | 214.0 / 0.71x | 400.3 / 0.38x | 793.6 / 0.21x | 3 |
| cuSPARSE SpMV | 4096x16384 | 247.8 / 0.59x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 94.2 / 1.55x | 96.3 / 1.53x | 99.3 / 1.54x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 60.4 / 2.43x | 61.2 / 2.41x | 62.5 / 2.45x | 3 |
| GeneralSparse official | 16384x4096 | - | - | - | 171.0 / 0.86x | - | - | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 59.0 / 2.45x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 16384x4096 | 138.2 / 1.05x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 109.6 / 1.33x | 109.8 / 1.33x | 111.3 / 1.32x | 128.8 / 1.14x | 134.9 / 1.14x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 136.2 / 1.06x | 183.3 / 0.79x | 185.3 / 0.79x | 206.8 / 0.71x | 395.3 / 0.37x | 781.6 / 0.20x | 3 |
| cuSPARSE SpMV | 16384x4096 | 134.9 / 1.07x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 75%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 24.4 / 1.63x (3 wrong) | 24.6 / 1.62x (3 wrong) | 25.6 / 1.67x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 18.4 / 2.17x (1 crashed) | 19.1 / 2.09x (1 crashed) | 20.5 / 2.09x (1 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 16.4 / 2.46x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 25.3 / 1.58x | 25.6 / 1.56x | 26.7 / 1.50x | 25.6 / 1.56x | 27.6 / 1.54x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 36.8 / 1.10x | 35.8 / 1.11x | 36.9 / 1.08x | 47.0 / 0.85x | 88.1 / 0.45x | 171.0 / 0.25x | 12 |
| cuSPARSE SpMV | 4096x4096 | 33.8 / 1.20x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 76.8 / 1.97x | 78.8 / 1.94x | 81.1 / 2.02x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 54.3 / 2.79x | 55.3 / 2.76x | 57.3 / 2.86x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 50.0 / 2.92x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 90.1 / 1.67x | 91.1 / 1.66x | 92.2 / 1.64x | 92.0 / 1.66x | 96.3 / 1.70x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 114.8 / 1.27x | 154.5 / 0.98x | 158.7 / 0.95x | 180.3 / 0.84x | 343.0 / 0.44x | 678.9 / 0.24x | 3 |
| cuSPARSE SpMV | 4096x16384 | 160.8 / 0.91x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 77.1 / 1.90x | 77.8 / 1.89x | 80.6 / 1.90x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 54.3 / 2.70x | 55.3 / 2.67x | 57.3 / 2.67x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 52.2 / 2.76x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 79.7 / 1.83x | 79.8 / 1.83x | 80.5 / 1.82x | 95.2 / 1.55x | 100.3 / 1.53x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 115.7 / 1.25x | 143.4 / 1.01x | 145.4 / 1.01x | 176.8 / 0.83x | 341.0 / 0.43x | 673.8 / 0.23x | 3 |
| cuSPARSE SpMV | 16384x4096 | 112.6 / 1.28x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 80%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 20.5 / 1.95x (3 wrong) | 21.2 / 1.88x (3 wrong) | 22.5 / 1.90x (3 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 17.4 / 2.29x (1 crashed) | 17.4 / 2.29x (1 crashed) | 19.5 / 2.20x (1 crashed) | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 14.3 / 2.83x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 13.3 / 3.02x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 23.6 / 1.70x | 23.8 / 1.68x | 25.6 / 1.56x | 25.5 / 1.57x | 26.5 / 1.61x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 31.7 / 1.28x | 29.7 / 1.34x | 30.7 / 1.30x | 39.6 / 1.01x | 73.7 / 0.54x | 141.8 / 0.30x | 12 |
| cuSPARSE SpMV | 4096x4096 | 29.4 / 1.38x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 62.5 / 2.43x | 64.2 / 2.37x | 65.2 / 2.51x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 49.9 / 3.04x | 51.2 / 2.98x | 55.3 / 2.96x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 41.8 / 3.50x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x16384 | 88.9 / 1.65x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 84.0 / 1.80x | 85.0 / 1.78x | 86.9 / 1.74x | 84.0 / 1.82x | 90.1 / 1.82x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 94.2 / 1.55x | 132.1 / 1.15x | 135.2 / 1.12x | 149.4 / 1.01x | 277.5 / 0.55x | 545.8 / 0.30x | 3 |
| cuSPARSE SpMV | 4096x16384 | 115.7 / 1.26x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 62.7 / 2.34x | 63.5 / 2.32x | 65.3 / 2.34x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 50.2 / 2.92x | 51.2 / 2.88x | 55.3 / 2.77x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 43.7 / 3.30x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 16384x4096 | 111.8 / 1.29x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 74.8 / 1.95x | 75.4 / 1.94x | 75.5 / 1.94x | 88.8 / 1.66x | 92.2 / 1.67x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 94.3 / 1.53x | 116.7 / 1.25x | 118.8 / 1.23x | 144.7 / 1.01x | 279.3 / 0.53x | 550.7 / 0.28x | 3 |
| cuSPARSE SpMV | 16384x4096 | 92.1 / 1.57x | - | - | - | - | - | 3 |

## opt-6.7b, wanda 90%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 40.6 | 39.9 | 39.9 | 39.9 | 39.9 | 42.8 | 12 |
| Flash-LLM official | 4096x4096 | - | - | - | 13.3 / 3.00x (1 wrong) | 14.2 / 2.81x (1 wrong) | 17.4 / 2.45x (1 wrong) | 12 |
| SpInfer official | 4096x4096 | - | - | - | 16.1 / 2.48x | 16.4 / 2.44x | 18.4 / 2.32x | 12 |
| GeneralSparse official | 4096x4096 | - | - | - | 24.9 / 1.61x | - | - | 12 |
| MACKO-SpMV official (N=1) | 4096x4096 | 10.2 / 3.92x | - | - | - | - | - | 12 |
| DASP official (N=1, warm-L2 self-timed) | 4096x4096 | 9.4 / 4.32x | - | - | - | - | - | 12 |
| Sputnik fp16 | 4096x4096 | - | 14.0 / 2.85x | 14.3 / 2.80x | 15.4 / 2.60x | 17.5 / 2.29x | 17.4 / 2.45x | 12 |
| cuSPARSE CSR ALG3 | 4096x4096 | 23.6 / 1.72x | 16.4 / 2.44x | 18.7 / 2.13x | 24.1 / 1.66x | 43.0 / 0.93x | 81.3 / 0.53x | 12 |
| cuSPARSE SpMV | 4096x4096 | 19.5 / 2.06x | - | - | - | - | - | 12 |
| cuBLAS dense fp16 | 4096x16384 | 146.3 | 151.2 | 151.5 | 151.6 | 152.5 | 163.8 | 3 |
| Flash-LLM official | 4096x16384 | - | - | - | 35.7 / 4.24x | 35.8 / 4.25x | 47.1 / 3.48x | 3 |
| SpInfer official | 4096x16384 | - | - | - | 45.8 / 3.31x | 47.1 / 3.24x | 53.2 / 3.08x | 3 |
| MACKO-SpMV official (N=1) | 4096x16384 | 26.6 / 5.49x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 4096x16384 | 22.2 / 6.59x | - | - | - | - | - | 3 |
| Sputnik fp16 | 4096x16384 | - | 42.8 / 3.53x | 44.0 / 3.44x | 45.1 / 3.36x | 45.0 / 3.39x | 48.8 / 3.35x | 3 |
| cuSPARSE CSR ALG3 | 4096x16384 | 52.2 / 2.80x | 61.4 / 2.46x | 62.5 / 2.42x | 80.7 / 1.88x | 150.3 / 1.01x | 292.9 / 0.56x | 3 |
| cuSPARSE SpMV | 4096x16384 | 52.2 / 2.80x | - | - | - | - | - | 3 |
| cuBLAS dense fp16 | 16384x4096 | 144.4 | 145.4 | 146.4 | 146.4 | 147.5 | 153.2 | 3 |
| Flash-LLM official | 16384x4096 | - | - | - | 35.8 / 4.09x | 36.9 / 4.00x | 47.1 / 3.24x | 3 |
| SpInfer official | 16384x4096 | - | - | - | 45.0 / 3.26x | 47.1 / 3.13x | 53.2 / 2.88x | 3 |
| MACKO-SpMV official (N=1) | 16384x4096 | 27.7 / 5.21x | - | - | - | - | - | 3 |
| DASP official (N=1, warm-L2 self-timed) | 16384x4096 | 23.7 / 6.09x | - | - | - | - | - | 3 |
| Sputnik fp16 | 16384x4096 | - | 36.9 / 3.94x | 36.9 / 3.97x | 37.8 / 3.87x | 44.8 / 3.30x | 56.3 / 2.71x | 3 |
| cuSPARSE CSR ALG3 | 16384x4096 | 52.5 / 2.75x | 59.3 / 2.45x | 62.1 / 2.36x | 82.0 / 1.79x | 155.7 / 0.95x | 306.2 / 0.50x | 3 |
| cuSPARSE SpMV | 16384x4096 | 48.8 / 2.96x | - | - | - | - | - | 3 |

## opt-6.7b, wanda_2of4 50%: us / speedup vs cuBLAS on the same layer, median over the layers of each shape

Cells with `(k wrong)` exclude the k layers on which the kernel returned a wrong result (or crashed: `(k crashed)` for SpInfer); `-` = unsupported N.

| kernel | shape | N=8 | N=16 | N=32 | layers |
|---|---|---|---|---|---|
| cuBLAS dense fp16 | 4096x4096 | 39.9 | 39.9 | 42.8 | 12 |
| cuSPARSELt 2:4 (best alg) | 4096x4096 | 32.8 / 1.22x | 32.8 / 1.22x | 32.8 / 1.31x | 12 |
| CUTLASS 2:4 | 4096x4096 | 59.1 / 0.68x | 58.5 / 0.68x | 58.4 / 0.73x | 12 |
| cuBLAS dense fp16 | 4096x16384 | 151.6 | 152.5 | 163.8 | 3 |
| cuSPARSELt 2:4 (best alg) | 4096x16384 | 113.7 / 1.33x | 113.9 / 1.34x | 114.4 / 1.43x | 3 |
| CUTLASS 2:4 | 4096x16384 | 219.1 / 0.69x | 219.1 / 0.70x | 219.1 / 0.75x | 3 |
| cuBLAS dense fp16 | 16384x4096 | 146.4 | 147.5 | 153.2 | 3 |
| cuSPARSELt 2:4 (best alg) | 16384x4096 | 88.8 / 1.65x | 88.1 / 1.67x | 88.3 / 1.73x | 3 |
| CUTLASS 2:4 | 16384x4096 | 93.2 / 1.57x | 91.1 / 1.62x | 91.9 / 1.67x | 3 |

## Correctness on real masks

- **Official Flash-LLM** returned wrong results on every layer at 50% (Wanda and SparseGPT-retrained; same register-tile overflow
  as with iid masks), on the three 4096x4096 SparseGPT-retrained 70% layers of block 0 of the nm70 checkpoint, and on the
  **o_proj / out_proj layers at 60-90% Wanda** (LLaMA block 0 at 60-90%, block 31 at 60%; OPT blocks 0 and 16 at 60-90% / 60-80%).
  Those layers have the most uneven column occupancy (tile64-nnz CV 0.3-1.2 in weights/STATS.md, vs 0.02-0.09 elsewhere): some
  256x64 tiles hold more than the 8192 nonzeros the kernel can stage, and it silently drops the rest. Flagged rows are excluded
  from the medians above and counted as `(k wrong)`.
- **Official SpInfer** crashed (illegal memory access, every Split_K) on 12 of the 207 (layer, mask) cases: the same o_proj/out_proj
  layers at 50-80% and the block-0 q/k/v SparseGPT-retrained 50% layers, all with `max_nnz_intile` >= 3136 of 4096 in some 64x64
  tile (the densest tile of an iid 50% matrix has ~2240). Counted as `(k crashed)`.
- Sputnik, cuSPARSE and cuSPARSELt were correct everywhere.

## Real masks vs synthetic iid masks (same shape, sparsity, N): median over layers of us_real / us_iid

Reading: the tensor-core kernels (Flash-LLM, SpInfer) are within 1-3% of the iid numbers wherever they are correct, because their
cost is set by the nonzero count per 64-wide K-slab and Split-K balances the slabs; the row-oriented CUDA-core kernels move with the
row-nnz distribution: Wanda masks (exactly equal nnz per row, row-nnz CV = 0) make Sputnik 5-10% *faster* than iid (whose rows have a
Poisson spread) at 70-90%, while the SparseGPT-retrained masks (row-nnz CV 0.13-0.19, min..max 751..3126 of 4096 at 50%) make
Sputnik and cuSPARSE ALG3 1.2-1.5x *slower* than iid, since the longest rows set the warp time. Pairs where the iid reference itself
was incorrect (Flash-LLM at 50%) are omitted.

| kernel | model | method | sparsity | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|---|
| SpInfer official | llama2-7b-nm50 | sgpt | 50% | 1.00 (0.98-1.03) | 1.01 (1.00-1.03) | 1.00 (0.99-1.01) |
| Sputnik fp16 | llama2-7b-nm50 | sgpt | 50% | 1.23 (0.95-1.42) | 1.17 (1.02-1.33) | 1.21 (1.01-1.38) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | sgpt | 50% | 1.26 (1.02-1.60) | 1.09 (1.05-1.32) | 1.09 (1.06-1.18) |
| Flash-LLM official | llama2-7b-nm50 | sgpt | 60% | 1.00 (0.99-1.01) | 1.00 (0.98-1.00) | 1.00 (1.00-1.01) |
| SpInfer official | llama2-7b-nm50 | sgpt | 60% | 1.00 (0.99-1.00) | 0.97 (0.97-1.02) | 1.00 (1.00-1.02) |
| Sputnik fp16 | llama2-7b-nm50 | sgpt | 60% | 1.29 (0.94-1.62) | 1.24 (1.03-1.50) | 1.29 (1.02-1.56) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | sgpt | 60% | 1.34 (1.01-1.79) | 1.12 (1.05-1.40) | 1.08 (1.07-1.22) |
| Flash-LLM official | llama2-7b-nm50 | sgpt | 70% | 1.00 (1.00-1.03) | 1.00 (1.00-1.04) | 1.00 (0.99-1.00) |
| SpInfer official | llama2-7b-nm50 | sgpt | 70% | 1.00 (0.98-1.02) | 1.00 (0.99-1.05) | 1.00 (1.00-1.01) |
| Sputnik fp16 | llama2-7b-nm50 | sgpt | 70% | 1.50 (0.96-1.85) | 1.38 (1.04-1.69) | 1.49 (1.02-1.83) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | sgpt | 70% | 1.50 (1.01-2.15) | 1.10 (1.03-1.53) | 1.09 (1.07-1.30) |
| SpInfer official | llama2-7b-nm50 | sparsegpt_retrained | 50% | 1.00 (0.98-1.04) | 1.01 (1.00-1.03) | 1.00 (0.99-1.01) |
| GeneralSparse official | llama2-7b-nm50 | sparsegpt_retrained | 50% | 0.99 (0.97-1.01) | - | - |
| Sputnik fp16 | llama2-7b-nm50 | sparsegpt_retrained | 50% | 1.23 (0.95-1.42) | 1.17 (1.02-1.33) | 1.22 (1.01-1.38) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | sparsegpt_retrained | 50% | 1.27 (1.03-1.60) | 1.09 (1.05-1.32) | 1.09 (1.06-1.18) |
| SpInfer official | llama2-7b-nm50 | wanda | 50% | 0.98 (0.92-1.03) | 0.98 (0.92-1.03) | 0.99 (0.92-1.00) |
| GeneralSparse official | llama2-7b-nm50 | wanda | 50% | 0.91 (0.86-0.98) | - | - |
| Sputnik fp16 | llama2-7b-nm50 | wanda | 50% | 0.95 (0.91-0.99) | 0.96 (0.90-0.99) | 0.96 (0.91-0.99) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | wanda | 50% | 1.02 (1.01-1.04) | 1.06 (0.99-1.08) | 1.05 (0.96-1.07) |
| Flash-LLM official | llama2-7b-nm50 | wanda | 60% | 1.00 (0.94-1.01) | 0.99 (0.94-1.00) | 1.00 (0.95-1.01) |
| SpInfer official | llama2-7b-nm50 | wanda | 60% | 1.00 (0.96-1.00) | 0.97 (0.93-1.02) | 1.00 (0.96-1.02) |
| Sputnik fp16 | llama2-7b-nm50 | wanda | 60% | 0.98 (0.94-1.05) | 0.99 (0.95-1.00) | 0.97 (0.95-0.99) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | wanda | 60% | 1.01 (0.99-1.03) | 1.07 (1.05-1.10) | 1.07 (1.03-1.09) |
| Flash-LLM official | llama2-7b-nm50 | wanda | 70% | 1.00 (0.99-1.04) | 1.00 (1.00-1.07) | 1.00 (0.98-1.04) |
| SpInfer official | llama2-7b-nm50 | wanda | 70% | 1.00 (0.98-1.04) | 1.00 (1.00-1.04) | 1.00 (1.00-1.02) |
| GeneralSparse official | llama2-7b-nm50 | wanda | 70% | 0.96 (0.95-1.11) | - | - |
| Sputnik fp16 | llama2-7b-nm50 | wanda | 70% | 0.94 (0.92-1.05) | 0.94 (0.94-0.97) | 0.96 (0.94-0.98) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | wanda | 70% | 1.00 (0.99-1.10) | 1.07 (1.05-1.09) | 1.08 (1.06-1.09) |
| Flash-LLM official | llama2-7b-nm50 | wanda | 80% | 1.00 (1.00-1.05) | 1.00 (0.96-1.06) | 1.00 (0.99-1.09) |
| SpInfer official | llama2-7b-nm50 | wanda | 80% | 1.00 (0.98-1.00) | 1.00 (0.96-1.02) | 1.00 (1.00-1.04) |
| Sputnik fp16 | llama2-7b-nm50 | wanda | 80% | 1.00 (0.97-1.13) | 1.00 (0.92-1.02) | 0.97 (0.91-1.02) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | wanda | 80% | 0.97 (0.95-1.06) | 1.02 (1.00-1.09) | 1.03 (1.01-1.09) |
| Flash-LLM official | llama2-7b-nm50 | wanda | 90% | 1.00 (1.00-1.14) | 1.00 (0.98-1.08) | 1.00 (1.00-1.11) |
| SpInfer official | llama2-7b-nm50 | wanda | 90% | 1.00 (0.95-1.02) | 1.00 (1.00-1.04) | 1.00 (1.00-1.01) |
| GeneralSparse official | llama2-7b-nm50 | wanda | 90% | 0.97 (0.96-0.99) | - | - |
| Sputnik fp16 | llama2-7b-nm50 | wanda | 90% | 0.90 (0.82-1.03) | 0.93 (0.68-0.99) | 0.90 (0.74-1.11) |
| cuSPARSE CSR ALG3 | llama2-7b-nm50 | wanda | 90% | 0.95 (0.91-1.02) | 1.01 (0.95-1.06) | 1.01 (0.95-1.07) |
| Flash-LLM official | llama2-7b-nm70 | sparsegpt_retrained | 70% | 1.00 (1.00-1.04) | 1.02 (1.00-1.04) | 1.00 (1.00-1.00) |
| SpInfer official | llama2-7b-nm70 | sparsegpt_retrained | 70% | 1.00 (0.98-1.02) | 1.00 (1.00-1.05) | 1.00 (1.00-1.02) |
| Sputnik fp16 | llama2-7b-nm70 | sparsegpt_retrained | 70% | 1.51 (0.96-1.87) | 1.37 (1.02-1.68) | 1.49 (1.03-1.85) |
| cuSPARSE CSR ALG3 | llama2-7b-nm70 | sparsegpt_retrained | 70% | 1.52 (1.01-2.18) | 1.11 (1.03-1.54) | 1.10 (1.07-1.30) |
| SpInfer official | opt-6.7b | sgpt | 50% | 1.00 (1.00-1.03) | 1.00 (1.00-1.03) | 1.00 (0.99-1.02) |
| Sputnik fp16 | opt-6.7b | sgpt | 50% | 1.12 (1.00-1.59) | 1.10 (0.99-1.47) | 1.11 (1.00-1.55) |
| cuSPARSE CSR ALG3 | opt-6.7b | sgpt | 50% | 1.21 (1.00-1.59) | 1.11 (1.07-1.37) | 1.09 (1.07-1.21) |
| Flash-LLM official | opt-6.7b | sgpt | 60% | 1.00 (0.99-1.02) | 1.00 (0.98-1.03) | 1.00 (0.99-1.02) |
| SpInfer official | opt-6.7b | sgpt | 60% | 1.00 (0.99-1.00) | 0.97 (0.97-1.01) | 1.00 (0.99-1.03) |
| Sputnik fp16 | opt-6.7b | sgpt | 60% | 1.18 (1.00-1.87) | 1.17 (0.99-1.74) | 1.17 (1.03-1.83) |
| cuSPARSE CSR ALG3 | opt-6.7b | sgpt | 60% | 1.26 (1.03-1.81) | 1.13 (1.07-1.50) | 1.10 (1.07-1.27) |
| Flash-LLM official | opt-6.7b | sgpt | 70% | 1.00 (0.99-1.07) | 1.03 (0.99-1.10) | 1.00 (1.00-1.10) |
| SpInfer official | opt-6.7b | sgpt | 70% | 1.00 (0.95-1.04) | 1.00 (0.99-1.04) | 1.00 (1.00-1.00) |
| Sputnik fp16 | opt-6.7b | sgpt | 70% | 1.26 (1.00-2.26) | 1.19 (0.99-2.04) | 1.27 (1.01-2.26) |
| cuSPARSE CSR ALG3 | opt-6.7b | sgpt | 70% | 1.35 (1.04-2.13) | 1.15 (1.08-1.54) | 1.11 (1.07-1.30) |
| SpInfer official | opt-6.7b | wanda | 50% | 1.00 (1.00-1.03) | 1.00 (1.00-1.03) | 1.00 (0.99-1.02) |
| GeneralSparse official | opt-6.7b | wanda | 50% | 0.89 (0.88-0.89) | - | - |
| Sputnik fp16 | opt-6.7b | wanda | 50% | 0.89 (0.79-0.90) | 0.90 (0.84-0.91) | 0.87 (0.78-0.87) |
| cuSPARSE CSR ALG3 | opt-6.7b | wanda | 50% | 1.03 (0.98-1.05) | 1.09 (1.07-1.10) | 1.09 (1.07-1.10) |
| Flash-LLM official | opt-6.7b | wanda | 60% | 1.00 (1.00-1.02) | 1.00 (0.98-1.03) | 1.00 (1.00-1.01) |
| SpInfer official | opt-6.7b | wanda | 60% | 1.00 (0.99-1.00) | 0.98 (0.97-1.01) | 1.00 (0.99-1.01) |
| Sputnik fp16 | opt-6.7b | wanda | 60% | 0.98 (0.94-1.04) | 0.99 (0.96-1.02) | 0.97 (0.94-1.03) |
| cuSPARSE CSR ALG3 | opt-6.7b | wanda | 60% | 1.01 (0.99-1.03) | 1.07 (1.05-1.08) | 1.07 (1.06-1.08) |
| Flash-LLM official | opt-6.7b | wanda | 70% | 1.00 (0.99-1.04) | 1.03 (0.99-1.04) | 1.00 (1.00-1.03) |
| SpInfer official | opt-6.7b | wanda | 70% | 1.00 (1.00-1.05) | 1.02 (1.00-1.04) | 1.00 (1.00-1.00) |
| GeneralSparse official | opt-6.7b | wanda | 70% | 0.97 (0.95-0.97) | - | - |
| Sputnik fp16 | opt-6.7b | wanda | 70% | 0.94 (0.91-1.00) | 0.94 (0.94-0.99) | 0.97 (0.92-1.01) |
| cuSPARSE CSR ALG3 | opt-6.7b | wanda | 70% | 1.00 (0.98-1.02) | 1.07 (1.04-1.08) | 1.08 (1.04-1.08) |
| Flash-LLM official | opt-6.7b | wanda | 80% | 1.00 (1.00-1.04) | 1.00 (0.96-1.01) | 1.00 (0.99-1.01) |
| SpInfer official | opt-6.7b | wanda | 80% | 1.00 (0.99-1.04) | 1.00 (0.96-1.04) | 1.00 (1.00-1.00) |
| Sputnik fp16 | opt-6.7b | wanda | 80% | 1.00 (0.94-1.00) | 1.00 (0.95-1.00) | 0.97 (0.94-0.98) |
| cuSPARSE CSR ALG3 | opt-6.7b | wanda | 80% | 0.97 (0.91-1.05) | 1.02 (0.96-1.08) | 1.04 (0.97-1.08) |
| Flash-LLM official | opt-6.7b | wanda | 90% | 1.00 (1.00-1.14) | 1.00 (0.99-1.08) | 1.00 (1.00-1.10) |
| SpInfer official | opt-6.7b | wanda | 90% | 1.00 (0.95-1.02) | 1.00 (0.98-1.03) | 1.00 (1.00-1.00) |
| GeneralSparse official | opt-6.7b | wanda | 90% | 0.97 (0.96-0.99) | - | - |
| Sputnik fp16 | opt-6.7b | wanda | 90% | 0.90 (0.82-0.96) | 0.90 (0.73-0.94) | 0.89 (0.74-0.99) |
| cuSPARSE CSR ALG3 | opt-6.7b | wanda | 90% | 0.95 (0.84-1.03) | 1.01 (0.89-1.07) | 1.01 (0.89-1.07) |

