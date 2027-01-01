# Decode budgets for RTX4090, from microbench/logs_RTX4090

Generated 2027-01-01 13:42:41, before the kernel sweep on this GPU. 128 SMs, 2.52 GHz, 956 GB/s (cp.async peak), HMMA f32-acc 32.0 cycles, unloaded latency 242 ns.
Not measured: the practical bandwidth (899 GB/s) assumes the 4090's 900/957 ratio.
The '@957', '@900' and '488 / 976 cyc' labels below are budgets.py's fixed 4090 text; the values use the constants above.

per-SM DRAM share: 2.964 B/cycle = 7.47 GB/s; issue/byte = 1.35, int/byte = 0.67, L1 wf/byte = 0.375, HMMA/byte = 0.0421

## sparsity 50%  (nnz per tile 2048)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.3 | 100.3 | 2764 | 11056 | 5528 | 345.3 | 3068 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 25.1 | 26.6 | 734 | 2937 | 1468 | 91.7 | 815 |
| Tiled-CSL (32 b/nnz + 4 B off) | 8196 | 16.01 | 90.2 | 94.4 | 100.4 | 2765 | 11062 | 5531 | 345.5 | 3070 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 8256 | 16.12 | 90.9 | 95.1 | 101.1 | 2786 | 11142 | 5571 | 348.0 | 3092 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 6208 | 12.12 | 68.3 | 71.5 | 76.0 | 2095 | 8378 | 4189 | 261.7 | 2325 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 4612 | 9.01 | 50.8 | 53.1 | 56.5 | 1556 | 6224 | 3112 | 194.4 | 1727 |
| Rice-delta idx k=0 (2.00 b/nnz) + 16 b/nnz | 4672 | 9.12 | 51.4 | 53.8 | 57.2 | 1576 | 6305 | 3153 | 196.9 | 1750 |
| entropy bound idx (2.00 b/nnz) + 16 b/nnz | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 4612 | 9.01 | 50.8 | 53.1 | 56.5 | 1556 | 6224 | 3112 | 194.4 | 1727 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1668 | 3.26 | 18.4 | 19.2 | 20.4 | 563 | 2251 | 1126 | 70.3 | 625 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |

## sparsity 60%  (nnz per tile 1638)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.3 | 100.3 | 2764 | 11056 | 5528 | 345.3 | 3068 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 25.1 | 26.6 | 734 | 2937 | 1468 | 91.7 | 815 |
| Tiled-CSL (32 b/nnz + 4 B off) | 6558 | 12.81 | 72.2 | 75.5 | 80.3 | 2213 | 8850 | 4425 | 276.4 | 2456 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 6618 | 12.93 | 72.8 | 76.2 | 81.0 | 2233 | 8931 | 4466 | 278.9 | 2478 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 57.3 | 61.0 | 1680 | 6720 | 3360 | 209.9 | 1865 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 3793 | 7.41 | 41.8 | 43.7 | 46.4 | 1280 | 5119 | 2559 | 159.9 | 1420 |
| Rice-delta idx k=0 (2.50 b/nnz) + 16 b/nnz | 3853 | 7.53 | 42.4 | 44.4 | 47.2 | 1300 | 5200 | 2600 | 162.4 | 1443 |
| entropy bound idx (2.43 b/nnz) + 16 b/nnz | 3774 | 7.37 | 41.5 | 43.5 | 46.2 | 1273 | 5093 | 2547 | 159.1 | 1413 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 3793 | 7.41 | 41.8 | 43.7 | 46.4 | 1280 | 5119 | 2559 | 159.9 | 1420 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1463 | 2.86 | 16.1 | 16.8 | 17.9 | 494 | 1975 | 987 | 61.7 | 548 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 3789 | 7.40 | 41.7 | 43.6 | 46.4 | 1278 | 5113 | 2557 | 159.7 | 1419 |

## sparsity 70%  (nnz per tile 1229)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.3 | 100.3 | 2764 | 11056 | 5528 | 345.3 | 3068 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 25.1 | 26.6 | 734 | 2937 | 1468 | 91.7 | 815 |
| Tiled-CSL (32 b/nnz + 4 B off) | 4919 | 9.61 | 54.2 | 56.6 | 60.2 | 1660 | 6639 | 3320 | 207.3 | 1842 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 57.3 | 61.0 | 1680 | 6720 | 3360 | 209.9 | 1865 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 3750 | 7.33 | 41.3 | 43.2 | 45.9 | 1265 | 5062 | 2531 | 158.1 | 1405 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2974 | 5.81 | 32.7 | 34.2 | 36.4 | 1003 | 4013 | 2007 | 125.3 | 1114 |
| Rice-delta idx k=1 (2.96 b/nnz) + 16 b/nnz | 2976 | 5.81 | 32.8 | 34.3 | 36.4 | 1004 | 4017 | 2008 | 125.5 | 1115 |
| entropy bound idx (2.94 b/nnz) + 16 b/nnz | 2909 | 5.68 | 32.0 | 33.5 | 35.6 | 981 | 3926 | 1963 | 122.6 | 1089 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2974 | 5.81 | 32.7 | 34.2 | 36.4 | 1003 | 4013 | 2007 | 125.3 | 1114 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1258 | 2.46 | 13.9 | 14.5 | 15.4 | 425 | 1698 | 849 | 53.0 | 471 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2970 | 5.80 | 32.7 | 34.2 | 36.4 | 1002 | 4008 | 2004 | 125.2 | 1112 |

## sparsity 80%  (nnz per tile 819)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.3 | 100.3 | 2764 | 11056 | 5528 | 345.3 | 3068 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 25.1 | 26.6 | 734 | 2937 | 1468 | 91.7 | 815 |
| Tiled-CSL (32 b/nnz + 4 B off) | 3281 | 6.41 | 36.1 | 37.8 | 40.2 | 1107 | 4428 | 2214 | 138.3 | 1229 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 3341 | 6.52 | 36.8 | 38.5 | 40.9 | 1127 | 4509 | 2254 | 140.8 | 1251 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 2522 | 4.92 | 27.8 | 29.0 | 30.9 | 851 | 3403 | 1702 | 106.3 | 944 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2154 | 4.21 | 23.7 | 24.8 | 26.4 | 727 | 2908 | 1454 | 90.8 | 807 |
| Rice-delta idx k=2 (3.69 b/nnz) + 16 b/nnz | 2081 | 4.06 | 22.9 | 24.0 | 25.5 | 702 | 2808 | 1404 | 87.7 | 779 |
| entropy bound idx (3.61 b/nnz) + 16 b/nnz | 2008 | 3.92 | 22.1 | 23.1 | 24.6 | 678 | 2710 | 1355 | 84.6 | 752 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2154 | 4.21 | 23.7 | 24.8 | 26.4 | 727 | 2908 | 1454 | 90.8 | 807 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1054 | 2.06 | 11.6 | 12.1 | 12.9 | 355 | 1422 | 711 | 44.4 | 395 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2150 | 4.20 | 23.7 | 24.8 | 26.3 | 726 | 2902 | 1451 | 90.6 | 805 |

## sparsity 90%  (nnz per tile 410)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 94.3 | 100.3 | 2764 | 11056 | 5528 | 345.3 | 3068 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 25.1 | 26.6 | 734 | 2937 | 1468 | 91.7 | 815 |
| Tiled-CSL (32 b/nnz + 4 B off) | 1642 | 3.21 | 18.1 | 18.9 | 20.1 | 554 | 2217 | 1108 | 69.2 | 615 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 1702 | 3.32 | 18.7 | 19.6 | 20.8 | 574 | 2298 | 1149 | 71.8 | 638 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 1293 | 2.52 | 14.2 | 14.9 | 15.8 | 436 | 1745 | 872 | 54.5 | 484 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 1335 | 2.61 | 14.7 | 15.4 | 16.3 | 451 | 1802 | 901 | 56.3 | 500 |
| Rice-delta idx k=3 (4.76 b/nnz) + 16 b/nnz | 1127 | 2.20 | 12.4 | 13.0 | 13.8 | 380 | 1521 | 760 | 47.5 | 422 |
| entropy bound idx (4.69 b/nnz) + 16 b/nnz | 1059 | 2.07 | 11.7 | 12.2 | 13.0 | 357 | 1430 | 715 | 44.6 | 397 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 53.1 | 56.4 | 1555 | 6219 | 3110 | 194.2 | 1726 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 1335 | 2.61 | 14.7 | 15.4 | 16.3 | 451 | 1802 | 901 | 56.3 | 500 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 849 | 1.66 | 9.3 | 9.8 | 10.4 | 286 | 1146 | 573 | 35.8 | 318 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 1331 | 2.60 | 14.7 | 15.3 | 16.3 | 449 | 1797 | 898 | 56.1 | 499 |

## Little's law (per SM)
unloaded 488 cyc: bytes in flight per SM = 1808 B = 3.5 warp-level cp.async (512 B each) = 113 lane-level 16 B copies
    4 warps/SM: 0.88 outstanding cp.async warp-instr per warp (28.2 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 0.44 outstanding cp.async warp-instr per warp (14.1 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.29 outstanding cp.async warp-instr per warp (9.4 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.22 outstanding cp.async warp-instr per warp (7.1 per lane... i.e. per-thread 16 B copies)
loaded, assumed 2x = 976 cyc: bytes in flight per SM = 3616 B = 7.1 warp-level cp.async (512 B each) = 226 lane-level 16 B copies
    4 warps/SM: 1.77 outstanding cp.async warp-instr per warp (56.5 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 0.88 outstanding cp.async warp-instr per warp (28.2 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.59 outstanding cp.async warp-instr per warp (18.8 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.44 outstanding cp.async warp-instr per warp (14.1 per lane... i.e. per-thread 16 B copies)

## Tiles that must be in flight per block (duty-cycle form): depth D >= latency / (tile bytes / block share)
  50% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period   1556 cyc -> D >= 0.39 (unloaded) / 0.78 (loaded)
  50% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   3112 cyc -> D >= 0.20 (unloaded) / 0.39 (loaded)
  50% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   6224 cyc -> D >= 0.10 (unloaded) / 0.20 (loaded)
  50% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period  12449 cyc -> D >= 0.05 (unloaded) / 0.10 (loaded)
  50% 2:4 padded (8 b/w val  1 blk/SM: tile period   1555 cyc -> D >= 0.39 (unloaded) / 0.78 (loaded)
  50% 2:4 padded (8 b/w val  2 blk/SM: tile period   3110 cyc -> D >= 0.20 (unloaded) / 0.39 (loaded)
  50% 2:4 padded (8 b/w val  4 blk/SM: tile period   6219 cyc -> D >= 0.10 (unloaded) / 0.20 (loaded)
  50% 2:4 padded (8 b/w val  8 blk/SM: tile period  12438 cyc -> D >= 0.05 (unloaded) / 0.10 (loaded)
  50% bitmap + int4 values ( 1 blk/SM: tile period    563 cyc -> D >= 1.08 (unloaded) / 2.17 (loaded)
  50% bitmap + int4 values ( 2 blk/SM: tile period   1126 cyc -> D >= 0.54 (unloaded) / 1.08 (loaded)
  50% bitmap + int4 values ( 4 blk/SM: tile period   2251 cyc -> D >= 0.27 (unloaded) / 0.54 (loaded)
  50% bitmap + int4 values ( 8 blk/SM: tile period   4502 cyc -> D >= 0.14 (unloaded) / 0.27 (loaded)
  70% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period   1003 cyc -> D >= 0.61 (unloaded) / 1.22 (loaded)
  70% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   2007 cyc -> D >= 0.30 (unloaded) / 0.61 (loaded)
  70% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   4013 cyc -> D >= 0.15 (unloaded) / 0.30 (loaded)
  70% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   8026 cyc -> D >= 0.08 (unloaded) / 0.15 (loaded)
  70% 2:4 padded (8 b/w val  1 blk/SM: tile period   1555 cyc -> D >= 0.39 (unloaded) / 0.78 (loaded)
  70% 2:4 padded (8 b/w val  2 blk/SM: tile period   3110 cyc -> D >= 0.20 (unloaded) / 0.39 (loaded)
  70% 2:4 padded (8 b/w val  4 blk/SM: tile period   6219 cyc -> D >= 0.10 (unloaded) / 0.20 (loaded)
  70% 2:4 padded (8 b/w val  8 blk/SM: tile period  12438 cyc -> D >= 0.05 (unloaded) / 0.10 (loaded)
  70% bitmap + int4 values ( 1 blk/SM: tile period    425 cyc -> D >= 1.44 (unloaded) / 2.87 (loaded)
  70% bitmap + int4 values ( 2 blk/SM: tile period    849 cyc -> D >= 0.72 (unloaded) / 1.44 (loaded)
  70% bitmap + int4 values ( 4 blk/SM: tile period   1698 cyc -> D >= 0.36 (unloaded) / 0.72 (loaded)
  70% bitmap + int4 values ( 8 blk/SM: tile period   3397 cyc -> D >= 0.18 (unloaded) / 0.36 (loaded)
  90% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    451 cyc -> D >= 1.35 (unloaded) / 2.71 (loaded)
  90% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period    901 cyc -> D >= 0.68 (unloaded) / 1.35 (loaded)
  90% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   1802 cyc -> D >= 0.34 (unloaded) / 0.68 (loaded)
  90% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   3604 cyc -> D >= 0.17 (unloaded) / 0.34 (loaded)
  90% 2:4 padded (8 b/w val  1 blk/SM: tile period   1555 cyc -> D >= 0.39 (unloaded) / 0.78 (loaded)
  90% 2:4 padded (8 b/w val  2 blk/SM: tile period   3110 cyc -> D >= 0.20 (unloaded) / 0.39 (loaded)
  90% 2:4 padded (8 b/w val  4 blk/SM: tile period   6219 cyc -> D >= 0.10 (unloaded) / 0.20 (loaded)
  90% 2:4 padded (8 b/w val  8 blk/SM: tile period  12438 cyc -> D >= 0.05 (unloaded) / 0.10 (loaded)
  90% bitmap + int4 values ( 1 blk/SM: tile period    286 cyc -> D >= 2.13 (unloaded) / 4.26 (loaded)
  90% bitmap + int4 values ( 2 blk/SM: tile period    573 cyc -> D >= 1.06 (unloaded) / 2.13 (loaded)
  90% bitmap + int4 values ( 4 blk/SM: tile period   1146 cyc -> D >= 0.53 (unloaded) / 1.06 (loaded)
  90% bitmap + int4 values ( 8 blk/SM: tile period   2291 cyc -> D >= 0.27 (unloaded) / 0.53 (loaded)

## HMMA count per 64x64 tile vs the HMMA budget (dense expansion, m16n8k16): 16 x ceil(N/8)
  N= 1: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 194.4; 70% bitmap budget 125.3; 90% bitmap budget 56.3
  N= 8: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 194.4; 70% bitmap budget 125.3; 90% bitmap budget 56.3
  N=16: 32 HMMA (dense expand), 16 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 194.4; 70% bitmap budget 125.3; 90% bitmap budget 56.3
  N=32: 64 HMMA (dense expand), 32 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 194.4; 70% bitmap budget 125.3; 90% bitmap budget 56.3
