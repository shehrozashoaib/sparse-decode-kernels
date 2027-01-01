# Decode budgets for the RTX A6000 (sm_86), written BEFORE any kernel was timed on it

Generated 2026-12-29 20:17:33 by ideas/budgets.py with the constants measured in microbench/logs_A6000 (84 SMs, 1.80 GHz, 713 GB/s, HMMA f32-acc 16 cycles). BW_PRACT is NOT measured: it is 713 x the 4090's 900/957. Table column titles '@957/@900' are the script's fixed 4090 labels: here they are 713 and 671 GB/s.

per-SM DRAM share: 4.716 B/cycle = 8.49 GB/s; issue/byte = 0.85, int/byte = 0.42, L1 wf/byte = 0.235, HMMA/byte = 0.0530

## sparsity 50%  (nnz per tile 2048)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 126.5 | 134.5 | 1737 | 6949 | 3474 | 434.3 | 1928 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 33.6 | 35.7 | 461 | 1846 | 923 | 115.4 | 512 |
| Tiled-CSL (32 b/nnz + 4 B off) | 8196 | 16.01 | 90.2 | 126.5 | 134.6 | 1738 | 6952 | 3476 | 434.5 | 1929 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 8256 | 16.12 | 90.9 | 127.5 | 135.5 | 1751 | 7003 | 3502 | 437.7 | 1943 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 6208 | 12.12 | 68.3 | 95.8 | 101.9 | 1316 | 5266 | 2633 | 329.1 | 1461 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 4612 | 9.01 | 50.8 | 71.2 | 75.7 | 978 | 3912 | 1956 | 244.5 | 1086 |
| Rice-delta idx k=0 (2.00 b/nnz) + 16 b/nnz | 4672 | 9.12 | 51.4 | 72.1 | 76.7 | 991 | 3963 | 1982 | 247.7 | 1100 |
| entropy bound idx (2.00 b/nnz) + 16 b/nnz | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 4612 | 9.01 | 50.8 | 71.2 | 75.7 | 978 | 3912 | 1956 | 244.5 | 1086 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1668 | 3.26 | 18.4 | 25.8 | 27.4 | 354 | 1415 | 707 | 88.4 | 393 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |

## sparsity 60%  (nnz per tile 1638)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 126.5 | 134.5 | 1737 | 6949 | 3474 | 434.3 | 1928 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 33.6 | 35.7 | 461 | 1846 | 923 | 115.4 | 512 |
| Tiled-CSL (32 b/nnz + 4 B off) | 6558 | 12.81 | 72.2 | 101.2 | 107.7 | 1391 | 5562 | 2781 | 347.7 | 1544 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 6618 | 12.93 | 72.8 | 102.2 | 108.6 | 1403 | 5613 | 2807 | 350.8 | 1558 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 76.9 | 81.7 | 1056 | 4224 | 2112 | 264.0 | 1172 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 3793 | 7.41 | 41.8 | 58.6 | 62.3 | 804 | 3217 | 1609 | 201.1 | 893 |
| Rice-delta idx k=0 (2.50 b/nnz) + 16 b/nnz | 3853 | 7.53 | 42.4 | 59.5 | 63.3 | 817 | 3268 | 1634 | 204.3 | 907 |
| entropy bound idx (2.43 b/nnz) + 16 b/nnz | 3774 | 7.37 | 41.5 | 58.3 | 62.0 | 800 | 3201 | 1601 | 200.1 | 888 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 3793 | 7.41 | 41.8 | 58.6 | 62.3 | 804 | 3217 | 1609 | 201.1 | 893 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1463 | 2.86 | 16.1 | 22.6 | 24.0 | 310 | 1241 | 621 | 77.6 | 344 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 3789 | 7.40 | 41.7 | 58.5 | 62.2 | 803 | 3214 | 1607 | 200.9 | 892 |

## sparsity 70%  (nnz per tile 1229)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 126.5 | 134.5 | 1737 | 6949 | 3474 | 434.3 | 1928 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 33.6 | 35.7 | 461 | 1846 | 923 | 115.4 | 512 |
| Tiled-CSL (32 b/nnz + 4 B off) | 4919 | 9.61 | 54.2 | 75.9 | 80.8 | 1043 | 4173 | 2086 | 260.8 | 1158 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 76.9 | 81.7 | 1056 | 4224 | 2112 | 264.0 | 1172 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 3750 | 7.33 | 41.3 | 57.9 | 61.6 | 795 | 3181 | 1591 | 198.8 | 883 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2974 | 5.81 | 32.7 | 45.9 | 48.8 | 631 | 2522 | 1261 | 157.6 | 700 |
| Rice-delta idx k=1 (2.96 b/nnz) + 16 b/nnz | 2976 | 5.81 | 32.8 | 46.0 | 48.9 | 631 | 2525 | 1262 | 157.8 | 701 |
| entropy bound idx (2.94 b/nnz) + 16 b/nnz | 2909 | 5.68 | 32.0 | 44.9 | 47.8 | 617 | 2467 | 1234 | 154.2 | 685 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2974 | 5.81 | 32.7 | 45.9 | 48.8 | 631 | 2522 | 1261 | 157.6 | 700 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1258 | 2.46 | 13.9 | 19.4 | 20.7 | 267 | 1067 | 534 | 66.7 | 296 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2970 | 5.80 | 32.7 | 45.8 | 48.8 | 630 | 2519 | 1259 | 157.4 | 699 |

## sparsity 80%  (nnz per tile 819)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 126.5 | 134.5 | 1737 | 6949 | 3474 | 434.3 | 1928 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 33.6 | 35.7 | 461 | 1846 | 923 | 115.4 | 512 |
| Tiled-CSL (32 b/nnz + 4 B off) | 3281 | 6.41 | 36.1 | 50.7 | 53.9 | 696 | 2783 | 1391 | 173.9 | 772 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 3341 | 6.52 | 36.8 | 51.6 | 54.8 | 708 | 2834 | 1417 | 177.1 | 786 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 2522 | 4.92 | 27.8 | 38.9 | 41.4 | 535 | 2139 | 1069 | 133.7 | 594 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2154 | 4.21 | 23.7 | 33.3 | 35.4 | 457 | 1827 | 914 | 114.2 | 507 |
| Rice-delta idx k=2 (3.69 b/nnz) + 16 b/nnz | 2081 | 4.06 | 22.9 | 32.1 | 34.2 | 441 | 1765 | 882 | 110.3 | 490 |
| entropy bound idx (3.61 b/nnz) + 16 b/nnz | 2008 | 3.92 | 22.1 | 31.0 | 33.0 | 426 | 1703 | 852 | 106.5 | 473 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2154 | 4.21 | 23.7 | 33.3 | 35.4 | 457 | 1827 | 914 | 114.2 | 507 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1054 | 2.06 | 11.6 | 16.3 | 17.3 | 223 | 894 | 447 | 55.9 | 248 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2150 | 4.20 | 23.7 | 33.2 | 35.3 | 456 | 1824 | 912 | 114.0 | 506 |

## sparsity 90%  (nnz per tile 410)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 126.5 | 134.5 | 1737 | 6949 | 3474 | 434.3 | 1928 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 33.6 | 35.7 | 461 | 1846 | 923 | 115.4 | 512 |
| Tiled-CSL (32 b/nnz + 4 B off) | 1642 | 3.21 | 18.1 | 25.4 | 27.0 | 348 | 1393 | 697 | 87.1 | 387 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 1702 | 3.32 | 18.7 | 26.3 | 27.9 | 361 | 1444 | 722 | 90.3 | 401 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 1293 | 2.52 | 14.2 | 20.0 | 21.2 | 274 | 1097 | 548 | 68.5 | 304 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 1335 | 2.61 | 14.7 | 20.6 | 21.9 | 283 | 1133 | 566 | 70.8 | 314 |
| Rice-delta idx k=3 (4.76 b/nnz) + 16 b/nnz | 1127 | 2.20 | 12.4 | 17.4 | 18.5 | 239 | 956 | 478 | 59.7 | 265 |
| entropy bound idx (4.69 b/nnz) + 16 b/nnz | 1059 | 2.07 | 11.7 | 16.4 | 17.4 | 225 | 899 | 449 | 56.2 | 249 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 71.1 | 75.6 | 977 | 3909 | 1954 | 244.3 | 1085 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 1335 | 2.61 | 14.7 | 20.6 | 21.9 | 283 | 1133 | 566 | 70.8 | 314 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 849 | 1.66 | 9.3 | 13.1 | 13.9 | 180 | 720 | 360 | 45.0 | 200 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 1331 | 2.60 | 14.7 | 20.6 | 21.9 | 282 | 1129 | 565 | 70.6 | 313 |

## Little's law (per SM)
unloaded, 298 ns: bytes in flight per SM = 2528 B = 4.9 warp-level cp.async (512 B each) = 158 lane-level 16 B copies
    4 warps/SM: 1.23 outstanding cp.async warp-instr per warp (39.5 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 0.62 outstanding cp.async warp-instr per warp (19.7 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.41 outstanding cp.async warp-instr per warp (13.2 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.31 outstanding cp.async warp-instr per warp (9.9 per lane... i.e. per-thread 16 B copies)
loaded, assumed 2x: bytes in flight per SM = 5055 B = 9.9 warp-level cp.async (512 B each) = 316 lane-level 16 B copies
    4 warps/SM: 2.47 outstanding cp.async warp-instr per warp (79.0 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 1.23 outstanding cp.async warp-instr per warp (39.5 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.82 outstanding cp.async warp-instr per warp (26.3 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.62 outstanding cp.async warp-instr per warp (19.7 per lane... i.e. per-thread 16 B copies)

## Tiles that must be in flight per block (duty-cycle form): depth D >= latency / (tile bytes / block share)
  50% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    978 cyc -> D >= 0.55 (unloaded) / 1.10 (loaded)
  50% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   1956 cyc -> D >= 0.27 (unloaded) / 0.55 (loaded)
  50% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   3912 cyc -> D >= 0.14 (unloaded) / 0.27 (loaded)
  50% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   7824 cyc -> D >= 0.07 (unloaded) / 0.14 (loaded)
  50% 2:4 padded (8 b/w val  1 blk/SM: tile period    977 cyc -> D >= 0.55 (unloaded) / 1.10 (loaded)
  50% 2:4 padded (8 b/w val  2 blk/SM: tile period   1954 cyc -> D >= 0.27 (unloaded) / 0.55 (loaded)
  50% 2:4 padded (8 b/w val  4 blk/SM: tile period   3909 cyc -> D >= 0.14 (unloaded) / 0.27 (loaded)
  50% 2:4 padded (8 b/w val  8 blk/SM: tile period   7817 cyc -> D >= 0.07 (unloaded) / 0.14 (loaded)
  50% bitmap + int4 values ( 1 blk/SM: tile period    354 cyc -> D >= 1.52 (unloaded) / 3.03 (loaded)
  50% bitmap + int4 values ( 2 blk/SM: tile period    707 cyc -> D >= 0.76 (unloaded) / 1.52 (loaded)
  50% bitmap + int4 values ( 4 blk/SM: tile period   1415 cyc -> D >= 0.38 (unloaded) / 0.76 (loaded)
  50% bitmap + int4 values ( 8 blk/SM: tile period   2830 cyc -> D >= 0.19 (unloaded) / 0.38 (loaded)
  70% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    631 cyc -> D >= 0.85 (unloaded) / 1.70 (loaded)
  70% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   1261 cyc -> D >= 0.43 (unloaded) / 0.85 (loaded)
  70% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   2522 cyc -> D >= 0.21 (unloaded) / 0.43 (loaded)
  70% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   5045 cyc -> D >= 0.11 (unloaded) / 0.21 (loaded)
  70% 2:4 padded (8 b/w val  1 blk/SM: tile period    977 cyc -> D >= 0.55 (unloaded) / 1.10 (loaded)
  70% 2:4 padded (8 b/w val  2 blk/SM: tile period   1954 cyc -> D >= 0.27 (unloaded) / 0.55 (loaded)
  70% 2:4 padded (8 b/w val  4 blk/SM: tile period   3909 cyc -> D >= 0.14 (unloaded) / 0.27 (loaded)
  70% 2:4 padded (8 b/w val  8 blk/SM: tile period   7817 cyc -> D >= 0.07 (unloaded) / 0.14 (loaded)
  70% bitmap + int4 values ( 1 blk/SM: tile period    267 cyc -> D >= 2.01 (unloaded) / 4.02 (loaded)
  70% bitmap + int4 values ( 2 blk/SM: tile period    534 cyc -> D >= 1.00 (unloaded) / 2.01 (loaded)
  70% bitmap + int4 values ( 4 blk/SM: tile period   1067 cyc -> D >= 0.50 (unloaded) / 1.00 (loaded)
  70% bitmap + int4 values ( 8 blk/SM: tile period   2135 cyc -> D >= 0.25 (unloaded) / 0.50 (loaded)
  90% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    283 cyc -> D >= 1.89 (unloaded) / 3.79 (loaded)
  90% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period    566 cyc -> D >= 0.95 (unloaded) / 1.89 (loaded)
  90% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   1133 cyc -> D >= 0.47 (unloaded) / 0.95 (loaded)
  90% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   2265 cyc -> D >= 0.24 (unloaded) / 0.47 (loaded)
  90% 2:4 padded (8 b/w val  1 blk/SM: tile period    977 cyc -> D >= 0.55 (unloaded) / 1.10 (loaded)
  90% 2:4 padded (8 b/w val  2 blk/SM: tile period   1954 cyc -> D >= 0.27 (unloaded) / 0.55 (loaded)
  90% 2:4 padded (8 b/w val  4 blk/SM: tile period   3909 cyc -> D >= 0.14 (unloaded) / 0.27 (loaded)
  90% 2:4 padded (8 b/w val  8 blk/SM: tile period   7817 cyc -> D >= 0.07 (unloaded) / 0.14 (loaded)
  90% bitmap + int4 values ( 1 blk/SM: tile period    180 cyc -> D >= 2.98 (unloaded) / 5.96 (loaded)
  90% bitmap + int4 values ( 2 blk/SM: tile period    360 cyc -> D >= 1.49 (unloaded) / 2.98 (loaded)
  90% bitmap + int4 values ( 4 blk/SM: tile period    720 cyc -> D >= 0.74 (unloaded) / 1.49 (loaded)
  90% bitmap + int4 values ( 8 blk/SM: tile period   1440 cyc -> D >= 0.37 (unloaded) / 0.74 (loaded)

## HMMA count per 64x64 tile vs the HMMA budget (dense expansion, m16n8k16): 16 x ceil(N/8)
  N= 1: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 244.5; 70% bitmap budget 157.6; 90% bitmap budget 70.8
  N= 8: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 244.5; 70% bitmap budget 157.6; 90% bitmap budget 70.8
  N=16: 32 HMMA (dense expand), 16 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 244.5; 70% bitmap budget 157.6; 90% bitmap budget 70.8
  N=32: 64 HMMA (dense expand), 32 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 244.5; 70% bitmap budget 157.6; 90% bitmap budget 70.8
