# Decode budgets for PRO6000, from microbench/logs_PRO6000

Generated 2026-12-30 08:18:46, before the kernel sweep on this GPU. 188 SMs, 2.82 GHz, 1644 GB/s (cp.async peak), HMMA f32-acc 16.0 cycles, unloaded latency 327 ns.
Not measured: the practical bandwidth (1546 GB/s) assumes the 4090's 900/957 ratio.
The '@957', '@900' and '488 / 976 cyc' labels below are budgets.py's fixed 4090 text; the values use the constants above.

per-SM DRAM share: 3.101 B/cycle = 8.74 GB/s; issue/byte = 1.29, int/byte = 0.64, L1 wf/byte = 0.358, HMMA/byte = 0.0806

## sparsity 50%  (nnz per tile 2048)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 54.9 | 58.3 | 2642 | 10567 | 5284 | 660.0 | 2932 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 14.6 | 15.5 | 702 | 2807 | 1403 | 175.3 | 779 |
| Tiled-CSL (32 b/nnz + 4 B off) | 8196 | 16.01 | 90.2 | 54.9 | 58.4 | 2643 | 10572 | 5286 | 660.4 | 2934 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 8256 | 16.12 | 90.9 | 55.3 | 58.8 | 2662 | 10650 | 5325 | 665.2 | 2955 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 6208 | 12.12 | 68.3 | 41.6 | 44.2 | 2002 | 8008 | 4004 | 500.2 | 2222 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 4612 | 9.01 | 50.8 | 30.9 | 32.8 | 1487 | 5949 | 2975 | 371.6 | 1651 |
| Rice-delta idx k=0 (2.00 b/nnz) + 16 b/nnz | 4672 | 9.12 | 51.4 | 31.3 | 33.3 | 1507 | 6027 | 3013 | 376.4 | 1672 |
| entropy bound idx (2.00 b/nnz) + 16 b/nnz | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 4612 | 9.01 | 50.8 | 30.9 | 32.8 | 1487 | 5949 | 2975 | 371.6 | 1651 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1668 | 3.26 | 18.4 | 11.2 | 11.9 | 538 | 2152 | 1076 | 134.4 | 597 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |

## sparsity 60%  (nnz per tile 1638)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 54.9 | 58.3 | 2642 | 10567 | 5284 | 660.0 | 2932 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 14.6 | 15.5 | 702 | 2807 | 1403 | 175.3 | 779 |
| Tiled-CSL (32 b/nnz + 4 B off) | 6558 | 12.81 | 72.2 | 43.9 | 46.7 | 2115 | 8459 | 4229 | 528.3 | 2347 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 6618 | 12.93 | 72.8 | 44.3 | 47.1 | 2134 | 8536 | 4268 | 533.2 | 2369 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 33.3 | 35.5 | 1606 | 6423 | 3211 | 401.2 | 1782 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 3793 | 7.41 | 41.8 | 25.4 | 27.0 | 1223 | 4892 | 2446 | 305.6 | 1358 |
| Rice-delta idx k=0 (2.50 b/nnz) + 16 b/nnz | 3853 | 7.53 | 42.4 | 25.8 | 27.4 | 1242 | 4970 | 2485 | 310.4 | 1379 |
| entropy bound idx (2.43 b/nnz) + 16 b/nnz | 3774 | 7.37 | 41.5 | 25.3 | 26.9 | 1217 | 4868 | 2434 | 304.1 | 1351 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 3793 | 7.41 | 41.8 | 25.4 | 27.0 | 1223 | 4892 | 2446 | 305.6 | 1358 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1463 | 2.86 | 16.1 | 9.8 | 10.4 | 472 | 1887 | 944 | 117.9 | 524 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 3789 | 7.40 | 41.7 | 25.4 | 27.0 | 1222 | 4887 | 2444 | 305.3 | 1356 |

## sparsity 70%  (nnz per tile 1229)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 54.9 | 58.3 | 2642 | 10567 | 5284 | 660.0 | 2932 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 14.6 | 15.5 | 702 | 2807 | 1403 | 175.3 | 779 |
| Tiled-CSL (32 b/nnz + 4 B off) | 4919 | 9.61 | 54.2 | 32.9 | 35.0 | 1586 | 6345 | 3173 | 396.3 | 1761 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 4979 | 9.73 | 54.8 | 33.3 | 35.5 | 1606 | 6423 | 3211 | 401.2 | 1782 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 3750 | 7.33 | 41.3 | 25.1 | 26.7 | 1209 | 4838 | 2419 | 302.2 | 1342 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2974 | 5.81 | 32.7 | 19.9 | 21.2 | 959 | 3836 | 1918 | 239.6 | 1064 |
| Rice-delta idx k=1 (2.96 b/nnz) + 16 b/nnz | 2976 | 5.81 | 32.8 | 19.9 | 21.2 | 960 | 3839 | 1920 | 239.8 | 1065 |
| entropy bound idx (2.94 b/nnz) + 16 b/nnz | 2909 | 5.68 | 32.0 | 19.5 | 20.7 | 938 | 3752 | 1876 | 234.4 | 1041 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2974 | 5.81 | 32.7 | 19.9 | 21.2 | 959 | 3836 | 1918 | 239.6 | 1064 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1258 | 2.46 | 13.9 | 8.4 | 9.0 | 406 | 1623 | 812 | 101.4 | 450 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2970 | 5.80 | 32.7 | 19.9 | 21.1 | 958 | 3831 | 1915 | 239.3 | 1063 |

## sparsity 80%  (nnz per tile 819)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 54.9 | 58.3 | 2642 | 10567 | 5284 | 660.0 | 2932 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 14.6 | 15.5 | 702 | 2807 | 1403 | 175.3 | 779 |
| Tiled-CSL (32 b/nnz + 4 B off) | 3281 | 6.41 | 36.1 | 22.0 | 23.4 | 1058 | 4232 | 2116 | 264.3 | 1174 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 3341 | 6.52 | 36.8 | 22.4 | 23.8 | 1077 | 4309 | 2155 | 269.2 | 1196 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 2522 | 4.92 | 27.8 | 16.9 | 18.0 | 813 | 3253 | 1626 | 203.2 | 903 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 2154 | 4.21 | 23.7 | 14.4 | 15.3 | 695 | 2779 | 1390 | 173.6 | 771 |
| Rice-delta idx k=2 (3.69 b/nnz) + 16 b/nnz | 2081 | 4.06 | 22.9 | 13.9 | 14.8 | 671 | 2684 | 1342 | 167.6 | 745 |
| entropy bound idx (3.61 b/nnz) + 16 b/nnz | 2008 | 3.92 | 22.1 | 13.4 | 14.3 | 648 | 2590 | 1295 | 161.8 | 719 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 2154 | 4.21 | 23.7 | 14.4 | 15.3 | 695 | 2779 | 1390 | 173.6 | 771 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 1054 | 2.06 | 11.6 | 7.1 | 7.5 | 340 | 1359 | 680 | 84.9 | 377 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 2150 | 4.20 | 23.7 | 14.4 | 15.3 | 693 | 2774 | 1387 | 173.3 | 770 |

## sparsity 90%  (nnz per tile 410)
| format | B/tile | b/w | layer MB | us @957 | us @900 | T cyc | issue | int | HMMA | L1 wf |
|---|---|---|---|---|---|---|---|---|---|---|
| dense fp16 (16 b/w) | 8192 | 16.00 | 90.2 | 54.9 | 58.3 | 2642 | 10567 | 5284 | 660.0 | 2932 |
| dense int4 (4 b/w, ref) | 2176 | 4.25 | 24.0 | 14.6 | 15.5 | 702 | 2807 | 1403 | 175.3 | 779 |
| Tiled-CSL (32 b/nnz + 4 B off) | 1642 | 3.21 | 18.1 | 11.0 | 11.7 | 530 | 2119 | 1059 | 132.3 | 588 |
| tile-CSR 16-bit idx (32 b/nnz + 64 cnt) | 1702 | 3.32 | 18.7 | 11.4 | 12.1 | 549 | 2196 | 1098 | 137.2 | 609 |
| tile-CSR 8-bit idx (24 b/nnz + 64 cnt) | 1293 | 2.52 | 14.2 | 8.7 | 9.2 | 417 | 1668 | 834 | 104.2 | 463 |
| bitmap (1 b/w + 16 b/nnz + 4 B off) | 1335 | 2.61 | 14.7 | 8.9 | 9.5 | 431 | 1722 | 861 | 107.6 | 478 |
| Rice-delta idx k=3 (4.76 b/nnz) + 16 b/nnz | 1127 | 2.20 | 12.4 | 7.5 | 8.0 | 363 | 1453 | 727 | 90.8 | 403 |
| entropy bound idx (4.69 b/nnz) + 16 b/nnz | 1059 | 2.07 | 11.7 | 7.1 | 7.5 | 342 | 1366 | 683 | 85.3 | 379 |
| 2:4 padded (8 b/w val + 1 b/w meta = 9 b/w) | 4608 | 9.00 | 50.7 | 30.9 | 32.8 | 1486 | 5944 | 2972 | 371.3 | 1649 |
| compressed 2:4 (<=2 of 4: 1 b/w meta + 16 b/nnz) | 1335 | 2.61 | 14.7 | 8.9 | 9.5 | 431 | 1722 | 861 | 107.6 | 478 |
| bitmap + int4 values (1 b/w + 4 b/nnz + row scales) | 849 | 1.66 | 9.3 | 5.7 | 6.0 | 274 | 1095 | 547 | 68.4 | 304 |
| row-balanced bitmap (no offsets; 1 b/w + 16 b/nnz) | 1331 | 2.60 | 14.7 | 8.9 | 9.5 | 429 | 1717 | 859 | 107.3 | 477 |

## Little's law (per SM)
unloaded 488 cyc: bytes in flight per SM = 2859 B = 5.6 warp-level cp.async (512 B each) = 179 lane-level 16 B copies
    4 warps/SM: 1.40 outstanding cp.async warp-instr per warp (44.7 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 0.70 outstanding cp.async warp-instr per warp (22.3 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.47 outstanding cp.async warp-instr per warp (14.9 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.35 outstanding cp.async warp-instr per warp (11.2 per lane... i.e. per-thread 16 B copies)
loaded, assumed 2x = 976 cyc: bytes in flight per SM = 5718 B = 11.2 warp-level cp.async (512 B each) = 357 lane-level 16 B copies
    4 warps/SM: 2.79 outstanding cp.async warp-instr per warp (89.3 per lane... i.e. per-thread 16 B copies)
    8 warps/SM: 1.40 outstanding cp.async warp-instr per warp (44.7 per lane... i.e. per-thread 16 B copies)
   12 warps/SM: 0.93 outstanding cp.async warp-instr per warp (29.8 per lane... i.e. per-thread 16 B copies)
   16 warps/SM: 0.70 outstanding cp.async warp-instr per warp (22.3 per lane... i.e. per-thread 16 B copies)

## Tiles that must be in flight per block (duty-cycle form): depth D >= latency / (tile bytes / block share)
  50% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period   1487 cyc -> D >= 0.62 (unloaded) / 1.24 (loaded)
  50% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   2975 cyc -> D >= 0.31 (unloaded) / 0.62 (loaded)
  50% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   5949 cyc -> D >= 0.15 (unloaded) / 0.31 (loaded)
  50% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period  11898 cyc -> D >= 0.08 (unloaded) / 0.15 (loaded)
  50% 2:4 padded (8 b/w val  1 blk/SM: tile period   1486 cyc -> D >= 0.62 (unloaded) / 1.24 (loaded)
  50% 2:4 padded (8 b/w val  2 blk/SM: tile period   2972 cyc -> D >= 0.31 (unloaded) / 0.62 (loaded)
  50% 2:4 padded (8 b/w val  4 blk/SM: tile period   5944 cyc -> D >= 0.16 (unloaded) / 0.31 (loaded)
  50% 2:4 padded (8 b/w val  8 blk/SM: tile period  11888 cyc -> D >= 0.08 (unloaded) / 0.16 (loaded)
  50% bitmap + int4 values ( 1 blk/SM: tile period    538 cyc -> D >= 1.71 (unloaded) / 3.43 (loaded)
  50% bitmap + int4 values ( 2 blk/SM: tile period   1076 cyc -> D >= 0.86 (unloaded) / 1.71 (loaded)
  50% bitmap + int4 values ( 4 blk/SM: tile period   2152 cyc -> D >= 0.43 (unloaded) / 0.86 (loaded)
  50% bitmap + int4 values ( 8 blk/SM: tile period   4303 cyc -> D >= 0.21 (unloaded) / 0.43 (loaded)
  70% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    959 cyc -> D >= 0.96 (unloaded) / 1.92 (loaded)
  70% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period   1918 cyc -> D >= 0.48 (unloaded) / 0.96 (loaded)
  70% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   3836 cyc -> D >= 0.24 (unloaded) / 0.48 (loaded)
  70% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   7671 cyc -> D >= 0.12 (unloaded) / 0.24 (loaded)
  70% 2:4 padded (8 b/w val  1 blk/SM: tile period   1486 cyc -> D >= 0.62 (unloaded) / 1.24 (loaded)
  70% 2:4 padded (8 b/w val  2 blk/SM: tile period   2972 cyc -> D >= 0.31 (unloaded) / 0.62 (loaded)
  70% 2:4 padded (8 b/w val  4 blk/SM: tile period   5944 cyc -> D >= 0.16 (unloaded) / 0.31 (loaded)
  70% 2:4 padded (8 b/w val  8 blk/SM: tile period  11888 cyc -> D >= 0.08 (unloaded) / 0.16 (loaded)
  70% bitmap + int4 values ( 1 blk/SM: tile period    406 cyc -> D >= 2.27 (unloaded) / 4.54 (loaded)
  70% bitmap + int4 values ( 2 blk/SM: tile period    812 cyc -> D >= 1.14 (unloaded) / 2.27 (loaded)
  70% bitmap + int4 values ( 4 blk/SM: tile period   1623 cyc -> D >= 0.57 (unloaded) / 1.14 (loaded)
  70% bitmap + int4 values ( 8 blk/SM: tile period   3246 cyc -> D >= 0.28 (unloaded) / 0.57 (loaded)
  90% bitmap (1 b/w + 16 b/n 1 blk/SM: tile period    431 cyc -> D >= 2.14 (unloaded) / 4.28 (loaded)
  90% bitmap (1 b/w + 16 b/n 2 blk/SM: tile period    861 cyc -> D >= 1.07 (unloaded) / 2.14 (loaded)
  90% bitmap (1 b/w + 16 b/n 4 blk/SM: tile period   1722 cyc -> D >= 0.54 (unloaded) / 1.07 (loaded)
  90% bitmap (1 b/w + 16 b/n 8 blk/SM: tile period   3445 cyc -> D >= 0.27 (unloaded) / 0.54 (loaded)
  90% 2:4 padded (8 b/w val  1 blk/SM: tile period   1486 cyc -> D >= 0.62 (unloaded) / 1.24 (loaded)
  90% 2:4 padded (8 b/w val  2 blk/SM: tile period   2972 cyc -> D >= 0.31 (unloaded) / 0.62 (loaded)
  90% 2:4 padded (8 b/w val  4 blk/SM: tile period   5944 cyc -> D >= 0.16 (unloaded) / 0.31 (loaded)
  90% 2:4 padded (8 b/w val  8 blk/SM: tile period  11888 cyc -> D >= 0.08 (unloaded) / 0.16 (loaded)
  90% bitmap + int4 values ( 1 blk/SM: tile period    274 cyc -> D >= 3.37 (unloaded) / 6.74 (loaded)
  90% bitmap + int4 values ( 2 blk/SM: tile period    547 cyc -> D >= 1.68 (unloaded) / 3.37 (loaded)
  90% bitmap + int4 values ( 4 blk/SM: tile period   1095 cyc -> D >= 0.84 (unloaded) / 1.68 (loaded)
  90% bitmap + int4 values ( 8 blk/SM: tile period   2190 cyc -> D >= 0.42 (unloaded) / 0.84 (loaded)

## HMMA count per 64x64 tile vs the HMMA budget (dense expansion, m16n8k16): 16 x ceil(N/8)
  N= 1: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 371.6; 70% bitmap budget 239.6; 90% bitmap budget 107.6
  N= 8: 16 HMMA (dense expand), 8 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 371.6; 70% bitmap budget 239.6; 90% bitmap budget 107.6
  N=16: 32 HMMA (dense expand), 16 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 371.6; 70% bitmap budget 239.6; 90% bitmap budget 107.6
  N=32: 64 HMMA (dense expand), 32 HMMA.SP (mma.sp, k32 per op) ; 50% bitmap budget 371.6; 70% bitmap budget 239.6; 90% bitmap budget 107.6
