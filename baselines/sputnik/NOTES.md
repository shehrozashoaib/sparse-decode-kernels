# Sputnik (official) — baseline notes

Repo: https://github.com/google-research/sputnik, commit bbf5840 (2020-11-04), cloned to `sputnik/`.
Paper: Gale et al., "Sparse GPU Kernels for Deep Learning", SC'20. CSR SpMM on CUDA cores (1-D tiling, row swizzle,
vector loads); fp32 and fp16 (half2 values, short2 column indices) variants.

## What was changed in the official code (build system only)
`cmake/Dependencies.cmake`: the project links `cudart_static;cublas_static;cusparse_static;culibos;cublasLt_static`,
which the CUDA 12.4 toolkit install on this machine (anaconda base) does not ship; changed to the shared
`cudart;cublas;cusparse;cublasLt`. No source file was touched. Other build knobs are command-line only (`build.sh`):
`-DCUDA_ARCHS=89`, glog from anaconda (`-DGLOG_ROOT_DIR`, `-I.../include` because the CMakeLists never adds the found
glog include dir), `-Xcompiler -B/usr/bin` so the host compiler uses the system binutils (the anaconda `ld` cannot link
against the system glibc). cmake policy CMP0104 OLD is still accepted by cmake 3.22.

## Driver (`bench_sputnik.cu`, harness only)
Builds CSR on the host, pads rows with an odd number of nonzeros with one explicit zero (column 0) so the half2 kernels
can be used, orders rows by decreasing nnz (= the library's `SortedRowSwizzle`), uploads R replicas (>= 300 MB) and
times `sputnik::CudaSpmm` (fp16 path: `sputnik_fp16`; fp32 path: `sputnik_fp32`). Sputnik wants B row-major K x N and
writes C row-major M x N, so the activations are transposed on the host for it; results compared against the cuBLAS
reference (transposed).

## Findings
- fp16 builds and is correct for even N (N = 1 is fp32 only: the half2 kernels need N % 2 == 0).
- fp16 format is 32 bits per nonzero (9.6 bits/weight at 70%, same as Tiled-CSL) + row offsets; fp32 is 64 bits/nz.
- The fp16 variant reaches ~580-600 GB/s of its format at 4096x4096 (vs 730 for Flash-LLM and 840 for cuBLAS dense);
  it was designed for Volta/fp32 and for much larger N (its kernels are n-tiled by 32/64 columns).
- K must be < 32768 for the 16-bit column indices (all our shapes qualify).

## Files
`build.sh` (libsputnik.so for sm_89 + driver), `run.sh` (sweep -> `../results/sputnik.csv`).

## Real pruned weights
Correct on all 207 real (layer, mask) cases. Latency follows the row-nnz distribution: 5-10% faster than iid on Wanda masks (equal
nnz per row) at 70-90%, 1.2-1.5x slower on the SparseGPT-retrained masks (row-nnz CV 0.13-0.19; the longest rows set the warp time).
