#pragma once
// Shared pieces of the K0 (2:4) and K2 (compressed <= 2-of-4) mma.sp kernels: PTX wrappers for
// cp.async / ldmatrix / mma.sp.m16n8k32, the split-K plan, and the x-tile loader. Written from scratch;
// the pipeline structure follows our own flash_llm/kernels.cuh dense_gemm.
//
// mma.sp.m16n8k32 (fp16 in, fp32 acc) lane mapping, read off PTX ISA figures 123-125 (lane = 4g + t):
//   A regs: a[0] = row g, cols 4t..4t+3 (2 stored values); a[1] = row g+8, same cols;
//           a[2] = row g, cols 16+4t..; a[3] = row g+8, cols 16+4t..
//   B regs: b[0] = k 2t,2t+1 of token g; b[1] = k 8+2t..; b[2] = k 16+2t..; b[3] = k 24+2t..
//           (= two m16n8k16 B fragments back to back: ldmatrix.x4 of the token-major x tile)
//   metadata (selector i in {0,1}): lane 4g+2i+h holds, for cols 16h..16h+15, row g in bits 15..0 and
//           row g+8 in bits 31..16; nibble j = group 4h+j = (slot0 index | slot1 index << 2).
// NOTE: harness/Makefile tracks only headers inside each plugin directory; after editing this file run
// `touch kernels/K0_sp24/plugin.cu kernels/K2_comp24/plugin.cu` (or make clean) so both plugins rebuild.
#include <cuda_fp16.h>
#include <stdint.h>

#include "../../harness/plugin.h"

namespace spc {
constexpr int M_TILE = 64, K_TILE = 64, THREADS = 128;  // 4 warps, warp w owns rows 16w..16w+15

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
// C[16x8] += A[16x32, 2:4 compressed] * B[32x8]; SEL = sparsity selector (which lane pair holds e).
template <int SEL>
__device__ __forceinline__ void mma_sp_16832(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[4],
                                             uint32_t e) {
    asm volatile(
        "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, "
        "{%0,%1,%2,%3}, %12, %13;\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e), "n"(SEL));
}

// x tile in shared memory: N_TB tokens x 64 k, 16 B chunk c of token n at chunk position c ^ (n & 7)
// (so ldmatrix's 8 rows hit 8 different bank groups).
__host__ __device__ __forceinline__ int xswz(int n, int c) { return n * 64 + ((c ^ (n & 7)) << 3); }
template <int N_TB>
__device__ __forceinline__ void load_x_tile(half* Bs, const half* X, int K, int kt, int tid) {
#pragma unroll
    for (int i = 0; i < (N_TB * 8 + THREADS - 1) / THREADS; ++i) {
        const int c = tid + i * THREADS;
        if (c < N_TB * 8) {
            const int n = c >> 3, ch = c & 7;
            cp_async16(Bs + xswz(n, ch), X + (size_t)n * K + kt * K_TILE + ch * 8);
        }
    }
}
// B fragment of k32 step s (0/1) for tokens f*8..f*8+7: lane l gives the address of token (l & 7),
// chunk 4s + (l >> 3).
__device__ __forceinline__ void load_b_frag(uint32_t (&b)[4], const half* Bs, int f, int s, int lane) {
    ldmatrix_x4(b, Bs + xswz(f * 8 + (lane & 7), 4 * s + (lane >> 3)));
}
// m16n8 accumulator: c0,c1 -> row g, cols 2t, 2t+1; c2,c3 -> row g+8.
template <int NFRAG>
__device__ __forceinline__ void store_acc(float* Y, const float (&acc)[NFRAG][4], int M, int N, int m0, int warp,
                                          int lane) {
#pragma unroll
    for (int f = 0; f < NFRAG; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + warp * 16 + (lane >> 2) + (i >> 1) * 8;
            const int n = f * 8 + (lane & 3) * 2 + (i & 1);
            if (n < N) atomicAdd(Y + (size_t)n * M + m, acc[f][i]);
        }
}

// Same, but staged through shared memory so each warp-level atomic covers 64 contiguous m (2 x 128 B
// lines) instead of 4 x 32 B: 4x fewer L2 atomic transactions. `sm` must hold N_TB x 65 floats; all 4
// warps take part (two __syncthreads).
template <int NFRAG>
__device__ __forceinline__ void store_acc_coalesced(float* Y, const float (&acc)[NFRAG][4], float* sm, int M, int N,
                                                    int m0, int warp, int lane, int tid) {
    constexpr int N_TB = NFRAG * 8, LD = 65;  // padded row: lanes of a quad (n = 2t..) land on different banks
    __syncthreads();  // the pipeline buffers are free
#pragma unroll
    for (int f = 0; f < NFRAG; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = warp * 16 + (lane >> 2) + (i >> 1) * 8, n = f * 8 + (lane & 3) * 2 + (i & 1);
            sm[n * LD + m] = acc[f][i];
        }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N_TB * 64 / THREADS; ++j) {
        const int idx = tid + j * THREADS, n = idx >> 6, m = idx & 63;
        if (n < N) atomicAdd(Y + (size_t)n * M + m0 + m, sm[n * LD + m]);
    }
}

// Split-K plan: enough k-slices that grid = (M/64) x splits ~ blocks_per_sm x SMs (env BLOCKS_PER_SM).
struct Plan { int splits, ktps; };
inline Plan make_plan(int M, int K, int default_bps = 4) {
    static int sms = [] { int d, n; CUDA_CHECK(cudaGetDevice(&d)); CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
    const int bps = getenv("BLOCKS_PER_SM") ? atoi(getenv("BLOCKS_PER_SM")) : default_bps;
    const int mt = M / M_TILE, kt = K / K_TILE;
    int splits = std::max(1, std::min(kt, (bps * sms + mt - 1) / mt));
    const int ktps = (kt + splits - 1) / splits;
    return {(kt + ktps - 1) / ktps, ktps};
}

// Group code (4-bit occupancy, popc <= 2) -> mma.sp metadata nibble. slot0 = lowest set bit, slot1 =
// highest set bit (2 nonzeros) or lowest ^ 1 (0 or 1 nonzero; its value is stored as 0).
inline int meta_nibble_of_code(int c) {
    int lo = 0, hi = 0, n = 0;
    for (int i = 0; i < 4; ++i) if (c >> i & 1) { if (!n) lo = i; hi = i; ++n; }
    const int j = (n == 2) ? hi : (lo ^ 1);
    return lo | (j << 2);
}
}  // namespace spc
