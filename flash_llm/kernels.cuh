#pragma once
// Three skinny-GEMM kernels for decode: Y[n][m] = sum_k W[m][k] * X[n][k]
//   W: weights [M x K] (out x in), X: N tokens' activations [N x K], Y: [N x M] fp32.
//
// All three share the same thread-block tile (64 rows of W x up to 32 tokens), the same double-buffered
// k-loop, and the same tensor-core math (ldmatrix + mma.sync m16n8k16). They differ ONLY in how a
// 64 x 64 weight tile gets from DRAM into shared memory:
//   dense_gemm    reads all 4096 fp16 weights of the tile, zeros included (cp.async, 8 KB per tile)
//   tiledcsl_spmm Flash-LLM: reads only (value, location) words, scatters them into a zeroed tile
//   bitmap_spmm   reads a 512 B bitmask + packed nonzero values, expands them into the tile
// After that step the tensor cores see an ordinary dense tile: "load as sparse, compute as dense".
//
// Split-K: blockIdx.y picks a slice of the k-tiles so small layers still launch enough blocks to keep
// all SMs reading memory; partial sums are combined with atomicAdd, so Y must be zeroed first.
#include <cuda_fp16.h>
#include <stdint.h>

#include "formats.h"

constexpr int THREADS = 128;                    // 4 warps; warp w owns rows 16w..16w+15 of the tile
constexpr int REG = M_TB * K_TB / THREADS;      // 32: max nonzeros one thread holds for one tile

// ---------------------------------------------------------------------------------------------
// PTX wrappers
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Copy 16 B global -> shared in the background (Ampere+); the thread does not wait for it.
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

// Load four 8x8 fp16 matrices from shared memory into the register layout mma.sync expects.
// Lane l supplies the address of row (l % 8) of matrix (l / 8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_addr(p)));
}
// One warp-wide tensor-core op: C[16x8] += A[16x16] * B[16x8], fp16 inputs, fp32 accumulate.
__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------------------------
// Pieces shared by all three kernels
// ---------------------------------------------------------------------------------------------
// This block's slice of k-tiles [kt0, kt1). Returns false if the slice is empty.
__device__ __forceinline__ bool k_range(int K, int ktiles_per_split, int& kt0, int& kt1) {
    kt0 = blockIdx.y * ktiles_per_split;
    kt1 = min(kt0 + ktiles_per_split, K / K_TB);
    return kt0 < kt1;
}

// ld_dense: the activations are dense, so they always go straight to shared memory.
// N_TB token rows x 64 halves = N_TB * 8 chunks of 16 B.
template <int N_TB>
__device__ __forceinline__ void load_x_tile(half* Bs, const half* X, int K, int kt, int tid) {
#pragma unroll
    for (int i = 0; i < (N_TB * 8 + THREADS - 1) / THREADS; ++i) {
        const int c = tid + i * THREADS;
        if (c < N_TB * 8) {
            const int n = c >> 3, ch = c & 7;
            cp_async16(Bs + swz(n, ch * 8), X + (size_t)n * K + kt * K_TB + ch * 8);
        }
    }
}

// smem2tc: multiply one 64 x 64 weight tile by the 64 x N_TB activation tile on tensor cores.
// Each warp does its 16 rows: 4 k-steps of 16, NFRAG mma ops (8 tokens each) per k-step.
template <int NFRAG>
__device__ __forceinline__ void compute_tile(const half* As, const half* Bs, float (&acc)[NFRAG][4], int warp,
                                             int lane) {
#pragma unroll
    for (int ks = 0; ks < K_TB / 16; ++ks) {
        uint32_t a[4];
        // matrices 0..3 = (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15)
        ldmatrix_x4(a, As + swz(warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ks * 16 + (lane >> 4) * 8));
#pragma unroll
        for (int f = 0; f < NFRAG; ++f) {
            uint32_t b[2];
            // X is stored token-major (k contiguous), which is exactly mma's "col" B operand
            ldmatrix_x2(b, Bs + swz(f * 8 + (lane & 7), ks * 16 + ((lane >> 3) & 1) * 8));
            mma_16816(acc[f], a, b);
        }
    }
}

// Accumulator layout of m16n8k16: c0,c1 -> row lane/4, cols 2*(lane%4)+{0,1}; c2,c3 -> row lane/4 + 8.
template <int NFRAG>
__device__ __forceinline__ void store_acc(float* Y, const float (&acc)[NFRAG][4], int M, int N, int m0, int n0,
                                          int warp, int lane) {
#pragma unroll
    for (int f = 0; f < NFRAG; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + warp * 16 + (lane >> 2) + (i >> 1) * 8;
            const int n = n0 + f * 8 + (lane & 3) * 2 + (i & 1);
            if (n < N) atomicAdd(Y + (size_t)n * M + m, acc[f][i]);  // split-K partial sum
        }
}

// Does nothing: launched with the same grids as the real kernels, it measures the fixed cost of
// starting and draining 48 kernels, which no weight format can remove.
__global__ void empty_kernel() {}

// ---------------------------------------------------------------------------------------------
// 1) Dense baseline: same pipeline, but every weight (zeros included) is read from DRAM.
// ---------------------------------------------------------------------------------------------
template <int NFRAG>
__global__ void __launch_bounds__(THREADS)
    dense_gemm(const half* __restrict__ W, const half* __restrict__ X, float* __restrict__ Y, int M, int K, int N,
               int ktiles_per_split) {
    constexpr int N_TB = NFRAG * 8;
    __shared__ __align__(128) half As[2][M_TB * K_TB];
    __shared__ __align__(128) half Bs[2][N_TB * K_TB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * M_TB, n0 = blockIdx.z * N_TB;
    int kt0, kt1;
    if (!k_range(K, ktiles_per_split, kt0, kt1)) return;
    X += (size_t)n0 * K;
    const half* Wb = W + (size_t)m0 * K;

    auto load_w_tile = [&](half* dst, int kt) {  // 64 rows x 8 chunks of 16 B = 4 cp.async per thread
#pragma unroll
        for (int i = 0; i < M_TB * 8 / THREADS; ++i) {
            const int c = tid + i * THREADS, r = c >> 3, ch = c & 7;
            cp_async16(dst + swz(r, ch * 8), Wb + (size_t)r * K + kt * K_TB + ch * 8);
        }
    };

    float acc[NFRAG][4] = {};
    load_w_tile(As[0], kt0);
    load_x_tile<N_TB>(Bs[0], X, K, kt0, tid);
    cp_async_commit();
    for (int kt = kt0; kt < kt1; ++kt) {
        const int buf = (kt - kt0) & 1;
        if (kt + 1 < kt1) {  // prefetch the next tile into the other buffer while this one is multiplied
            load_w_tile(As[buf ^ 1], kt + 1);
            load_x_tile<N_TB>(Bs[buf ^ 1], X, K, kt + 1, tid);
        }
        cp_async_commit();
        cp_async_wait<1>();  // everything except the prefetch just issued has landed
        __syncthreads();
        compute_tile<NFRAG>(As[buf], Bs[buf], acc, warp, lane);
        __syncthreads();  // nobody still reads As[buf] when the next iteration overwrites it
    }
    store_acc<NFRAG>(Y, acc, M, N, m0, n0, warp, lane);
}

// ---------------------------------------------------------------------------------------------
// 2) Flash-LLM Tiled-CSL SpMM (Alg. 1). Per k-iteration, overlapped with the MMAs of the current tile:
//      rst_smem  zero the next tile's shared-memory buffer
//      gmem2reg  load that tile's (value, location) words into registers (loads stay in flight)
//      ld_dense  cp.async the next activation tile
//    and after the MMAs:
//      extract   tile[location] = value, from registers into shared memory
// The tile offsets are prefetched one tile ahead so the word loads never wait on an offset load.
// ---------------------------------------------------------------------------------------------
template <int NFRAG>
__global__ void __launch_bounds__(THREADS)
    tiledcsl_spmm(const uint32_t* __restrict__ nz, const uint32_t* __restrict__ tile_off,
                  const half* __restrict__ X, float* __restrict__ Y, int M, int K, int N, int ktiles_per_split) {
    constexpr int N_TB = NFRAG * 8;
    __shared__ __align__(128) half As[2][M_TB * K_TB];
    __shared__ __align__(128) half Bs[2][N_TB * K_TB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * M_TB, n0 = blockIdx.z * N_TB;
    int kt0, kt1;
    if (!k_range(K, ktiles_per_split, kt0, kt1)) return;
    X += (size_t)n0 * K;
    const uint32_t* offs = tile_off + (size_t)blockIdx.x * (K / K_TB);  // offs[kt] .. offs[kt+1] = tile kt

    // Registers are not addressable, so reg[] only stays in registers if every index is a compile-time
    // constant: hence the fully unrolled loops over REG with a runtime predicate instead of a runtime bound.
    uint32_t reg[REG];
    auto zero_tile = [&](half* dst) {
#pragma unroll
        for (int i = 0; i < M_TB * K_TB / 8 / THREADS; ++i)
            reinterpret_cast<uint4*>(dst)[tid + i * THREADS] = make_uint4(0, 0, 0, 0);
    };
    auto gmem2reg = [&](uint32_t start, int nnz) {  // thread t loads words t, t+128, ... (coalesced)
#pragma unroll
        for (int i = 0; i < REG; ++i)
            if (tid + i * THREADS < nnz) reg[i] = __ldcs(nz + start + tid + i * THREADS);
    };
    auto extract = [&](half* dst, int nnz) {
#pragma unroll
        for (int i = 0; i < REG; ++i)
            if (tid + i * THREADS < nnz) dst[reg[i] & 0xFFFF] = __ushort_as_half((unsigned short)(reg[i] >> 16));
    };

    float acc[NFRAG][4] = {};
    // Prologue: tile kt0 -> buffer 0
    uint32_t s = offs[kt0], e = offs[kt0 + 1];
    zero_tile(As[0]);
    gmem2reg(s, e - s);
    load_x_tile<N_TB>(Bs[0], X, K, kt0, tid);
    cp_async_commit();
    uint32_t ns = e, ne = (kt0 + 1 < kt1) ? offs[kt0 + 2] : e;  // offsets of the next tile
    __syncthreads();                                           // all zero-fills done before any scatter
    extract(As[0], e - s);
    cp_async_wait_all();
    __syncthreads();

    for (int kt = kt0; kt < kt1; ++kt) {
        const int buf = (kt - kt0) & 1;
        const bool has_next = kt + 1 < kt1;
        int nnz_next = 0;
        if (has_next) {
            zero_tile(As[buf ^ 1]);                             // rst_smem
            nnz_next = ne - ns;
            gmem2reg(ns, nnz_next);                             // gmem2reg
            load_x_tile<N_TB>(Bs[buf ^ 1], X, K, kt + 1, tid);  // ld_dense
            cp_async_commit();
            ns = ne;
            ne = (kt + 2 < kt1) ? offs[kt + 3] : ne;  // prefetch offsets for the tile after next
        }
        compute_tile<NFRAG>(As[buf], Bs[buf], acc, warp, lane);  // smem2tc (loads above are still in flight)
        if (has_next) {
            __syncthreads();                // every thread finished zeroing As[buf^1]
            extract(As[buf ^ 1], nnz_next);  // extract (this is where the gmem2reg loads are consumed)
            cp_async_wait_all();
        }
        __syncthreads();
    }
    store_acc<NFRAG>(Y, acc, M, N, m0, n0, warp, lane);
}

// ---------------------------------------------------------------------------------------------
// 3) Bitmap SpMM. Thread t owns mask word t (row t/2, 32 columns). To know where its values start in
//    the packed array it needs the number of nonzeros owned by threads 0..t-1: an exclusive prefix sum
//    of popcounts across the block. It then writes its 32 columns (values and zeros) as four 16 B
//    stores, so no separate zero-fill is needed.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ int block_exclusive_scan(int v, int* wsum, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    int base = 0;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) base += (w < warp) ? wsum[w] : 0;
    return base + x - v;
}

template <int NFRAG>
__global__ void __launch_bounds__(THREADS)
    bitmap_spmm(const uint32_t* __restrict__ bits, const uint32_t* __restrict__ val_off,
                const half* __restrict__ vals, const half* __restrict__ X, float* __restrict__ Y, int M, int K,
                int N, int ktiles_per_split) {
    constexpr int N_TB = NFRAG * 8;
    __shared__ __align__(128) half As[2][M_TB * K_TB];
    __shared__ __align__(128) half Bs[2][N_TB * K_TB];
    __shared__ __align__(128) half Vs[2][M_TB * K_TB];  // staging for a tile's packed values
    __shared__ int wsum[THREADS / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * M_TB, n0 = blockIdx.z * N_TB;
    int kt0, kt1;
    if (!k_range(K, ktiles_per_split, kt0, kt1)) return;
    X += (size_t)n0 * K;
    const size_t tile0 = (size_t)blockIdx.x * (K / K_TB);

    auto load_vals = [&](half* dst, uint32_t start, uint32_t end) {  // padded to 16 B, so whole chunks
        for (int c = tid; c < (int)(end - start) / 8; c += THREADS) cp_async16(dst + c * 8, vals + start + c * 8);
    };
    auto expand = [&](half* dst, const half* src, uint32_t word) {
        const int pos = block_exclusive_scan(__popc(word), wsum, tid);
        const int r = tid >> 1, c0 = (tid & 1) * 32;
        const uint16_t* v = reinterpret_cast<const uint16_t*>(src) + pos;
        // Value of column b sits at v[popc(bits below b)], so all 32 lookups are independent
        // (no running pointer that serializes them).
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = q * 8 + j * 2;
                const uint32_t lo = ((word >> b) & 1u) ? v[__popc(word & ((1u << b) - 1))] : 0u;
                const uint32_t hi = ((word >> (b + 1)) & 1u) ? v[__popc(word & ((2u << b) - 1))] : 0u;
                p[j] = lo | (hi << 16);
            }
            *reinterpret_cast<uint4*>(dst + swz(r, c0 + q * 8)) = make_uint4(p[0], p[1], p[2], p[3]);
        }
    };

    float acc[NFRAG][4] = {};
    uint32_t word = __ldcs(bits + (tile0 + kt0) * 128 + tid);
    load_vals(Vs[0], val_off[tile0 + kt0], val_off[tile0 + kt0 + 1]);
    load_x_tile<N_TB>(Bs[0], X, K, kt0, tid);
    cp_async_commit();
    uint32_t vs = val_off[tile0 + kt0 + 1], ve = (kt0 + 1 < kt1) ? val_off[tile0 + kt0 + 2] : vs;
    cp_async_wait_all();
    __syncthreads();
    expand(As[0], Vs[0], word);
    __syncthreads();

    for (int kt = kt0; kt < kt1; ++kt) {
        const int buf = (kt - kt0) & 1;
        const bool has_next = kt + 1 < kt1;
        uint32_t next_word = 0;
        if (has_next) {
            next_word = __ldcs(bits + (tile0 + kt + 1) * 128 + tid);
            load_vals(Vs[buf ^ 1], vs, ve);
            load_x_tile<N_TB>(Bs[buf ^ 1], X, K, kt + 1, tid);
            cp_async_commit();
            vs = ve;
            ve = (kt + 2 < kt1) ? val_off[tile0 + kt + 3] : ve;
        }
        compute_tile<NFRAG>(As[buf], Bs[buf], acc, warp, lane);
        if (has_next) {
            cp_async_wait_all();
            __syncthreads();  // packed values of the next tile visible to every thread
            expand(As[buf ^ 1], Vs[buf ^ 1], next_word);
        }
        __syncthreads();
    }
    store_acc<NFRAG>(Y, acc, M, N, m0, n0, warp, lane);
}
