// Our Flash-LLM-style kernels from ../../../flash_llm (included, not copied): the same 64x64-tile,
// split-K tensor-core pipeline with three ways of getting a weight tile into shared memory.
//   dense_gemm        all weights, zeros included (16 bits/weight)
//   tiledcsl          Flash-LLM Tiled-CSL: 32-bit (value, location) words per nonzero
//   tiledcsl_reorder  same, words bank-reordered ahead of time (Flash-LLM Sec. 4.3.3)
//   bitmap            1 bit/weight mask + packed fp16 nonzeros
// Grid: (M/64, splits) with splits chosen for BLOCKS_PER_SM (env, default 4) blocks per SM.
#include "../../plugin.h"
#include "kernels.cuh"  // -I$(FLASH_LLM) in the Makefile

namespace {
struct Plan { int splits, ktps; };
Plan make_plan(int M, int K) {
    static int sms = [] { int d, n; CUDA_CHECK(cudaGetDevice(&d)); CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }();
    static const int bps = getenv("BLOCKS_PER_SM") ? atoi(getenv("BLOCKS_PER_SM")) : 4;
    const int mt = M / M_TB, kt = K / K_TB;
    int splits = std::max(1, std::min(kt, (bps * sms + mt - 1) / mt));
    const int ktps = (kt + splits - 1) / splits;
    return {(kt + ktps - 1) / ktps, ktps};
}
dim3 grid_of(int M, const Plan& p) { return dim3(M / M_TB, p.splits, 1); }

struct Base : Kernel {
    int M = 0, K = 0;
    bool zero_y() const override { return true; }  // split-K atomics
    bool supports(int N) const override { return N <= 32 && M % M_TB == 0 && K % K_TB == 0; }
};

// ---- dense
struct Dense : Base {
    const char* name() const override { return "flashllm_dense"; }
    Packed pack(const half* W, const uint8_t*, int M_, int K_) override {
        M = M_; K = K_;
        Packed p;
        p.bytes = (size_t)M * K * 2;
        dev_upload(W, (size_t)M * K, p);
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const Plan pl = make_plan(M, K);
        const half* W = (const half*)p.dev[0];
        float* y = (float*)Y;
        if (N <= 8) dense_gemm<1><<<grid_of(M, pl), THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
        else if (N <= 16) dense_gemm<2><<<grid_of(M, pl), THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
        else dense_gemm<4><<<grid_of(M, pl), THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
    }
};
REGISTER_KERNEL(Dense)

// ---- Tiled-CSL (plain and bank-reordered)
template <bool REORDER>
struct CSL : Base {
    const char* name() const override { return REORDER ? "flashllm_tiledcsl_reorder" : "flashllm_tiledcsl"; }
    Packed pack(const half* W, const uint8_t*, int M_, int K_) override {
        M = M_; K = K_;
        TiledCSL f = encode_tiled_csl(reinterpret_cast<const uint16_t*>(W), M, K, REORDER);
        Packed p;
        p.bytes = f.bytes();
        dev_upload(f.nz, p);        // dev[0]
        dev_upload(f.tile_off, p);  // dev[1]
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const Plan pl = make_plan(M, K);
        const uint32_t *nz = (const uint32_t*)p.dev[0], *off = (const uint32_t*)p.dev[1];
        float* y = (float*)Y;
        if (N <= 8) tiledcsl_spmm<1><<<grid_of(M, pl), THREADS, 0, s>>>(nz, off, X, y, M, K, N, pl.ktps);
        else if (N <= 16) tiledcsl_spmm<2><<<grid_of(M, pl), THREADS, 0, s>>>(nz, off, X, y, M, K, N, pl.ktps);
        else tiledcsl_spmm<4><<<grid_of(M, pl), THREADS, 0, s>>>(nz, off, X, y, M, K, N, pl.ktps);
    }
};
using CSLPlain = CSL<false>;
using CSLReorder = CSL<true>;
REGISTER_KERNEL(CSLPlain)
REGISTER_KERNEL(CSLReorder)

// ---- bitmap
struct Bitmap : Base {
    const char* name() const override { return "flashllm_bitmap"; }
    Packed pack(const half* W, const uint8_t*, int M_, int K_) override {
        M = M_; K = K_;
        BitmapFmt f = encode_bitmap(reinterpret_cast<const uint16_t*>(W), M, K);
        Packed p;
        p.bytes = f.bytes();
        dev_upload(f.bits, p);     // dev[0]
        dev_upload(f.val_off, p);  // dev[1]
        dev_upload(f.vals, p);     // dev[2]
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const Plan pl = make_plan(M, K);
        const uint32_t *bits = (const uint32_t*)p.dev[0], *off = (const uint32_t*)p.dev[1];
        const half* vals = (const half*)p.dev[2];
        float* y = (float*)Y;
        if (N <= 8) bitmap_spmm<1><<<grid_of(M, pl), THREADS, 0, s>>>(bits, off, vals, X, y, M, K, N, pl.ktps);
        else if (N <= 16) bitmap_spmm<2><<<grid_of(M, pl), THREADS, 0, s>>>(bits, off, vals, X, y, M, K, N, pl.ktps);
        else bitmap_spmm<4><<<grid_of(M, pl), THREADS, 0, s>>>(bits, off, vals, X, y, M, K, N, pl.ktps);
    }
};
REGISTER_KERNEL(Bitmap)
}  // namespace
