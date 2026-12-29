// K0 "2:4 done right": the standard 2:4 format (packed fp16 values, 8 b/w + 2-bit metadata, 1 b/w = 9 b/w)
// on mma.sp.m16n8k32 with a many-block split-K grid (M/64 x splits ~ BLOCKS_PER_SM x SMs), cp.async
// multi-stage staging, values and metadata pre-arranged on the host in mma.sp fragment order so a lane's
// tile data is one LDS.128 per k32 step + one LDS.32 per tile. A fair 2:4 baseline (cuSPARSELt launches 32
// CTAs on these shapes) and the validation of the lane mapping used by K2. Accepts any mask with <= 2
// nonzeros per aligned group of 4 along k (under-full groups are zero-padded like cuSPARSELt's prune).
//
// Tile (64 rows x 64 k) layout in memory, 4608 B, tiles of a row-slab consecutive in k:
//   [0, 4096)    values: for s (k32 step) in 0..1, warp w, lane l, reg r: 2 fp16 = 16 B per (s, w, l)
//   [4096, 4608) metadata: for warp w, lane l = 4g + t: the 32-bit word of step t >> 1, half t & 1
//                (so step 0 uses sparsity selector 0 = lanes t 0,1 and step 1 uses selector 1 = lanes 2,3)
#include "../_common/sp_common.cuh"

namespace {
using namespace spc;
constexpr int TILE_BYTES = 4608, VAL_BYTES = 4096, CHUNKS = TILE_BYTES / 16;  // 288

template <int NFRAG, int STAGES>
__global__ void __launch_bounds__(THREADS) k0_sp24(const uint8_t* __restrict__ Wp, const half* __restrict__ X,
                                                   float* __restrict__ Y, int M, int K, int N, int ktps) {
    constexpr int N_TB = NFRAG * 8;
    __shared__ __align__(128) uint8_t As[STAGES][TILE_BYTES];
    __shared__ __align__(128) half Bs[STAGES][N_TB * K_TILE];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * M_TILE;
    const int kt0 = blockIdx.y * ktps, kt1 = min(kt0 + ktps, K / K_TILE);
    if (kt0 >= kt1) return;
    const uint8_t* Wt = Wp + (size_t)blockIdx.x * (K / K_TILE) * TILE_BYTES;

    auto load_tile = [&](int stage, int kt) {
        const uint8_t* src = Wt + (size_t)kt * TILE_BYTES;
#pragma unroll
        for (int i = 0; i < (CHUNKS + THREADS - 1) / THREADS; ++i) {
            const int c = tid + i * THREADS;
            if (c < CHUNKS) cp_async16(As[stage] + c * 16, src + c * 16);
        }
        load_x_tile<N_TB>(Bs[stage], X, K, kt, tid);
    };

    float acc[NFRAG][4] = {};
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (kt0 + i < kt1) load_tile(i, kt0 + i);
        cp_async_commit();
    }
    for (int kt = kt0; kt < kt1; ++kt) {
        cp_async_wait<STAGES - 2>();  // tile kt has landed (for this thread's copies)
        __syncthreads();              // ... for everyone's; and nobody still reads the stage we refill below
        {
            const int nk = kt + STAGES - 1;
            if (nk < kt1) load_tile((nk - kt0) % STAGES, nk);
            cp_async_commit();
        }
        const int stage = (kt - kt0) % STAGES;
        const uint8_t* A = As[stage];
        const uint32_t e = *reinterpret_cast<const uint32_t*>(A + VAL_BYTES + (warp * 32 + lane) * 4);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a[4];
            const uint4 v = *reinterpret_cast<const uint4*>(A + ((s * 4 + warp) * 32 + lane) * 16);
            a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
#pragma unroll
            for (int f = 0; f < NFRAG; ++f) {
                uint32_t b[4];
                load_b_frag(b, Bs[stage], f, s, lane);
                if (s == 0) mma_sp_16832<0>(acc[f], a, b, e); else mma_sp_16832<1>(acc[f], a, b, e);
            }
        }
    }
    store_acc<NFRAG>(Y, acc, M, N, m0, warp, lane);
}

struct K0 : Kernel {
    int M = 0, K = 0;  // of the last pack(); launch() reads the shape from the Packed's State
    struct State { int M, K; };
    const char* name() const override { return "k0_sp24"; }
    bool zero_y() const override { return true; }
    bool supports(int N) const override { return N <= 32; }
    bool supports_mask(const uint8_t* mask, int M_, int K_) const override {
        if (M_ % M_TILE || K_ % K_TILE) return false;
        for (size_t g = 0; g < (size_t)M_ * K_; g += 4)
            if (mask[g] + mask[g + 1] + mask[g + 2] + mask[g + 3] > 2) return false;
        return true;
    }
    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        M = M_; K = K_;
        const int mts = M / M_TILE, kts = K / K_TILE;
        const uint16_t* Wh = reinterpret_cast<const uint16_t*>(W);
        std::vector<uint8_t> buf((size_t)mts * kts * TILE_BYTES);
        for (int mt = 0; mt < mts; ++mt)
            for (int kt = 0; kt < kts; ++kt) {
                uint8_t* tile = buf.data() + ((size_t)mt * kts + kt) * TILE_BYTES;
                uint32_t* vals = reinterpret_cast<uint32_t*>(tile);
                uint32_t* meta = reinterpret_cast<uint32_t*>(tile + VAL_BYTES);
                for (int w = 0; w < 4; ++w)
                    for (int l = 0; l < 32; ++l) {
                        const int g = l >> 2, t = l & 3;
                        for (int s = 0; s < 2; ++s)
                            for (int r = 0; r < 4; ++r) {
                                const int row = mt * M_TILE + w * 16 + g + (r & 1) * 8;
                                const int col = kt * K_TILE + s * 32 + (r >> 1) * 16 + 4 * t;  // group start
                                const size_t base = (size_t)row * K + col;
                                uint16_t v[2] = {0, 0}; int n = 0;
                                for (int i = 0; i < 4; ++i) if (mask[base + i]) v[n++] = Wh[base + i];
                                vals[((s * 4 + w) * 32 + l) * 4 + r] = v[0] | (uint32_t)v[1] << 16;  // slot 0 low
                            }
                        // metadata word of this lane: step s = t >> 1, half h = t & 1
                        const int s = t >> 1, h = t & 1;
                        uint32_t mw = 0;
                        for (int j = 0; j < 4; ++j)
                            for (int rr = 0; rr < 2; ++rr) {
                                const int row = mt * M_TILE + w * 16 + g + rr * 8;
                                const int col = kt * K_TILE + s * 32 + h * 16 + 4 * j;
                                int code = 0;
                                for (int i = 0; i < 4; ++i) if (mask[(size_t)row * K + col + i]) code |= 1 << i;
                                mw |= (uint32_t)meta_nibble_of_code(code) << (rr * 16 + 4 * j);
                            }
                        meta[w * 32 + l] = mw;
                    }
            }
        Packed p;
        p.bytes = buf.size();
        dev_upload(buf, p);
        p.state = new State{M, K};
        return p;
    }
    void release(Packed& p) override { delete (State*)p.state; p.state = nullptr; }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const State* st = (const State*)p.state;
        const int M = st->M, K = st->K;
        const Plan pl = make_plan(M, K);
        const dim3 grid(M / M_TILE, pl.splits);
        const uint8_t* W = (const uint8_t*)p.dev[0];
        float* y = (float*)Y;
        if (N <= 8) k0_sp24<1, 3><<<grid, THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
        else if (N <= 16) k0_sp24<2, 3><<<grid, THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
        else k0_sp24<4, 3><<<grid, THREADS, 0, s>>>(W, X, y, M, K, N, pl.ktps);
    }
};
REGISTER_KERNEL(K0)
}  // namespace
