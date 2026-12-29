// K2 "Comp24": weights pruned to <= 2 nonzeros per aligned group of 4 along k, stored at
// 1 + 16 (1 - s) bits/weight (a 4-bit occupancy code per group + packed fp16 nonzeros), decoded in
// registers into mma.sp.m16n8k32 operands: the metadata word is synthesised from the code stream with a
// bit-sliced boolean map, the values are fetched from a cp.async-staged stream at prefix-count offsets
// (SWAR nibble counts, no POPC on the per-group path), under-full groups are zero-filled by one PRMT.
// Design and prior art: ideas/K2_comp24.md. Variants and measurements: NOTES.md.
//
// Format (tile = 64 rows x 32*KT k, KT = 2 or 4 k32 steps; tile id = mt * (K/(32 KT)) + kt):
//   codes[(tile * 64 + row) * KT + s]  u32: nibble q = occupancy of columns 32s + 4q .. +3 (popc <= 2)
//   vals                    u16: per tile a stream, padded to 8 halves: warp 0..3 segments; a warp's
//                           segment = rows 16w+0, 16w+8, 16w+1, 16w+9, ... each in column order
//   desc[tile]              uint4 {value offset (halves), woff1 << 16 | woff0, woff3 << 16 | woff2, chunks}
#include <cstring>

#include "../_common/sp_common.cuh"

namespace {
using namespace spc;
constexpr int MAX_KTPS = 64;  // descriptors of a block's k-slice held in smem (1 KB)

// 8 group codes (nibbles of x) -> 8 metadata nibbles: slot0 = lowest set bit, slot1 = highest set bit
// if two are set, else lowest ^ 1. Verified against the scalar reference for all 11 codes.
__device__ __forceinline__ uint32_t meta_map(uint32_t x) {
    const uint32_t M = 0x11111111u;
    const uint32_t B0 = x & M, B1 = (x >> 1) & M, B2 = (x >> 2) & M, B3 = (x >> 3) & M;
    const uint32_t u = B2 | B3;
    const uint32_t lo0 = ~B0 & (B1 | (~B2 & B3)) & M;
    const uint32_t lo1 = ~B0 & ~B1 & u & M;
    const uint32_t hi0 = B3 | (B1 & ~B2);
    const uint32_t p2 = (B0 & (B1 | u)) | (B1 & u) | (B2 & B3);
    const uint32_t m2 = (hi0 ^ p2 ^ M) & M;
    return lo0 | (lo1 << 1) | (m2 << 2) | (u << 3);
}
// Two stored values of a group at byte address `addr` (positions P, P+1 of the warp's value segment),
// zero-filled past cnt by one PRMT: LDS.U16 zero-extends, so bytes 2,3 of v0 are zeros to select from.
// cnt16 = 16 * cnt picks the selector: cnt 0 -> 0x3232 (all zero), 1 -> 0x3210, 2 -> 0x5410.
__device__ __forceinline__ uint32_t fetch2(uint32_t addr, uint32_t cnt16) {
    uint32_t v0, v1, r;
    asm volatile("ld.shared.u16 %0, [%2];\n\tld.shared.u16 %1, [%2+2];" : "=r"(v0), "=r"(v1) : "r"(addr));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(v0), "r"(v1), "r"(__funnelshift_rc(0x32103232u, 0x5410u, cnt16)));
    return r;
}
// SWAR nonzero counts of the 8 group codes of a 32-bit word (nibble q = popc of nibble q, 0..2), 7 ALU ops;
// exclusive prefix (nibble q = sum of counts of nibbles < q, max 14).
__device__ __forceinline__ uint32_t nib_counts(uint32_t w) {
    const uint32_t y = w - ((w >> 1) & 0x55555555u);
    return (y & 0x33333333u) + ((y >> 2) & 0x33333333u);
}
__device__ __forceinline__ uint32_t nib_prefix(uint32_t c) { return c * 0x11111110u; }
// nonempty flags: nibble q = 1 if group q has any nonzero (5 ALU ops)
__device__ __forceinline__ uint32_t nib_flags(uint32_t w) { return (w | (w >> 1) | (w >> 2) | (w >> 3)) & 0x11111111u; }
// The two groups (t and 4 + t) of one row-step word: byte base of the row-step's values, prefix word and
// count word already shifted right by 4t (nibble 0 = group t, nibble 4 = group 4 + t).
__device__ __forceinline__ void fetch_pair(uint32_t& ra, uint32_t& rb, uint32_t base, uint32_t ps, uint32_t cs) {
    ra = fetch2(base + ((ps & 15u) << 1), (cs << 4) & 0xF0u);
    rb = fetch2(base + (((ps >> 16) & 15u) << 1), (cs >> 12) & 0xF0u);
}
// w[idx] for a runtime idx as a SEL chain (a runtime index into a register array would go to local memory)
template <int KT>
__device__ __forceinline__ uint32_t sel_idx(const uint32_t (&w)[KT], int idx) {
    uint32_t v = w[0];
#pragma unroll
    for (int s = 1; s < KT; ++s) v = (idx == s) ? w[s] : v;
    return v;
}
template <int KT>
__device__ __forceinline__ void load_codes(uint32_t (&w)[KT], const uint32_t* p) {
    if (KT == 2) { const uint2 v = *reinterpret_cast<const uint2*>(p); w[0] = v.x; w[1] = v.y; }
    else { const uint4 v = *reinterpret_cast<const uint4*>(p); w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
}
// f16-accumulate mma.sp (C/D = 2 regs of 2 halves): tensor pipe at twice the f32-accumulate rate.
template <int SEL>
__device__ __forceinline__ void mma_sp_16832_f16(uint32_t (&c)[2], const uint32_t (&a)[4], const uint32_t (&b)[4], uint32_t e) {
    asm volatile(
        "mma.sp.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7,%8,%9}, {%0,%1}, %10, %11;\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e), "n"(SEL));
}
// x tile of width KW: chunk c of token n at chunk position c ^ (n & 7)
template <int KW>
__host__ __device__ __forceinline__ int xswz_w(int n, int c) { return n * KW + ((c ^ (n & 7)) << 3); }

// DEC 0: per-group popc prefix (XU) + row totals by popc.
// DEC 1: each lane of a quad SWAR-counts KT/2 of the quad's 2*KT row-step words, the quad exchanges the
//        count words with SHFL, prefixes by IMAD, totals by POPC (XU has slack, the ALU pipe does not).
// F16ACC: accumulate the KT steps of a tile in fp16 on the tensor core, add to fp32 once per tile.
template <int NFRAG, int STAGES, int KT, int DEC, bool F16ACC>
__global__ void __launch_bounds__(THREADS) k2_comp24(const uint32_t* __restrict__ codes, const uint16_t* __restrict__ vals,
                                                     const uint4* __restrict__ desc, const half* __restrict__ X,
                                                     float* __restrict__ Y, int M, int K, int N, int ktps, int vstride) {
    constexpr int N_TB = NFRAG * 8, KW = 32 * KT;     // tile width in k
    constexpr int CODE_BYTES = 64 * KT * 4;           // 512 (KT 2) or 1024 (KT 4)
    constexpr int XCPR = KW / 8;                      // 16 B chunks per token row of the x tile
    extern __shared__ __align__(128) uint8_t smem[];
    uint4* Dsm = reinterpret_cast<uint4*>(smem);
    uint32_t* Csm = reinterpret_cast<uint32_t*>(smem + MAX_KTPS * 16);
    half* Bsm = reinterpret_cast<half*>(smem + MAX_KTPS * 16 + STAGES * CODE_BYTES);
    uint16_t* Vsm = reinterpret_cast<uint16_t*>(Bsm + STAGES * N_TB * KW);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * M_TILE, kts = K / KW;
    const int kt0 = blockIdx.y * ktps, kt1 = min(kt0 + ktps, kts);
    if (kt0 >= kt1) return;
    const int nkt = kt1 - kt0;
    // per-thread copy sources
    const uint32_t* csrc = codes + ((size_t)blockIdx.x * kts + kt0) * 64 * KT + tid * 4;
    const uint4* Dt = desc + (size_t)blockIdx.x * kts;
    const half* xsrc = X + (size_t)(tid / XCPR) * K + (size_t)kt0 * KW + (tid % XCPR) * 8;

    auto load_tile = [&](int stage, int i, uint4 d) {  // i = kt - kt0
        if (tid < CODE_BYTES / 16) cp_async16(Csm + stage * (CODE_BYTES / 4) + tid * 4, csrc + (size_t)i * 64 * KT);
        const uint16_t* src = vals + d.x + tid * 8;
        uint16_t* dst = Vsm + stage * vstride + tid * 8;
#pragma unroll 1
        for (int c = tid; c < (int)d.w; c += THREADS, src += THREADS * 8, dst += THREADS * 8) cp_async16(dst, src);
        half* bs = Bsm + stage * N_TB * KW;
        constexpr int XCH = N_TB * XCPR;  // 16 B chunks of the x tile
#pragma unroll
        for (int j = 0; j < (XCH + THREADS - 1) / THREADS; ++j) {
            const int c = tid + j * THREADS;
            if (c < XCH) cp_async16(bs + xswz_w<KW>(c / XCPR, c % XCPR), xsrc + (size_t)(j * (THREADS / XCPR)) * K + (size_t)i * KW);
        }
    };

    // lane constants
    const uint32_t mask_a = (1u << (4 * t)) - 1, mask_b = (1u << (16 + 4 * t)) - 1;
    const uint32_t prmt_sel = (t & 1) ? 0x7632u : 0x5410u;
    const uint32_t vsm_base = smem_u32(Vsm);
    const int qlane = lane & ~3;

    float acc[2][NFRAG][4] = {};  // two independent mma chains (even / odd steps)
    if (tid < nkt) cp_async16(Dsm + tid, Dt + kt0 + tid);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nkt) load_tile(i, i, Dt[kt0 + i]);
        cp_async_commit();
    }
    for (int it = 0; it < nkt; ++it) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const int ni = it + STAGES - 1;
            if (ni < nkt) load_tile(ni % STAGES, ni, Dsm[ni]);
            cp_async_commit();
        }
        const int stage = it % STAGES;
        const uint32_t woff = reinterpret_cast<const uint16_t*>(Dsm + it)[2 + warp];  // one LDS.U16, no select
        const uint32_t vsb = vsm_base + (stage * vstride + woff) * 2;  // byte address of this warp's segment
        uint32_t w[2][KT];  // code words of rows g and g+8, per k32 step
        load_codes<KT>(w[0], Csm + stage * (CODE_BYTES / 4) + (warp * 16 + g) * KT);
        load_codes<KT>(w[1], Csm + stage * (CODE_BYTES / 4) + (warp * 16 + g + 8) * KT);
        // nonzero counts per row-step word: c (nibble counts), p (exclusive prefix), n (total)
        uint32_t c[2][KT], p[2][KT];
        int n[2][KT];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int s = 0; s < KT; ++s) n[r][s] = __popc(w[r][s]);
        if (DEC == 1) {
            // lane t owns words (row t >> 1, steps (t & 1) * KT/2 .. + KT/2)
            uint32_t own[KT / 2];
#pragma unroll
            for (int j = 0; j < KT / 2; ++j) {
                const int s = (t & 1) * (KT / 2) + j;
                own[j] = nib_counts((t & 2) ? sel_idx<KT>(w[1], s) : sel_idx<KT>(w[0], s));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int s = 0; s < KT; ++s) {
                    const int src = qlane + r * 2 + s / (KT / 2);
                    c[r][s] = __shfl_sync(0xFFFFFFFFu, own[s % (KT / 2)], src);
                    p[r][s] = nib_prefix(c[r][s]);
                }
        }
        int n_g = 0, n_g8 = 0;
#pragma unroll
        for (int s = 0; s < KT; ++s) { n_g += n[0][s]; n_g8 += n[1][s]; }
        // row bases inside the warp segment: exclusive scan over the 8 quads of (cnt_g + cnt_g8)
        const int pair = n_g + n_g8;
        int v = pair;
#pragma unroll
        for (int dlt = 4; dlt < 32; dlt <<= 1) {
            const int u = __shfl_up_sync(0xFFFFFFFFu, v, dlt);
            if (lane >= dlt) v += u;
        }
        const int base_g = v - pair;
        // byte addresses of the row-step value runs
        uint32_t A[2][KT];
        A[0][0] = vsb + base_g * 2;
        A[1][0] = A[0][0] + n_g * 2;
#pragma unroll
        for (int s = 1; s < KT; ++s) { A[0][s] = A[0][s - 1] + n[0][s - 1] * 2; A[1][s] = A[1][s - 1] + n[1][s - 1] * 2; }
        // metadata: lanes t = 0,1 build the even steps (selector 0), lanes t = 2,3 the odd steps (selector 1)
        uint32_t e[KT / 2];
#pragma unroll
        for (int j = 0; j < KT / 2; ++j) {
            const int s = 2 * j + (t >> 1);
            e[j] = meta_map(__byte_perm(sel_idx<KT>(w[0], s), sel_idx<KT>(w[1], s), prmt_sel));
        }
        uint32_t acc16[NFRAG][2];
        if (F16ACC) {
#pragma unroll
            for (int f = 0; f < NFRAG; ++f) acc16[f][0] = acc16[f][1] = 0u;
        }
#pragma unroll
        for (int s = 0; s < KT; ++s) {
            uint32_t a[4];
            if (DEC == 0) {
                a[0] = fetch2(A[0][s] + __popc(w[0][s] & mask_a) * 2, __popc((w[0][s] >> (4 * t)) & 15) << 4);
                a[1] = fetch2(A[1][s] + __popc(w[1][s] & mask_a) * 2, __popc((w[1][s] >> (4 * t)) & 15) << 4);
                a[2] = fetch2(A[0][s] + __popc(w[0][s] & mask_b) * 2, __popc((w[0][s] >> (16 + 4 * t)) & 15) << 4);
                a[3] = fetch2(A[1][s] + __popc(w[1][s] & mask_b) * 2, __popc((w[1][s] >> (16 + 4 * t)) & 15) << 4);
            } else {
                fetch_pair(a[0], a[2], A[0][s], p[0][s] >> (4 * t), c[0][s] >> (4 * t));
                fetch_pair(a[1], a[3], A[1][s], p[1][s] >> (4 * t), c[1][s] >> (4 * t));
            }
            const uint32_t es = e[s / 2];
#pragma unroll
            for (int f = 0; f < NFRAG; ++f) {
                uint32_t b[4];
                ldmatrix_x4(b, Bsm + stage * N_TB * KW + xswz_w<KW>(f * 8 + (lane & 7), 4 * s + (lane >> 3)));
                if (F16ACC) {
                    if (s & 1) mma_sp_16832_f16<1>(acc16[f], a, b, es); else mma_sp_16832_f16<0>(acc16[f], a, b, es);
                } else {
                    if (s & 1) mma_sp_16832<1>(acc[1][f], a, b, es); else mma_sp_16832<0>(acc[0][f], a, b, es);
                }
            }
        }
        if (F16ACC) {
#pragma unroll
            for (int f = 0; f < NFRAG; ++f) {
                const float2 lo = __half22float2(*reinterpret_cast<const half2*>(&acc16[f][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const half2*>(&acc16[f][1]));
                acc[0][f][0] += lo.x; acc[0][f][1] += lo.y; acc[0][f][2] += hi.x; acc[0][f][3] += hi.y;
            }
        }
    }
#pragma unroll
    for (int f = 0; f < NFRAG; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[0][f][i] += acc[1][f][i];
    store_acc<NFRAG>(Y, acc[0], M, N, m0, warp, lane);  // (the smem-coalesced epilogue was not faster: NOTES.md)
}

// Host packing of one tile-width format: appends {codes, vals, desc} to p.dev, returns the byte count.
template <int KT>
size_t pack_fmt(const half* W, const uint8_t* mask, int M, int K, Packed& p, int& vmax_chunks) {
    constexpr int KW = 32 * KT;
    const int mts = M / M_TILE, kts = K / KW;
    const uint16_t* Wh = reinterpret_cast<const uint16_t*>(W);
    std::vector<uint32_t> codes((size_t)mts * kts * 64 * KT);
    std::vector<uint16_t> vals;
    std::vector<uint4> desc((size_t)mts * kts);
    vals.reserve((size_t)M * K / 2);
    vmax_chunks = 0;
    for (int mt = 0; mt < mts; ++mt)
        for (int kt = 0; kt < kts; ++kt) {
            const size_t tile = (size_t)mt * kts + kt;
            const size_t t0 = vals.size();
            uint32_t woff[4];
            for (int w = 0; w < 4; ++w) {
                woff[w] = (uint32_t)(vals.size() - t0);
                for (int g = 0; g < 8; ++g)
                    for (int rr = 0; rr < 2; ++rr) {
                        const int r = w * 16 + g + rr * 8, row = mt * M_TILE + r;
                        const uint8_t* mk = mask + (size_t)row * K + (size_t)kt * KW;
                        for (int s = 0; s < KT; ++s) {
                            uint32_t code = 0;
                            for (int c = 0; c < 32; ++c)
                                if (mk[32 * s + c]) { code |= 1u << c; vals.push_back(Wh[(size_t)row * K + (size_t)kt * KW + 32 * s + c]); }
                            codes[(tile * 64 + r) * KT + s] = code;
                        }
                    }
            }
            while ((vals.size() - t0) % 8) vals.push_back(0);
            const uint32_t chunks = (uint32_t)((vals.size() - t0) / 8);
            vmax_chunks = std::max(vmax_chunks, (int)chunks);
            desc[tile] = make_uint4((uint32_t)t0, woff[0] | woff[1] << 16, woff[2] | woff[3] << 16, chunks);
        }
    vals.resize(vals.size() + 16, 0);  // slack for the P+1 read of the last group
    dev_upload(codes, p);
    dev_upload(vals, p);
    dev_upload(desc, p);
    return codes.size() * 4 + (vals.size() - 16) * 2 + desc.size() * 16;
}
// Dynamic smem of one configuration (bytes) and the launch.
template <int NFRAG, int STAGES, int KT>
size_t smem_bytes(int vstride) {
    const size_t pipe = MAX_KTPS * 16 + (size_t)STAGES * 64 * KT * 4 + (size_t)STAGES * NFRAG * 8 * 32 * KT * 2 + (size_t)STAGES * vstride * 2;
    return std::max(pipe, (size_t)NFRAG * 8 * 65 * 4);  // the epilogue reuses the buffers for N_TB x 65 floats
}
template <int NFRAG, int STAGES, int KT, int DEC, bool F16ACC>
void run_cfg(const Packed& p, int dev0, int vmax_chunks, const half* X, int N, float* Y, cudaStream_t s, int M, int K) {
    constexpr int KW = 32 * KT;
    Plan pl = make_plan(M, K / (KW / K_TILE));  // plan in units of this kernel's tile width (BLOCKS_PER_SM env, default 4)
    if (pl.ktps > MAX_KTPS) { pl.ktps = MAX_KTPS; pl.splits = (K / KW + MAX_KTPS - 1) / MAX_KTPS; }
    const int vstride = vmax_chunks * 8 + 8;  // halves per stage incl. slack
    static bool attr_set = false;
    if (!attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(k2_comp24<NFRAG, STAGES, KT, DEC, F16ACC>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        attr_set = true;
    }
    k2_comp24<NFRAG, STAGES, KT, DEC, F16ACC><<<dim3(M / M_TILE, pl.splits), THREADS, smem_bytes<NFRAG, STAGES, KT>(vstride), s>>>(
        (const uint32_t*)p.dev[dev0], (const uint16_t*)p.dev[dev0 + 1], (const uint4*)p.dev[dev0 + 2], X, Y, M, K, N, pl.ktps, vstride);
}
template <int KT, int DEC, bool F16ACC>
void run_n(const Packed& p, int dev0, int vmax, const half* X, int N, float* Y, cudaStream_t s, int M, int K) {
    static const int stages = getenv("K2_STAGES") ? atoi(getenv("K2_STAGES")) : 2;  // experiment knob
    if (stages == 3) {
        if (N <= 8) run_cfg<1, 3, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
        else if (N <= 16) run_cfg<2, 3, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
        else run_cfg<4, 3, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
    } else {
        if (N <= 8) run_cfg<1, 2, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
        else if (N <= 16) run_cfg<2, 2, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
        else run_cfg<4, 2, KT, DEC, F16ACC>(p, dev0, vmax, X, N, Y, s, M, K);
    }
}

static bool le2of4_ok(const uint8_t* mask, int M, int K) {
    for (size_t g = 0; g < (size_t)M * K; g += 4)
        if (mask[g] + mask[g + 1] + mask[g + 2] + mask[g + 3] > 2) return false;
    return true;
}

// The kernel: one format per matrix. The 64x128 tile (KT 4) amortises the per-tile costs and wins only
// when the value stream is small (density <= 1/8: 90%); denser matrices use the 64x64 tile (KT 2), whose
// smaller smem footprint keeps more blocks per SM (measured: 80% 27.4 vs 28.2 us, 70% equal, NOTES.md).
template <int DEC, bool F16ACC>
struct K2 : Kernel {
    int M = 0, K = 0;  // of the last pack(); launch() reads the shape from the Packed's State (several matrices may be live)
    struct State { int vmax = 0; bool kt4 = false; int M = 0, K = 0; };
    const char* name() const override { return F16ACC ? "k2_comp24_f16acc" : DEC ? "k2_comp24" : "k2_comp24_popc"; }
    bool zero_y() const override { return true; }
    bool supports(int N) const override { return N <= 32; }
    bool supports_mask(const uint8_t* mask, int M_, int K_) const override {
        return M_ % M_TILE == 0 && K_ % K_TILE == 0 && le2of4_ok(mask, M_, K_);
    }
    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        M = M_; K = K_;
        Packed p;
        State* st = new State;
        st->M = M; st->K = K;
        size_t nnz = 0;
        for (size_t i = 0; i < (size_t)M * K; ++i) nnz += mask[i] != 0;
        st->kt4 = (K % 128 == 0) && nnz * 8 <= (size_t)M * K;
        p.bytes = st->kt4 ? pack_fmt<4>(W, mask, M, K, p, st->vmax) : pack_fmt<2>(W, mask, M, K, p, st->vmax);
        p.state = st;
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const State* st = (const State*)p.state;
        if (st->kt4) run_n<4, DEC, F16ACC>(p, 0, st->vmax, X, N, (float*)Y, s, st->M, st->K);
        else run_n<2, DEC, F16ACC>(p, 0, st->vmax, X, N, (float*)Y, s, st->M, st->K);
    }
    void release(Packed& p) override { delete (State*)p.state; p.state = nullptr; }
};
// ------------------------------------------------------------------------------------------------
// W4 variant: the same 1 b/w code stream, values quantised to 4 bits (symmetric RTN, scale = max|w| / 7 per
// row per 128-column tile over the nonzeros, u = clamp(round(w / s) + 8, 0, 15), w_hat = (u - 8) s), stored as
// ONE BYTE PER NONEMPTY GROUP (low nibble = first nonzero in column order, high nibble = second or 8 -> 0):
// a 1-nonzero group costs 8 bits instead of 4 but the group is one aligned LDS.U8, needs no nibble shifting
// and no zero-fill of its second slot (NOTES.md: the pure nibble stream costs ~4 more ALU ops per group
// while the kernel is already ALU-bound). bits/w = 1 + 2 (1 - (1-p)^4) + 0.125 (scales) + 0.016 (desc).
// Dequant in registers (Marlin-style magic numbers, two fp16 ops): x = [b, 0, b, 0] (PRMT), keep the low
// nibble in the low half and the high nibble at bits 20..23 of the high half, OR 0x6400 into both halves:
// lo = 1024 + u0, hi = 1024 + 16 u1 (exact fp16); HADD2 (-1032, -1152) -> (u0 - 8, 16 (u1 - 8)); HMUL2 (s, s/16).
// Empty groups select the constant 0x64806408 (= (8, 8) -> 0). The scale pairs are per row per tile.
constexpr int W4_CB = 64 * 4 * 4 + 64 * 2;  // code block per 128-wide tile: codes 1024 B + fp16 scales 128 B

__device__ __forceinline__ uint32_t lds_u8(uint32_t addr) {
    uint32_t r; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(addr)); return r;
}
__device__ __forceinline__ uint32_t deq_w4(uint32_t b, bool nonempty, uint32_t sc2) {
    uint32_t x;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(x) : "r"(b), "r"(0u), "r"(0x4040u));  // [b, 0, b, 0]
    x = (x & 0x00F0000Fu) | 0x64006400u;
    x = nonempty ? x : 0x64806408u;
    const half2 C = __halves2half2(__float2half(-1032.f), __float2half(-1152.f));
    half2 h = __hadd2(*reinterpret_cast<const half2*>(&x), C);
    h = __hmul2(h, *reinterpret_cast<const half2*>(&sc2));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int NFRAG, int STAGES>
__global__ void __launch_bounds__(THREADS) k2_comp24_w4(const uint8_t* __restrict__ cblk, const uint8_t* __restrict__ vals,
                                                        const uint4* __restrict__ desc, const half* __restrict__ X,
                                                        float* __restrict__ Y, int M, int K, int N, int ktps, int vstride) {
    constexpr int KT = 4, N_TB = NFRAG * 8, KW = 128, XCPR = KW / 8;
    extern __shared__ __align__(128) uint8_t smem[];
    uint4* Dsm = reinterpret_cast<uint4*>(smem);
    uint8_t* Csm = smem + MAX_KTPS * 16;
    half* Bsm = reinterpret_cast<half*>(smem + MAX_KTPS * 16 + STAGES * W4_CB);
    uint8_t* Vsm = reinterpret_cast<uint8_t*>(Bsm + STAGES * N_TB * KW);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * M_TILE, kts = K / KW;
    const int kt0 = blockIdx.y * ktps, kt1 = min(kt0 + ktps, kts);
    if (kt0 >= kt1) return;
    const int nkt = kt1 - kt0;
    const uint8_t* csrc = cblk + ((size_t)blockIdx.x * kts + kt0) * W4_CB + tid * 16;
    const uint4* Dt = desc + (size_t)blockIdx.x * kts;
    const half* xsrc = X + (size_t)(tid / XCPR) * K + (size_t)kt0 * KW + (tid % XCPR) * 8;

    auto load_tile = [&](int stage, int i, uint4 d) {
        if (tid < W4_CB / 16) cp_async16(Csm + stage * W4_CB + tid * 16, csrc + (size_t)i * W4_CB);
        const uint8_t* src = vals + d.x + tid * 16;
        uint8_t* dst = Vsm + stage * vstride + tid * 16;
#pragma unroll 1
        for (int c = tid; c < (int)d.w; c += THREADS, src += THREADS * 16, dst += THREADS * 16) cp_async16(dst, src);
        half* bs = Bsm + stage * N_TB * KW;
        constexpr int XCH = N_TB * XCPR;
#pragma unroll
        for (int j = 0; j < (XCH + THREADS - 1) / THREADS; ++j) {
            const int c = tid + j * THREADS;
            if (c < XCH) cp_async16(bs + xswz_w<KW>(c / XCPR, c % XCPR), xsrc + (size_t)(j * (THREADS / XCPR)) * K + (size_t)i * KW);
        }
    };
    const uint32_t prmt_sel = (t & 1) ? 0x7632u : 0x5410u;
    const uint32_t vsm_base = smem_u32(Vsm);
    const int qlane = lane & ~3;
    const half2 inv16 = __halves2half2(__float2half(1.f), __float2half(0.0625f));

    float acc[2][NFRAG][4] = {};
    if (tid < nkt) cp_async16(Dsm + tid, Dt + kt0 + tid);
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nkt) load_tile(i, i, Dt[kt0 + i]);
        cp_async_commit();
    }
    for (int it = 0; it < nkt; ++it) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            const int ni = it + STAGES - 1;
            if (ni < nkt) load_tile(ni % STAGES, ni, Dsm[ni]);
            cp_async_commit();
        }
        const int stage = it % STAGES;
        const uint32_t woff = reinterpret_cast<const uint16_t*>(Dsm + it)[2 + warp];
        const uint32_t vsb = vsm_base + stage * vstride + woff;  // byte address of this warp's segment
        const uint8_t* cb = Csm + stage * W4_CB;
        uint32_t w[2][KT];
        load_codes<KT>(w[0], reinterpret_cast<const uint32_t*>(cb + (warp * 16 + g) * 16));
        load_codes<KT>(w[1], reinterpret_cast<const uint32_t*>(cb + (warp * 16 + g + 8) * 16));
        // scale pairs (s, s/16) of rows g and g+8
        const half* ssm = reinterpret_cast<const half*>(cb + 1024);
        uint32_t sc[2];
        {
            const half2 a = __hmul2(__half2half2(ssm[warp * 16 + g]), inv16), b = __hmul2(__half2half2(ssm[warp * 16 + g + 8]), inv16);
            sc[0] = *reinterpret_cast<const uint32_t*>(&a); sc[1] = *reinterpret_cast<const uint32_t*>(&b);
        }
        // nonempty-group flags per row-step word (quad-split), prefix = number of nonempty groups before q
        uint32_t c[2][KT], p[2][KT];
        int n[2][KT];
        uint32_t own[KT / 2];
#pragma unroll
        for (int j = 0; j < KT / 2; ++j) {
            const int s = (t & 1) * (KT / 2) + j;
            own[j] = nib_flags((t & 2) ? sel_idx<KT>(w[1], s) : sel_idx<KT>(w[0], s));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int s = 0; s < KT; ++s) {
                c[r][s] = __shfl_sync(0xFFFFFFFFu, own[s % (KT / 2)], qlane + r * 2 + s / (KT / 2));
                p[r][s] = nib_prefix(c[r][s]);
                n[r][s] = __popc(c[r][s]);
            }
        int n_g = 0, n_g8 = 0;
#pragma unroll
        for (int s = 0; s < KT; ++s) { n_g += n[0][s]; n_g8 += n[1][s]; }
        const int pair = n_g + n_g8;
        int v = pair;
#pragma unroll
        for (int dlt = 4; dlt < 32; dlt <<= 1) {
            const int u = __shfl_up_sync(0xFFFFFFFFu, v, dlt);
            if (lane >= dlt) v += u;
        }
        const int base_g = v - pair;
        uint32_t A[2][KT];
        A[0][0] = vsb + base_g;
        A[1][0] = A[0][0] + n_g;
#pragma unroll
        for (int s = 1; s < KT; ++s) { A[0][s] = A[0][s - 1] + n[0][s - 1]; A[1][s] = A[1][s - 1] + n[1][s - 1]; }
        uint32_t e[KT / 2];
#pragma unroll
        for (int j = 0; j < KT / 2; ++j) {
            const int s = 2 * j + (t >> 1);
            e[j] = meta_map(__byte_perm(sel_idx<KT>(w[0], s), sel_idx<KT>(w[1], s), prmt_sel));
        }
#pragma unroll
        for (int s = 0; s < KT; ++s) {
            uint32_t a[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t ps = p[r][s] >> (4 * t), fs = c[r][s] >> (4 * t);
                a[r] = deq_w4(lds_u8(A[r][s] + (ps & 15u)), (fs & 1u) != 0, sc[r]);
                a[r + 2] = deq_w4(lds_u8(A[r][s] + ((ps >> 16) & 15u)), ((fs >> 16) & 1u) != 0, sc[r]);
            }
            const uint32_t es = e[s / 2];
#pragma unroll
            for (int f = 0; f < NFRAG; ++f) {
                uint32_t b[4];
                ldmatrix_x4(b, Bsm + stage * N_TB * KW + xswz_w<KW>(f * 8 + (lane & 7), 4 * s + (lane >> 3)));
                if (s & 1) mma_sp_16832<1>(acc[1][f], a, b, es); else mma_sp_16832<0>(acc[0][f], a, b, es);
            }
        }
    }
#pragma unroll
    for (int f = 0; f < NFRAG; ++f)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[0][f][i] += acc[1][f][i];
    store_acc<NFRAG>(Y, acc[0], M, N, m0, warp, lane);
}

// Host packing of the W4 format; also produces the dequantised weights (the harness's reference).
static size_t pack_w4(const half* W, const uint8_t* mask, int M, int K, Packed& p, int& vmax_chunks, std::vector<uint16_t>* weff) {
    constexpr int KT = 4, KW = 128;
    const int mts = M / M_TILE, kts = K / KW;
    const uint16_t* Wh = reinterpret_cast<const uint16_t*>(W);
    std::vector<uint8_t> cblk((size_t)mts * kts * W4_CB);
    std::vector<uint8_t> vals;
    std::vector<uint4> desc((size_t)mts * kts);
    vals.reserve((size_t)M * K / 4);
    if (weff) weff->assign((size_t)M * K, 0);
    vmax_chunks = 0;
    for (int mt = 0; mt < mts; ++mt)
        for (int kt = 0; kt < kts; ++kt) {
            const size_t tile = (size_t)mt * kts + kt;
            uint8_t* cb = cblk.data() + tile * W4_CB;
            uint32_t* codes = reinterpret_cast<uint32_t*>(cb);
            uint16_t* scales = reinterpret_cast<uint16_t*>(cb + 1024);
            const size_t t0 = vals.size();
            uint32_t woff[4];
            for (int w = 0; w < 4; ++w) {
                woff[w] = (uint32_t)(vals.size() - t0);
                for (int g = 0; g < 8; ++g)
                    for (int rr = 0; rr < 2; ++rr) {
                        const int r = w * 16 + g + rr * 8, row = mt * M_TILE + r;
                        const uint8_t* mk = mask + (size_t)row * K + (size_t)kt * KW;
                        const uint16_t* wr = Wh + (size_t)row * K + (size_t)kt * KW;
                        float amax = 0.f;
                        for (int c = 0; c < KW; ++c) if (mk[c]) amax = std::max(amax, std::fabs(__half2float(__ushort_as_half(wr[c]))));
                        const half sh = __float2half(amax > 0.f ? amax / 7.f : 1.f);
                        const float s = __half2float(sh);
                        scales[r] = __half_as_ushort(sh);
                        for (int st = 0; st < KT; ++st) {
                            uint32_t code = 0;
                            for (int q = 0; q < 8; ++q) {
                                int u[2] = {8, 8}, nq = 0;
                                for (int c = 32 * st + 4 * q; c < 32 * st + 4 * q + 4; ++c)
                                    if (mk[c]) {
                                        code |= 1u << (c - 32 * st);
                                        const float wv = __half2float(__ushort_as_half(wr[c]));
                                        const int qi = std::min(15, std::max(0, (int)std::lrint(wv / s) + 8));
                                        u[nq++] = qi;
                                        if (weff) (*weff)[(size_t)row * K + (size_t)kt * KW + c] = __half_as_ushort(__float2half((float)(qi - 8) * s));
                                    }
                                if (nq) vals.push_back((uint8_t)(u[0] | (u[1] << 4)));
                            }
                            codes[r * KT + st] = code;
                        }
                    }
            }
            while ((vals.size() - t0) % 16) vals.push_back(0x88);
            const uint32_t chunks = (uint32_t)((vals.size() - t0) / 16);
            vmax_chunks = std::max(vmax_chunks, (int)chunks);
            desc[tile] = make_uint4((uint32_t)t0, woff[0] | woff[1] << 16, woff[2] | woff[3] << 16, chunks);
        }
    vals.resize(vals.size() + 16, 0x88);
    dev_upload(cblk, p);
    dev_upload(vals, p);
    dev_upload(desc, p);
    return cblk.size() + (vals.size() - 16) + desc.size() * 16;
}

struct K2W4 : Kernel {
    int M = 0, K = 0, vmax = 0;  // of the last pack(); run() reads them from the Packed's State
    struct State { int M, K, vmax; };
    std::vector<uint16_t> weff;  // dequantised weights of the current matrix (first pack)
    const char* name() const override { return "k2_comp24_w4"; }
    bool zero_y() const override { return true; }
    bool supports(int N) const override { return N <= 32; }
    bool supports_mask(const uint8_t* mask, int M_, int K_) const override {
        return M_ % M_TILE == 0 && K_ % 128 == 0 && le2of4_ok(mask, M_, K_);
    }
    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        const bool first = (M != M_ || K != K_ || weff.empty());
        M = M_; K = K_;
        Packed p;
        p.bytes = pack_w4(W, mask, M, K, p, vmax, first ? &weff : nullptr);
        p.state = new State{M, K, vmax};
        return p;
    }
    void release(Packed& p) override { delete (State*)p.state; p.state = nullptr; }
    bool effective_weights(const Packed&, int M_, int K_, half* W_eff) const override {
        if ((size_t)M_ * K_ != weff.size()) return false;
        memcpy(W_eff, weff.data(), weff.size() * 2);
        return true;
    }
    template <int NFRAG>
    void run(const Packed& p, const half* X, int N, float* Y, cudaStream_t s) {
        constexpr int STAGES = 2;
        const State* st = (const State*)p.state;
        const int M = st->M, K = st->K, vmax = st->vmax;
        Plan pl = make_plan(M, K / 2);
        if (pl.ktps > MAX_KTPS) { pl.ktps = MAX_KTPS; pl.splits = (K / 128 + MAX_KTPS - 1) / MAX_KTPS; }
        const int vstride = vmax * 16 + 16;
        const size_t smem = MAX_KTPS * 16 + (size_t)STAGES * W4_CB + (size_t)STAGES * NFRAG * 8 * 128 * 2 + (size_t)STAGES * vstride;
        static bool attr_set = false;
        if (!attr_set) { CUDA_CHECK(cudaFuncSetAttribute(k2_comp24_w4<NFRAG, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); attr_set = true; }
        k2_comp24_w4<NFRAG, STAGES><<<dim3(M / M_TILE, pl.splits), THREADS, smem, s>>>(
            (const uint8_t*)p.dev[0], (const uint8_t*)p.dev[1], (const uint4*)p.dev[2], X, Y, M, K, N, pl.ktps, vstride);
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        if (N <= 8) run<1>(p, X, N, (float*)Y, s); else if (N <= 16) run<2>(p, X, N, (float*)Y, s); else run<4>(p, X, N, (float*)Y, s);
    }
};
REGISTER_KERNEL(K2W4)

// Fixed-width variants for NOTES.md comparisons.
template <int KT, int DEC>
struct K2fixed : Kernel {
    int M = 0, K = 0, vmax = 0;  // of the last pack(); launch() reads them from the Packed's State
    struct State { int M, K, vmax; };
    const char* name() const override { return KT == 4 ? (DEC ? "k2_comp24_k128" : "k2_comp24_k128_popc") : (DEC ? "k2_comp24_k64" : "k2_comp24_k64_popc"); }
    bool zero_y() const override { return true; }
    bool supports(int N) const override { return N <= 32; }
    bool supports_mask(const uint8_t* mask, int M_, int K_) const override {
        return M_ % M_TILE == 0 && K_ % (32 * KT) == 0 && le2of4_ok(mask, M_, K_);
    }
    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        M = M_; K = K_;
        Packed p;
        p.bytes = pack_fmt<KT>(W, mask, M, K, p, vmax);
        p.state = new State{M, K, vmax};
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const State* st = (const State*)p.state;
        run_n<KT, DEC, false>(p, 0, st->vmax, X, N, (float*)Y, s, st->M, st->K);
    }
    void release(Packed& p) override { delete (State*)p.state; p.state = nullptr; }
};
using K2auto = K2<1, false>;
using K2autopopc = K2<0, false>;
using K2autof16 = K2<1, true>;
using K2k128 = K2fixed<4, 1>;
using K2k64 = K2fixed<2, 1>;
REGISTER_KERNEL(K2auto)
REGISTER_KERNEL(K2autopopc)
REGISTER_KERNEL(K2autof16)
REGISTER_KERNEL(K2k128)
REGISTER_KERNEL(K2k64)
}  // namespace
