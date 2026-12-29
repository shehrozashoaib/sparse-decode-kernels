// K1 "RowGather": gather SpMM on CUDA cores for decode (N = 1..32), one weight row per lane, x in registers.
// Idea document: ../../ideas/K1_rowgather.md (mechanism, format, prior art, predictions). Results: NOTES.md.
//
// y = W x.  W is M x K fp16 with an unstructured mask; X is N x K row-major fp16; Y is N x M fp32.
//
// Format ("row-tile bitmap stream", version 2: 64-column tiles, even/odd column split). The matrix is cut
// into 32-row groups and 64-column k-tiles; every row group's k-tiles are stored as one contiguous sequence
// of chunks, one chunk per k-tile (so any range of tiles of a group is a contiguous byte range):
//     chunk = 32 x { uint32 even mask, uint32 odd mask }                                     256 B
//             (bit j of row r's even mask <=> W[g*32 + r][tile*64 + 2j] kept; odd: column 2j + 1)
//           + the 32 rows' fp16 nonzeros, row after row; within a row first the even-column values in
//             DESCENDING column order, then the odd-column values in descending order          2 B / nnz
//             (no per-row padding: a conflict-breaking pad of even segment lengths was measured, NOTES.md
//             section 9, and rejected because it costs 2.8% bytes at 50% where K1 is DRAM-bound)
//           + zero padding to a multiple of 16 B.
// A table tile_off[group][t] (uint32, units of 16 B, t = 0..T, last entry = end) locates the chunks. The
// split-K slice count S is NOT part of the format: a work unit ("task") = (row group g, slice s) covers the
// tiles [bounds[g][s], bounds[g][s+1]) and S is chosen per N at prepare() time (short tasks for N <= 8, where
// the atomics are cheap and many short tasks balance the tail; one wave of 16 warps/SM for N >= 16). The
// slice boundaries cut each row group's chunk stream at equal BYTES, not equal tile counts: real masks have
// column structure (dense input channels) and equal-tile slices differ by 20-30% in work, which at N >= 16
// (one wave, MIO-bound warps) made the heaviest slice set the kernel time (NOTES.md section 8).
// bits/weight = 1 (bitmaps) + 16 (1 - s) (values) + ~0.05 (padding + offsets). No per-row offsets are
// stored: the kernel recomputes them from the popcounts with one warp prefix sum per 64 columns.
//
// Kernel: a block = WARPS independent warps (no __syncthreads anywhere). Warp = one task. Lane = one row.
//   * The warp streams its chunk sequence with cp.async (16 B per lane, 512 B per warp instruction) into a
//     D-stage ring in shared memory private to the warp (cp.async.wait_group + __syncwarp).
//   * Per k-tile, lane j loads x[n][tile*64 + 2j .. 2j+1] for n < N (one coalesced LDG.32 per token, from
//     L2) one tile ahead and repacks it into fp16x2 TOKEN PAIRS per column: xe[p] = {x[2p][2j], x[2p+1][2j]},
//     xo[p] likewise for column 2j + 1. So the x k-slice is register-resident across the warp, spread by
//     column, and the value for column k = 2j (+1) lives in lane j, register set even (odd).
//   * Two passes per tile (even columns, then odd columns), each a warp-uniform loop over the pass's max
//     popcount: FLO (next column = highest set bit; values are stored descending), SHF + LOP3 (clear it),
//     LDS.U16 (value), HADD2.F32 (convert), N/2 SHFL of fp16x2 x, N HADD2.F32 unpack, N FFMA fp32 accumulate.
//     Lanes whose mask is exhausted keep shuffling with w = 0: that idle fraction is the cost of row imbalance.
//   * Epilogue: N atomicAdd of the lane's partials into Y (split-K; the harness zeroes Y, timed).
// Why fp16x2 shuffles: measured (microbench/RESULTS.md) SHFL costs 8 SMSP-cycles = 2 SM-cycles of the MIO
// pipe, a random LDS.U16 3.5, and the MIO budget per nonzero-step is only ~20 SM-cycles at every sparsity
// (bytes per step / 2.96 B per cycle). N fp32 shuffles (2N cycles) are MIO-bound from N = 8; N/2 fp16x2
// shuffles (N cycles) fit up to N = 8 with margin, N = 16 marginally; N = 32 is MIO-bound by design.
// Variants: k1_rowgather (auto: smem x for N = 4-8 when it fits, else fp16x2 shuffles), k1_rowgather_xh2
// (fp16x2 shuffles), k1_rowgather_xf32 (fp32 shuffles, N <= 8), k1_rowgather_xsmem (x k-major in smem,
// LDS.128 gathers: the M2-LDS data path). Env knobs: K1_WARPS (2|4 warps per block),
// K1_DEPTH (2|3|4 ring stages; default 2, measured best), K1_SPLIT (split-K count; default sizes the grid to ~K1_WARPS_TARGET = 2048
// warps), K1_STATS=1 prints the imbalance statistics at pack time.
#include "../../harness/plugin.h"

#include <algorithm>
#include <cstring>
#include <mutex>

namespace {

constexpr unsigned FULL = 0xffffffffu;
constexpr int TILE_K = 64;            // columns per k-tile (two 32-bit masks per row: even / odd columns)
constexpr int ROWS_PER_WARP = 32;     // one row per lane
constexpr int MASK_BYTES = 256;       // 32 x (even, odd) uint32 at the head of every chunk
constexpr int ROW_PAD = 128;          // M is padded to this so both WARPS = 2 and 4 can run the same packing
constexpr int SMEM_SLACK = 64;        // idle lanes may read up to 2 x 31 B past the last chunk of the last ring

enum XMode { XMODE_H2 = 0, XMODE_F32 = 1, XMODE_SMEM = 2, XMODE_AUTO = 3 };

struct K1Args {
    const uint8_t* __restrict__ chunks;    // all chunks of all tasks, 16 B aligned
    const uint32_t* __restrict__ tile_off; // [G row groups][T + 1], units of 16 B
    const int* __restrict__ bounds;        // [G][S + 1] tile boundaries of the slices (equal bytes per slice)
    const half* __restrict__ X;            // N x K row-major (32 rows allocated)
    float* __restrict__ Y;                 // N x M row-major fp32, pre-zeroed
    int M, K, S, T, stage;                 // T = K / 64 k-tiles, S = split-K slices (per N), stage = ring stage bytes
};

// ---------------------------------------------------------------------------------------------- device
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gsrc));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int PENDING>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING)); }

// Lane j's x for one k-tile: columns 2j (even set) and 2j + 1 (odd set) of every token, in the form the
// inner loop shuffles: fp16x2 token pairs (H2), fp32 per token (F32), or nothing (SMEM: x lives in smem).
template <int N, int XMODE>
struct XRegs {
    static constexpr int NR = XMODE == XMODE_H2 ? (N + 1) / 2 : (XMODE == XMODE_F32 ? N : 1);
    uint32_t e[NR], o[NR];
};

// One coalesced LDG.32 per token: x[n][k0 + 2 lane], x[n][k0 + 2 lane + 1] packed as {lo = even, hi = odd}.
template <int N>
__device__ __forceinline__ void load_x(const half* __restrict__ X, int K, int k0, int lane, uint32_t (&xn)[N]) {
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + k0) + lane;
#pragma unroll
    for (int n = 0; n < N; ++n) xn[n] = __ldg(xp + (size_t)n * (K / 2));
}

// The inner loop of one 32-column pass: walk the lane's mask `m` (cnt set bits), value pointer `vp`
// (advanced by the padded segment length afterwards), x registers of this column parity (or the smem x row base for XMODE_SMEM).
template <int N, int XMODE>
__device__ __forceinline__ void gather_pass(uint32_t m, int cnt, int len, const unsigned short*& vp,
                                            const uint32_t (&xr)[XRegs<N, XMODE>::NR], const half* xs_par,
                                            float (&acc)[N]) {
    const int trip = __reduce_max_sync(FULL, cnt);  // warp-uniform loop count = the longest row segment
    constexpr int UNROLL = N <= 2 ? 4 : (N <= 8 ? 2 : 1);
#pragma unroll UNROLL
    for (int j = 0; j < trip; ++j) {
        const int k = 31 - __clz(m);     // FLO: highest set bit = next column index within the pass
        m &= ~(1u << k);                 // branch-free: m == 0 stays 0 (k = -1 -> shift by 31, AND-NOT with 0)
        const unsigned short wv = vp[j]; // idle lanes read a neighbour's value (inside the stage + slack) ...
        float wf = __half2float(__ushort_as_half(wv));
        wf = j < cnt ? wf : 0.f;         // ... and contribute nothing
        if constexpr (XMODE == XMODE_H2) {
#pragma unroll
            for (int p = 0; p < XRegs<N, XMODE>::NR; ++p) {
                const uint32_t v = __shfl_sync(FULL, xr[p], k);  // {x[2p][col], x[2p+1][col]} from lane col/2
                const float2 f = __half22float2(*reinterpret_cast<const half2*>(&v));
                acc[2 * p] = fmaf(wf, f.x, acc[2 * p]);
                if (2 * p + 1 < N) acc[2 * p + 1] = fmaf(wf, f.y, acc[2 * p + 1]);
            }
        } else if constexpr (XMODE == XMODE_F32) {
#pragma unroll
            for (int n = 0; n < N; ++n) acc[n] = fmaf(wf, __uint_as_float(__shfl_sync(FULL, xr[n], k)), acc[n]);
        } else {  // XMODE_SMEM: k-major x tile of this parity, row = column / 2, N fp16 per row
            const int r = k & 31;                 // (k & 31): idle lanes (k = -1) read a valid row
            const half* xk = xs_par + r * N;
            if constexpr (N >= 8) {
#pragma unroll
                for (int q = 0; q < N / 8; ++q) {
                    // 16-B piece q of row r is stored at piece q ^ (r / 2 % (N / 8)) so that rows which share
                    // a bank group (64-B rows: every other row) do not collide on the same piece
                    const uint4 v = *reinterpret_cast<const uint4*>(xk + ((q ^ ((r >> 1) & (N / 8 - 1))) * 8));
                    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w4[e]));
                        acc[q * 8 + 2 * e] = fmaf(wf, f.x, acc[q * 8 + 2 * e]);
                        acc[q * 8 + 2 * e + 1] = fmaf(wf, f.y, acc[q * 8 + 2 * e + 1]);
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < N; ++n) acc[n] = fmaf(wf, __half2float(xk[n]), acc[n]);
            }
        }
    }
    vp += len;
}

template <int N, int WARPS, int D, int XMODE>
__global__ void __launch_bounds__(32 * WARPS) k1_rowgather_kernel(const K1Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * WARPS + warp;  // 32-row group
    const int s = blockIdx.y;                 // split-K slice
    const int row = g * ROWS_PER_WARP + lane;
    if (g * ROWS_PER_WARP >= a.M) return;     // warp entirely in the row padding (uniform per warp)

    const int tb = a.bounds[g * (a.S + 1) + s], te = a.bounds[g * (a.S + 1) + s + 1];
    const int ntiles = te - tb;  // may be 0 for an empty slice: the loops below then do nothing
    const uint32_t* __restrict__ toff = a.tile_off + (size_t)g * (a.T + 1) + tb;
    uint8_t* ring = smem + warp * (D * a.stage);
    // XMODE_SMEM: per-warp k-major x tiles behind the rings: [32 even columns][N] then [32 odd columns][N].
    half* xs = reinterpret_cast<half*>(smem + WARPS * D * a.stage + SMEM_SLACK) + warp * (TILE_K * N);

    // Chunk offsets: lane l holds tile_off[b + l]; the batch is reloaded when tile i + 1 falls outside it.
    int b = 0;
    uint32_t offreg = (lane <= ntiles) ? toff[lane] : 0u;
    auto issue = [&](int i) {  // cp.async of chunk i (relative tile index) into ring stage i % D
        if (i + 1 >= b + 32) {
            b = i;
            offreg = (i + lane <= ntiles) ? toff[i + lane] : 0u;
        }
        const uint32_t beg = __shfl_sync(FULL, offreg, i - b), end = __shfl_sync(FULL, offreg, i + 1 - b);
        const uint8_t* src = a.chunks + (size_t)beg * 16;
        uint8_t* dst = ring + (i % D) * a.stage;
        const int nbytes = (int)(end - beg) * 16;
        for (int o = lane * 16; o < nbytes; o += 512) cp_async16(dst + o, src + o);
    };

    // Prologue: D - 1 chunks in flight, x of the first tile on its way.
#pragma unroll
    for (int i = 0; i < D - 1; ++i) {
        if (i < ntiles) issue(i);
        cp_async_commit();
    }
    uint32_t xn[N];  // raw x of the next tile: {even column, odd column} fp16 per token
    load_x<N>(a.X, a.K, tb * TILE_K, lane, xn);

    float acc[N];
#pragma unroll
    for (int n = 0; n < N; ++n) acc[n] = 0.f;

    for (int i = 0; i < ntiles; ++i) {
        // Every lane finished reading stage (i - 1) % D in the previous iteration (the loop is warp-uniform);
        // order those reads before anyone's cp.async overwrites the stage, then keep D - 1 chunks in flight.
        __syncwarp();
        if (i + D - 1 < ntiles) issue(i + D - 1);
        cp_async_commit();
        cp_async_wait<D - 1>();  // chunk i has landed for this lane's own copies ...
        __syncwarp();            // ... and is visible to the whole warp
        const uint8_t* ch = ring + (i % D) * a.stage;
        const uint2 mm = *reinterpret_cast<const uint2*>(ch + lane * 8);  // .x = even mask, .y = odd mask

        // x of this tile into its working form; prefetch the next tile's x (lands during this tile's loops).
        XRegs<N, XMODE> x;
        if constexpr (XMODE == XMODE_H2) {
#pragma unroll
            for (int p = 0; p < XRegs<N, XMODE>::NR; ++p) {
                const uint32_t a0 = xn[2 * p], a1 = xn[(2 * p + 1) % N];  // N = 1: pair the token with itself
                x.e[p] = __byte_perm(a0, a1, 0x5410);  // {a0.lo, a1.lo} = even column, tokens 2p, 2p+1
                x.o[p] = __byte_perm(a0, a1, 0x7632);  // {a0.hi, a1.hi} = odd column
            }
        } else if constexpr (XMODE == XMODE_F32) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                x.e[n] = __float_as_uint(__half2float(__ushort_as_half((unsigned short)(xn[n] & 0xffffu))));
                x.o[n] = __float_as_uint(__half2float(__ushort_as_half((unsigned short)(xn[n] >> 16))));
            }
        } else {
            // two k-major tiles [32 rows][N] (even columns, odd columns); row = lane; token n of row r
            // lives in 16-B piece n / 8, stored at piece (n / 8) ^ (r / 2 % (N / 8)) (see gather_pass)
            unsigned short* xs16 = reinterpret_cast<unsigned short*>(xs);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const int pos = N >= 8 ? (((n >> 3) ^ ((lane >> 1) & (N / 8 - 1))) << 3) | (n & 7) : n;
                xs16[lane * N + pos] = (unsigned short)(xn[n] & 0xffffu);
                xs16[32 * N + lane * N + pos] = (unsigned short)(xn[n] >> 16);
            }
            __syncwarp();
        }
        if (i + 1 < ntiles) load_x<N>(a.X, a.K, (tb + i + 1) * TILE_K, lane, xn);

        // Where this lane's values start inside the chunk: exclusive prefix sum of the 32 row popcounts.
        const int ce = __popc(mm.x), co = __popc(mm.y);
        const int le = ce, lo = co;  // segment lengths (= popcounts: no padding in the format)
        int incl = le + lo;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(FULL, incl, o);
            if (lane >= o) incl += t;
        }
        const unsigned short* vp = reinterpret_cast<const unsigned short*>(ch + MASK_BYTES) + (incl - le - lo);

        gather_pass<N, XMODE>(mm.x, ce, le, vp, x.e, xs, acc);      // even columns 2j  -> lane j, set e
        gather_pass<N, XMODE>(mm.y, co, lo, vp, x.o, xs + 32 * N, acc);  // odd columns 2j+1 -> lane j, set o
    }
    cp_async_wait<0>();  // drain the (empty) tail groups before exit

    if (row < a.M) {
#pragma unroll
        for (int n = 0; n < N; ++n) atomicAdd(a.Y + (size_t)n * a.M + row, acc[n]);
    }
}

// ---------------------------------------------------------------------------------------------- host
struct Encoded {  // one host-side encoding, shared by all replicas of the same (W, mask)
    std::vector<uint8_t> chunks;
    std::vector<uint32_t> tile_off;
    int M = 0, K = 0, Mp = 0, T = 0, stage = 0;
    double mean_popc = 0, mean_trip = 0;  // per 32-column pass: trip / popc = 1 / lane utilisation
    const void* key = nullptr;
};

static int env_int(const char* name, int dflt) {
    const char* v = getenv(name);
    return v ? atoi(v) : dflt;
}

// Split-K slice count, chosen per N (measured, NOTES.md section 8). N <= 8: short tasks of 1-2 tiles (the
// per-task cost is one x prefetch and N atomics per lane; many short tasks give the best tail balance and,
// on short K, the only way to get enough warps). N >= 16: as many slices as keep the warp count at or below
// the target (default 2048 = one wave of 8 two-warp blocks per SM, also the register limit at N = 32); the
// atomics of S x N x M partials would otherwise dominate (K = 11008, 90%, N = 32: 52 us at S = 16, 68 at S = 172).
// floor, not round: 2048 / 344 row groups (M = 11008) rounded to 6 gave 1032 blocks = a second, nearly empty wave.
// For N >= 16 the "one wave" is computed from the actual residency: the smem ring is sized by the layer's
// largest chunk (real Wanda masks have column structure and chunks up to ~2x the iid mean), and a block
// of WARPS x 2 stages (+ 1 KB reserved) must fit 8x (N = 32 register limit; 12x at N = 16) in 100 KB.
static int choose_split(int Np, int Mp, int T, int stage, int warps) {
    const int forced = env_int("K1_SPLIT", 0);
    if (forced > 0) return std::min(forced, T);
    if (Np <= 8) return T > 64 ? (T + 1) / 2 : T;
    const int G = Mp / ROWS_PER_WARP;
    const int smem_block = warps * 2 * stage + SMEM_SLACK + 1024;
    const int reg_cap = (Np >= 32 ? 8 : 12) * 2 / warps;
    const int resident = std::max(1, std::min(reg_cap, 100 * 1024 / smem_block));
    // 16 warps/SM measured best for the MIO-bound N >= 16 loop (24-32 warps/SM were 3-20% slower); the
    // residency cap only lowers it when the stage is large (M = 11008 at 50%: 6 blocks of 3 stages).
    const int target = std::min(env_int("K1_WARPS_TARGET", 2048), 128 * resident * warps);
    return std::max(1, std::min(target / G, T));
}

static void encode(const half* W, const uint8_t* mask, int M, int K, Encoded& e) {
    if (K % TILE_K) { fprintf(stderr, "k1_rowgather: K must be a multiple of %d (K = %d)\n", TILE_K, K); exit(1); }
    e.M = M; e.K = K; e.Mp = (M + ROW_PAD - 1) / ROW_PAD * ROW_PAD; e.T = K / TILE_K;
    const int G = e.Mp / ROWS_PER_WARP;
    e.tile_off.assign((size_t)G * (e.T + 1), 0u);
    e.chunks.clear();
    e.chunks.reserve((size_t)M * K / 4);  // rough
    const uint16_t* Wu = reinterpret_cast<const uint16_t*>(W);
    double sum_popc = 0, sum_trip = 0;
    size_t npasses = 0;
    int stage = 0;
    std::vector<uint16_t> vals;
    for (int g = 0; g < G; ++g) {
        uint32_t* toff = e.tile_off.data() + (size_t)g * (e.T + 1);
        for (int t = 0; t <= e.T; ++t) {
            toff[t] = (uint32_t)(e.chunks.size() / 16);
            if (t == e.T) break;
            uint32_t masks[2 * ROWS_PER_WARP];
            vals.clear();
            int trip_e = 0, trip_o = 0;
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = g * ROWS_PER_WARP + r;
                uint32_t me = 0, mo = 0;
                if (row < M) {
                    const uint8_t* mk = mask + (size_t)row * K + (size_t)t * TILE_K;
                    const uint16_t* wr = Wu + (size_t)row * K + (size_t)t * TILE_K;
                    for (int par = 0; par < 2; ++par) {  // even-column values first, each set descending
                        int n = 0;
                        for (int j = 31; j >= 0; --j)
                            if (mk[2 * j + par]) { (par ? mo : me) |= 1u << j; vals.push_back(wr[2 * j + par]); ++n; }
                    }
                }
                masks[2 * r] = me;
                masks[2 * r + 1] = mo;
                const int ce = __builtin_popcount(me), co = __builtin_popcount(mo);
                sum_popc += ce + co;
                trip_e = std::max(trip_e, ce);
                trip_o = std::max(trip_o, co);
            }
            sum_trip += trip_e + trip_o;
            npasses += 2;
            const size_t cbytes = (MASK_BYTES + vals.size() * 2 + 15) / 16 * 16;
            stage = std::max(stage, (int)cbytes);
            const size_t base = e.chunks.size();
            e.chunks.resize(base + cbytes, 0);
            memcpy(e.chunks.data() + base, masks, MASK_BYTES);
            memcpy(e.chunks.data() + base + MASK_BYTES, vals.data(), vals.size() * 2);
        }
    }
    e.stage = std::max(stage, 16);
    e.mean_popc = sum_popc / (npasses * ROWS_PER_WARP);
    e.mean_trip = sum_trip / npasses;
}

struct State {  // per-replica device pointers and per-N launch choices (several matrices may be live at once)
    K1Args args;
    int Mp;
    Packed* owner = nullptr;          // to append the per-N boundary tables to p.dev
    const int* bounds_for[6] = {};    // per padded N
    std::vector<uint32_t> tile_off_host;  // host copy of the tile offsets: the slice boundaries are cut from it in prepare()
    int depth_for[6] = {2, 2, 2, 2, 2, 2};  // chosen ring depth per padded N (index log2 N), set in prepare()
    int split_for[6] = {0, 0, 0, 0, 0, 0};  // chosen split-K slice count per padded N, set in prepare()
};

static std::mutex g_mutex;
static Encoded g_cache;  // the harness packs the same (W, mask) R times: encode once, upload R times

struct K1RowGather : Kernel {
    int xmode;
    const char* nm;
    K1RowGather(const char* n, int xm) : xmode(xm), nm(n) {}
    const char* name() const override { return nm; }
    bool supports(int N) const override { return N >= 1 && N <= 32 && (xmode != XMODE_F32 || N <= 8); }
    // Default ("auto") x placement, from the measurements in NOTES.md sections 3-5: the smem LDS.128 gather is
    // 1-5% faster than fp16x2 shuffles at N = 4 and 8 (one LDS.128 per step ~ 7 MIO-cycles vs 4 SHFL = 8) as
    // long as its x tiles do not push the block out of one-wave residency (100 KB smem, 1 KB reserved per
    // block, 8 blocks of 2 warps per SM); otherwise, and for N <= 2 (1 shuffle) and N >= 16 (bank conflicts
    // on 32-64 B rows), fp16x2 shuffles.
    int xmode_for(int Np, int stage) const {
        if (xmode != XMODE_AUTO) return xmode;
        if (Np < 4 || Np > 8) return XMODE_H2;
        const int warps = env_int("K1_WARPS", 2), blocks_needed = (16 + warps - 1) / warps;  // 16 warps per SM
        const size_t smem = (size_t)warps * 2 * stage + SMEM_SLACK + (size_t)warps * TILE_K * Np * 2 + 1024;
        return smem * blocks_needed <= 100 * 1024 ? XMODE_SMEM : XMODE_H2;
    }
    bool zero_y() const override { return true; }

    Packed pack(const half* W, const uint8_t* mask, int M, int K) override {
        std::lock_guard<std::mutex> lk(g_mutex);
        if (g_cache.key != (const void*)W || g_cache.M != M || g_cache.K != K) {
            encode(W, mask, M, K, g_cache);
            g_cache.key = W;
            if (env_int("K1_STATS", 0))
                fprintf(stderr, "[%s] T=%d stage=%d B  per 32-col pass: mean popc %.2f, mean warp trip "
                        "%.2f -> lane utilisation %.1f%%  (%zu chunk bytes, %zu offset bytes)\n", nm, g_cache.T,
                        g_cache.stage, g_cache.mean_popc, g_cache.mean_trip,
                        100.0 * g_cache.mean_popc / g_cache.mean_trip, g_cache.chunks.size(), g_cache.tile_off.size() * 4);
        }
        Packed p;
        State* st = new State();
        st->Mp = g_cache.Mp;
        st->tile_off_host = g_cache.tile_off;
        st->args.chunks = dev_upload(g_cache.chunks, p);
        st->args.tile_off = dev_upload(g_cache.tile_off, p);
        st->args.M = M; st->args.K = K; st->args.S = 0; st->args.T = g_cache.T; st->args.stage = g_cache.stage;
        p.state = st;
        p.bytes = g_cache.chunks.size() + g_cache.tile_off.size() * 4;  // everything the kernel reads besides x
        return p;
    }
    void release(Packed& p) override { delete static_cast<State*>(p.state); p.state = nullptr; }

    static int pad_n(int N) { int n = 1; while (n < N) n <<= 1; return n; }
    static int log2i(int n) { int l = 0; while ((1 << l) < n) ++l; return l; }
    // depth_for / split_for live in State (per packed matrix), see prepare_n().
    // Slice boundaries for S slices per row group. N >= 16 (long slices, one wave): cut each group's chunk
    // stream at equal BYTES so that column-structured real masks do not leave one slice with 20-30% more work
    // than the others. N <= 8 (1-2 tiles per slice): uniform tile boundaries (a byte quota would give 0 or 2
    // tiles to a slice as soon as chunk sizes vary, which cost 3-8% on the real layers).
    static std::vector<int> make_bounds(const Encoded& e, int S, bool equal_bytes) {
        const int G = e.Mp / ROWS_PER_WARP, T = e.T;
        std::vector<int> b((size_t)G * (S + 1));
        for (int g = 0; g < G; ++g) {
            if (!equal_bytes) {
                int* bg = b.data() + (size_t)g * (S + 1);
                for (int s = 0; s <= S; ++s) bg[s] = (int)(((long long)s * T) / S);
                continue;
            }
            const uint32_t* off = e.tile_off.data() + (size_t)g * (T + 1);
            const double total = (double)(off[T] - off[0]);
            int* bg = b.data() + (size_t)g * (S + 1);
            bg[0] = 0;
            int t = 0;
            for (int s = 1; s < S; ++s) {
                const double quota = total * s / S;
                while (t < T && (double)(off[t] - off[0]) < quota) ++t;  // first tile at/after the quota
                bg[s] = t;
            }
            bg[S] = T;
        }
        return b;
    }

    template <int N, int WARPS, int D, int XMODE>
    static size_t smem_bytes(int stage) {
        return (size_t)WARPS * D * stage + SMEM_SLACK + (XMODE == XMODE_SMEM ? (size_t)WARPS * TILE_K * N * 2 : 0);
    }
    // Ring depth. Measured (NOTES.md section 4): D = 2 (one chunk in flight per warp while the other is
    // decoded) is fastest at every sparsity, N and split: 16 warps x 1-2 chunks of 0.8-2.5 KB already keep
    // more than the 4-6 KB per SM that saturate DRAM (microbench/RESULTS.md section 4), deeper rings only add
    // queueing latency and smem (at 50% a 3-deep ring puts the grid into 1.33 waves). K1_DEPTH forces a value.
    template <int N, int WARPS, int XMODE>
    int pick_depth(const State* st) const {
        const int forced = env_int("K1_DEPTH", 0);
        if (forced) return forced;
        (void)st;
        return 2;
    }
    template <int N>
    void prepare_n(State* st) {
        const int warps = env_int("K1_WARPS", 2);
        int d;
        const int xm = xmode_for(N, st->args.stage);
        if (xm == XMODE_F32) { if constexpr (N <= 8) d = warps == 4 ? pick_depth<N, 4, XMODE_F32>(st) : pick_depth<N, 2, XMODE_F32>(st); else d = 2; }
        else if (xm == XMODE_SMEM) d = warps == 4 ? pick_depth<N, 4, XMODE_SMEM>(st) : pick_depth<N, 2, XMODE_SMEM>(st);
        else d = warps == 4 ? pick_depth<N, 4, XMODE_H2>(st) : pick_depth<N, 2, XMODE_H2>(st);
        st->depth_for[log2i(N)] = d;
        st->split_for[log2i(N)] = choose_split(N, st->Mp, st->args.T, st->args.stage, warps);
        {   // slice boundary table for this N (device copy owned by the Packed, freed by the harness)
            Encoded e;  // only Mp, T and tile_off are read by make_bounds
            e.Mp = st->Mp; e.T = st->args.T; e.tile_off = st->tile_off_host;
            std::vector<int> b = make_bounds(e, st->split_for[log2i(N)], N >= 16);
            st->bounds_for[log2i(N)] = dev_upload(b, *st->owner);
        }
        if (env_int("K1_STATS", 0))
            fprintf(stderr, "[%s] N=%d: split %d (%.1f tiles/task), ring depth %d, x mode %d (0 fp16x2 shfl, 1 fp32 shfl, 2 smem)\n",
                    nm, N, st->split_for[log2i(N)], (double)st->args.T / st->split_for[log2i(N)], d, xm);
    }
    void prepare(Packed& p, int N) override {
        State* st = static_cast<State*>(p.state);
        st->owner = &p;
        switch (pad_n(N)) {
            case 1: prepare_n<1>(st); break;
            case 2: prepare_n<2>(st); break;
            case 4: prepare_n<4>(st); break;
            case 8: prepare_n<8>(st); break;
            case 16: prepare_n<16>(st); break;
            default: prepare_n<32>(st); break;
        }
    }

    template <int N, int WARPS, int D, int XMODE>
    void launch_t(const State* st, const half* X, float* Y, cudaStream_t s) const {
        K1Args a = st->args;
        a.X = X; a.Y = Y;
        a.S = st->split_for[log2i(N)];
        a.bounds = st->bounds_for[log2i(N)];
        const size_t smem = smem_bytes<N, WARPS, D, XMODE>(a.stage);
        auto kern = k1_rowgather_kernel<N, WARPS, D, XMODE>;
        static bool configured = false;  // one per instantiation: let the driver give smem its full carveout
        if (!configured) {
            cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            configured = true;
        }
        dim3 grid(st->Mp / (ROWS_PER_WARP * WARPS), a.S);
        kern<<<grid, 32 * WARPS, smem, s>>>(a);
    }
    template <int N, int WARPS, int D>
    void launch_x(const State* st, const half* X, float* Y, cudaStream_t s) const {
        const int xm = xmode_for(N, st->args.stage);
        if (xm == XMODE_F32) { if constexpr (N <= 8) launch_t<N, WARPS, D, XMODE_F32>(st, X, Y, s); }
        else if (xm == XMODE_SMEM) launch_t<N, WARPS, D, XMODE_SMEM>(st, X, Y, s);
        else launch_t<N, WARPS, D, XMODE_H2>(st, X, Y, s);
    }
    template <int N>
    void launch_n(const State* st, const half* X, float* Y, cudaStream_t s) const {
        const int warps = env_int("K1_WARPS", 2), depth = st->depth_for[log2i(N)];
        if (warps == 4) {
            if (depth == 2) launch_x<N, 4, 2>(st, X, Y, s);
            else if (depth == 4) launch_x<N, 4, 4>(st, X, Y, s);
            else launch_x<N, 4, 3>(st, X, Y, s);
        } else {
            if (depth == 2) launch_x<N, 2, 2>(st, X, Y, s);
            else if (depth == 4) launch_x<N, 2, 4>(st, X, Y, s);
            else launch_x<N, 2, 3>(st, X, Y, s);
        }
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        const State* st = static_cast<const State*>(p.state);
        float* y = static_cast<float*>(Y);
        switch (pad_n(N)) {  // N is padded to a power of two; X and Y have 32 rows allocated (plugin.h)
            case 1: launch_n<1>(st, X, y, s); break;
            case 2: launch_n<2>(st, X, y, s); break;
            case 4: launch_n<4>(st, X, y, s); break;
            case 8: launch_n<8>(st, X, y, s); break;
            case 16: launch_n<16>(st, X, y, s); break;
            default: launch_n<32>(st, X, y, s); break;
        }
    }
};

struct K1Auto : K1RowGather { K1Auto() : K1RowGather("k1_rowgather", XMODE_AUTO) {} };
struct K1H2 : K1RowGather { K1H2() : K1RowGather("k1_rowgather_xh2", XMODE_H2) {} };
struct K1F32 : K1RowGather { K1F32() : K1RowGather("k1_rowgather_xf32", XMODE_F32) {} };
struct K1Smem : K1RowGather { K1Smem() : K1RowGather("k1_rowgather_xsmem", XMODE_SMEM) {} };
REGISTER_KERNEL(K1Auto)
REGISTER_KERNEL(K1H2)
REGISTER_KERNEL(K1F32)
REGISTER_KERNEL(K1Smem)

}  // namespace
