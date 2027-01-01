// Benchmark driver: one decode step's weight matmuls of a pruned GPT-2 (48 linear layers), per format.
//
//   1. load      read <prefix>.txt (name M K offset) and <prefix>.bin (dense fp16, zeros included)
//   2. encode    on the CPU: dense -> Tiled-CSL (plain and bank-reordered) and dense -> bitmap
//   3. upload    copy every format to the GPU (several replicas, see below)
//   4. verify    run every kernel on every layer and compare with cuBLAS on the dense matrix
//   5. time      capture all 48 layers in a CUDA graph and replay it; report us per step and GB/s
//
// Replicas: the 4090's L2 is 72 MB, and a heavily pruned GPT-2 would fit in it, which would make
// replays read from L2 instead of DRAM. So each format is copied R times until it spans >= 300 MB and
// the graph walks through all copies, as a model too large for L2 (any real LLM) would.
//
// usage: ./flash_bench weights/gpt2_s30           the pruned GPT-2 written by export_gpt2.py
//        ./flash_bench --synthetic M K sparsity    one random M x K layer, e.g. 4096 11008 0.3 (LLaMA-7B MLP)
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "kernels.cuh"

#define CUDA_CHECK(x)                                                                          \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)
#define CUBLAS_CHECK(x)                                                         \
    do {                                                                        \
        cublasStatus_t s_ = (x);                                                \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "%s:%d %s: cublas status %d\n", __FILE__, __LINE__, #x, (int)s_); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

enum Variant { CUBLAS, DENSE, CSL, CSL_REORDER, BITMAP, EMPTY, NUM_VARIANTS };
static const char* VARIANT_NAME[] = {"cuBLAS (dense)", "ours: dense", "Tiled-CSL (Flash-LLM)",
                                     "Tiled-CSL + reorder", "bitmap", "launch-only floor"};
enum Format { F_DENSE, F_CSL, F_CSL_RO, F_BITMAP, NUM_FORMATS };
static const Format FORMAT_OF[] = {F_DENSE, F_DENSE, F_CSL, F_CSL_RO, F_BITMAP, F_DENSE};

struct HostLayer {
    std::string name;
    int M, K;
    std::vector<uint16_t> w;  // dense fp16 bits, row-major [M][K]
    TiledCSL csl, csl_ro;
    BitmapFmt bm;
    size_t bytes(Format f) const {
        switch (f) {
            case F_DENSE: return w.size() * 2;
            case F_CSL: return csl.bytes();
            case F_CSL_RO: return csl_ro.bytes();
            default: return bm.bytes();
        }
    }
};

struct DevLayer {  // one GPU replica; pointers of formats this replica does not hold stay null
    half* w = nullptr;
    uint32_t *csl_off = nullptr, *csl_nz = nullptr, *ro_off = nullptr, *ro_nz = nullptr;
    uint32_t *bm_bits = nullptr, *bm_off = nullptr;
    half* bm_vals = nullptr;
};

template <class T>
static T* upload(const T* src, size_t n) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
static T* upload(const std::vector<T>& v) { return upload(v.data(), v.size()); }

// ------------------------------------------------------------------------------------------------
// Launch configuration: same grid for all of our kernels, so they differ only in the load step.
// Split K until there are ~4 blocks per SM (GPT-2's 768-row layers alone would give 12 blocks).
// ------------------------------------------------------------------------------------------------
struct Plan {
    int splits, ktiles_per_split;
};
static Plan make_plan(int M, int K, int num_sms) {
    static const int blocks_per_sm = getenv("BLOCKS_PER_SM") ? atoi(getenv("BLOCKS_PER_SM")) : 4;
    const int mt = M / M_TB, kt = K / K_TB;
    int splits = std::max(1, std::min(kt, (blocks_per_sm * num_sms + mt - 1) / mt));
    const int ktps = (kt + splits - 1) / splits;
    splits = (kt + ktps - 1) / ktps;
    return {splits, ktps};
}

template <int NF>
static void launch_ours(Variant v, const DevLayer& d, int M, int K, int N, const half* X, float* Y, Plan p,
                        cudaStream_t s) {
    const dim3 grid(M / M_TB, p.splits, 1);
    switch (v) {
        case DENSE: dense_gemm<NF><<<grid, THREADS, 0, s>>>(d.w, X, Y, M, K, N, p.ktiles_per_split); break;
        case CSL: tiledcsl_spmm<NF><<<grid, THREADS, 0, s>>>(d.csl_nz, d.csl_off, X, Y, M, K, N, p.ktiles_per_split); break;
        case CSL_REORDER: tiledcsl_spmm<NF><<<grid, THREADS, 0, s>>>(d.ro_nz, d.ro_off, X, Y, M, K, N, p.ktiles_per_split); break;
        case BITMAP:
            bitmap_spmm<NF><<<grid, THREADS, 0, s>>>(d.bm_bits, d.bm_off, d.bm_vals, X, Y, M, K, N, p.ktiles_per_split);
            break;
        case EMPTY: empty_kernel<<<grid, THREADS, 0, s>>>(); break;
        default: break;
    }
}

struct Ctx {
    cublasHandle_t cublas;
    cudaStream_t stream;
    int num_sms;
    half* x;                       // activations of up to 32 tokens: [32][K] for any K <= the largest K
    float* y;                      // our kernels' outputs, all layers back to back ([32][M] each)
    half* y_ref;                   // cuBLAS outputs, same layout
    std::vector<size_t> y_off;     // per-layer offset into y / y_ref
};

static void run_layer(const Ctx& c, Variant v, const DevLayer& d, const HostLayer& h, int l, int N) {
    const half* X = c.x;
    if (v == CUBLAS) {
        // Y^T [M x N] (column-major) = W^T(as stored) ... i.e. Y[n][m] = sum_k W[m][k] X[n][k]
        const float one = 1.f, zero = 0.f;
        CUBLAS_CHECK(cublasGemmEx(c.cublas, CUBLAS_OP_T, CUBLAS_OP_N, h.M, N, h.K, &one, d.w, CUDA_R_16F, h.K, X,
                                  CUDA_R_16F, h.K, &zero, c.y_ref + c.y_off[l], CUDA_R_16F, h.M,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return;
    }
    const Plan p = make_plan(h.M, h.K, c.num_sms);
    float* Y = c.y + c.y_off[l];
    if (N <= 8) launch_ours<1>(v, d, h.M, h.K, N, X, Y, p, c.stream);
    else if (N <= 16) launch_ours<2>(v, d, h.M, h.K, N, X, Y, p, c.stream);
    else launch_ours<4>(v, d, h.M, h.K, N, X, Y, p, c.stream);
}

static uint16_t f2h(float f) {
    half h = __float2half(f);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static float h2f(uint16_t u) {
    half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <weights prefix, e.g. weights/gpt2_s30> | --synthetic M K sparsity\n", argv[0]);
        return 1;
    }
    const bool synthetic = std::string(argv[1]) == "--synthetic";
    const std::string prefix = argv[1];

    // ---------------------------------------------------------------- 1. load
    std::vector<HostLayer> layers;
    if (synthetic) {  // one random layer with exactly the requested fraction of zeros
        if (argc < 5) return fprintf(stderr, "--synthetic needs M K sparsity\n"), 1;
        HostLayer h;
        h.name = "synthetic";
        h.M = atoi(argv[2]);
        h.K = atoi(argv[3]);
        h.w.resize((size_t)h.M * h.K);
        std::mt19937 rng(1);
        std::normal_distribution<float> G(0.f, 0.02f);
        for (auto& v : h.w) v = f2h(G(rng) + (G(rng) > 0 ? 1e-3f : -1e-3f));  // no accidental zeros
        std::vector<size_t> idx(h.w.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        for (size_t i = 0; i < (size_t)(atof(argv[4]) * h.w.size()); ++i) h.w[idx[i]] = 0;
        layers.push_back(h);
    } else {
        std::ifstream man(prefix + ".txt");
        std::ifstream bin(prefix + ".bin", std::ios::binary);
        if (!man || !bin) {
            fprintf(stderr, "cannot open %s.txt / %s.bin\n", prefix.c_str(), prefix.c_str());
            return 1;
        }
        HostLayer h;
        size_t offset;
        while (man >> h.name >> h.M >> h.K >> offset) {
            h.w.resize((size_t)h.M * h.K);
            bin.seekg(offset * 2);
            bin.read(reinterpret_cast<char*>(h.w.data()), h.w.size() * 2);
            layers.push_back(h);
        }
    }
    size_t total_w = 0, total_nz = 0;
    for (auto& h : layers) {
        total_w += h.w.size();
        for (uint16_t v : h.w) total_nz += !is_zero(v);
    }
    const double sparsity = 1.0 - (double)total_nz / total_w;

    // ---------------------------------------------------------------- 2. encode (CPU, once)
    for (auto& h : layers) {
        h.csl = encode_tiled_csl(h.w.data(), h.M, h.K, false);
        h.csl_ro = encode_tiled_csl(h.w.data(), h.M, h.K, true);
        h.bm = encode_bitmap(h.w.data(), h.M, h.K);
    }
    size_t fmt_bytes[NUM_FORMATS] = {};
    for (auto& h : layers)
        for (int f = 0; f < NUM_FORMATS; ++f) fmt_bytes[f] += h.bytes((Format)f);

    // ---------------------------------------------------------------- 3. upload
    int dev = 0, num_sms = 0, mem_clock_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    const double peak_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8) / 1e9;

    const size_t target = 300ull << 20;
    int reps[NUM_FORMATS];
    for (int f = 0; f < NUM_FORMATS; ++f) reps[f] = (int)std::max<size_t>(1, (target + fmt_bytes[f] - 1) / fmt_bytes[f]);
    const int max_reps = *std::max_element(reps, reps + NUM_FORMATS);
    std::vector<std::vector<DevLayer>> dev_layers(max_reps, std::vector<DevLayer>(layers.size()));
    for (int r = 0; r < max_reps; ++r)
        for (size_t l = 0; l < layers.size(); ++l) {
            const HostLayer& h = layers[l];
            DevLayer& d = dev_layers[r][l];
            if (r < reps[F_DENSE]) d.w = upload(reinterpret_cast<const half*>(h.w.data()), h.w.size());
            if (r < reps[F_CSL]) d.csl_off = upload(h.csl.tile_off), d.csl_nz = upload(h.csl.nz);
            if (r < reps[F_CSL_RO]) d.ro_off = upload(h.csl_ro.tile_off), d.ro_nz = upload(h.csl_ro.nz);
            if (r < reps[F_BITMAP]) {
                d.bm_bits = upload(h.bm.bits);
                d.bm_off = upload(h.bm.val_off);
                d.bm_vals = upload(reinterpret_cast<const half*>(h.bm.vals.data()), h.bm.vals.size());
            }
        }

    Ctx c;
    c.num_sms = num_sms;
    CUDA_CHECK(cudaStreamCreate(&c.stream));
    CUBLAS_CHECK(cublasCreate(&c.cublas));
    CUBLAS_CHECK(cublasSetStream(c.cublas, c.stream));
    void* ws;
    CUDA_CHECK(cudaMalloc(&ws, 32 << 20));
    CUBLAS_CHECK(cublasSetWorkspace(c.cublas, ws, 32 << 20));  // no allocation during graph capture
    {
        std::mt19937 rng(0);
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        int kmax = 0;
        for (auto& h : layers) kmax = std::max(kmax, h.K);
        std::vector<uint16_t> x((size_t)32 * kmax);
        for (auto& v : x) v = f2h(U(rng));
        c.x = upload(reinterpret_cast<const half*>(x.data()), x.size());
    }
    size_t y_total = 0;
    for (auto& h : layers) c.y_off.push_back(y_total), y_total += (size_t)32 * h.M;
    CUDA_CHECK(cudaMalloc(&c.y, y_total * 4));
    CUDA_CHECK(cudaMalloc(&c.y_ref, y_total * 2));

    printf("GPU: %s, %d SMs, L2 %.0f MB, peak DRAM bandwidth %.0f GB/s\n", prop.name, num_sms,
           prop.l2CacheSize / 1048576.0, peak_gbs);
    if (synthetic)
        printf("Model: one random %d x %d layer, sparsity %.1f%%\n\n", layers[0].M, layers[0].K, 100 * sparsity);
    else
        printf("Model: GPT-2 small, %zu linear layers, %.1fM weights, sparsity %.1f%%\n\n", layers.size(),
               total_w / 1e6, 100 * sparsity);
    printf("%-24s %10s %12s %9s\n", "format (all layers)", "MB", "bits/weight", "replicas");
    for (int f = 0; f < NUM_FORMATS; ++f) {
        static const char* fname[] = {"dense fp16", "Tiled-CSL", "Tiled-CSL + reorder", "bitmap"};
        printf("%-24s %10.1f %12.2f %9d\n", fname[f], fmt_bytes[f] / 1e6, 8.0 * fmt_bytes[f] / total_w, reps[f]);
    }

    const int Ns[] = {1, 8, 16, 32};

    // ---------------------------------------------------------------- 4. verify against cuBLAS
    printf("\nCorrectness: max |ours - cuBLAS| / max |cuBLAS|, worst over all %zu layers\n", layers.size());
    printf("%-24s", "kernel");
    for (int N : Ns) printf("     N=%-4d", N);
    printf("\n");
    std::vector<float> y_host(y_total);
    std::vector<uint16_t> ref_host(y_total);
    bool all_ok = true;
    for (int v = DENSE; v < EMPTY; ++v) {
        printf("%-24s", VARIANT_NAME[v]);
        for (int N : Ns) {
            for (size_t l = 0; l < layers.size(); ++l) run_layer(c, CUBLAS, dev_layers[0][l], layers[l], l, N);
            CUDA_CHECK(cudaMemsetAsync(c.y, 0, y_total * 4, c.stream));
            for (size_t l = 0; l < layers.size(); ++l) run_layer(c, (Variant)v, dev_layers[0][l], layers[l], l, N);
            CUDA_CHECK(cudaStreamSynchronize(c.stream));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(y_host.data(), c.y, y_total * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref_host.data(), c.y_ref, y_total * 2, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (size_t l = 0; l < layers.size(); ++l) {
                double err = 0, scale = 0;
                for (int n = 0; n < N; ++n)
                    for (int m = 0; m < layers[l].M; ++m) {
                        const size_t i = c.y_off[l] + (size_t)n * layers[l].M + m;
                        const double ref = h2f(ref_host[i]);
                        err = std::max(err, std::fabs(y_host[i] - ref));
                        scale = std::max(scale, std::fabs(ref));
                    }
                worst = std::max(worst, err / scale);
            }
            all_ok &= worst < 1e-2;
            printf("   %.1e%s", worst, worst < 1e-2 ? " ok" : " BAD");
        }
        printf("\n");
    }
    if (!all_ok) {
        printf("\nverification failed, not timing\n");
        return 1;
    }

    // ---------------------------------------------------------------- 5. time
    auto time_step_us = [&](Variant v, int N) {
        const int R = reps[FORMAT_OF[v]];
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CUDA_CHECK(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal));
        for (int r = 0; r < R; ++r)
            for (size_t l = 0; l < layers.size(); ++l) run_layer(c, v, dev_layers[r][l], layers[l], l, N);
        CUDA_CHECK(cudaStreamEndCapture(c.stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(ge, c.stream));
        std::vector<float> trials;
        const int iters = 20;
        for (int t = 0; t < 5; ++t) {
            CUDA_CHECK(cudaEventRecord(t0, c.stream));
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ge, c.stream));
            CUDA_CHECK(cudaEventRecord(t1, c.stream));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            trials.push_back(ms * 1000.f / (iters * R));
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        std::sort(trials.begin(), trials.end());
        return trials[trials.size() / 2];  // median, us per step (one pass over all layers)
    };

    printf("\nLatency of one pass over all %zu weight matrices (CUDA graph replay, median of 5)\n", layers.size());
    printf("%-24s", "kernel");
    for (int N : Ns) printf("  %7s %6s %6s", ("N=" + std::to_string(N)).c_str(), "GB/s", "x");
    printf("\n");
    std::vector<std::vector<float>> us(NUM_VARIANTS, std::vector<float>(4));
    for (int v = 0; v < NUM_VARIANTS; ++v)
        for (int i = 0; i < 4; ++i) us[v][i] = time_step_us((Variant)v, Ns[i]);
    for (int v = 0; v < NUM_VARIANTS; ++v) {
        printf("%-24s", VARIANT_NAME[v]);
        for (int i = 0; i < 4; ++i)
            if (v == EMPTY) printf("  %5.0fus %6s %6s", us[v][i], "-", "");
            else printf("  %5.0fus %6.0f %5.2fx", us[v][i], fmt_bytes[FORMAT_OF[v]] / (us[v][i] * 1e3),
                        us[DENSE][i] / us[v][i]);
        printf("\n");
    }
    printf("%-24s", "ideal dense @ peak BW");
    for (int i = 0; i < 4; ++i) printf("  %5.0fus %6.0f %6s", fmt_bytes[F_DENSE] / (peak_gbs * 1e3), peak_gbs, "");
    printf("\n(x = speedup over 'ours: dense', the same kernel reading every weight including the zeros)\n");

    // The split-K kernels accumulate with atomics into a zeroed output. Report what zeroing costs.
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    printf("not included above: zeroing the fp32 outputs of all layers costs");
    for (int N : Ns) {
        size_t bytes = 0;
        for (auto& h : layers) bytes += (size_t)N * h.M * 4;
        CUDA_CHECK(cudaEventRecord(t0, c.stream));
        for (int i = 0; i < 100; ++i) CUDA_CHECK(cudaMemsetAsync(c.y, 0, bytes, c.stream));
        CUDA_CHECK(cudaEventRecord(t1, c.stream));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        printf(" %.1fus (N=%d)", ms * 10.f, N);
    }
    printf("\n");
    return 0;
}
