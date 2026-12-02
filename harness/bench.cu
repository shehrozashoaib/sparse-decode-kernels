// Common benchmark harness: one weight matrix, every registered kernel plugin, correctness + timing.
//
//   bench --synthetic M K sparsity [--pattern iid|row|24|le2of4]      random weights and mask
//   bench --dense W.bin --mask mask.bin --M M --K K             weights/<model>/<layer>.dense.bin + mask
//   options: --N 1,8,16,32   --kernels a,b   --flush   --iters 20   --warmup 5   --replica-mb 300
//            --csv out.csv (append)   --model NAME --layer NAME (labels)   --no-time   --list
//   patterns: iid (Bernoulli), row (exact count per row), tile (exact count per 32-column segment), 24 (2:4)
//
// Protocol (PLAN.md "Measurement protocol"): fp32 reference = cuBLAS SGEMM on the masked fp32 weights;
// pass if max|err| < 1e-2 * max|y|. Timing with CUDA events, 5 warm-ups then >= 20 timed launches,
// L2 defeated either by rotating >= 300 MB of packed replicas (default; all launches captured in one
// CUDA graph) or by reading a 256 MB buffer between individually timed launches (--flush).
// Output: one CSV row per (kernel, N) on stdout; human-readable log on stderr.
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>

#include "plugin.h"

#define CUBLAS_CHECK(x)                                                                           \
    do {                                                                                          \
        cublasStatus_t s_ = (x);                                                                  \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                        \
            fprintf(stderr, "%s:%d %s: cublas status %d\n", __FILE__, __LINE__, #x, (int)s_);     \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

static std::vector<Kernel*>& registry() {
    static std::vector<Kernel*> r;
    return r;
}
void register_kernel(Kernel* k) { registry().push_back(k); }

constexpr int MAX_N = 32;  // X and Y are allocated for 32 tokens whatever N is (see plugin.h)

// ------------------------------------------------------------------------------------------------
// small helpers
// ------------------------------------------------------------------------------------------------
static uint16_t f2h(float f) { half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { half h; memcpy(&h, &u, 2); return __half2float(h); }

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    for (size_t i = 0, j; i < s.size(); i = j + 1) {
        j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        v.push_back(atoi(s.substr(i, j - i).c_str()));
    }
    return v;
}
static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    for (size_t i = 0, j; i < s.size(); i = j + 1) {
        j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        v.push_back(s.substr(i, j - i));
    }
    return v;
}
static void read_file(const std::string& path, void* dst, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    f.seekg(0, std::ios::end);
    if ((size_t)f.tellg() != bytes) {
        fprintf(stderr, "%s: expected %zu bytes, has %zu\n", path.c_str(), bytes, (size_t)f.tellg());
        exit(1);
    }
    f.seekg(0);
    f.read(reinterpret_cast<char*>(dst), bytes);
}
static int sm_clock_mhz() {  // current SM clock from nvidia-smi (the GPU should be busy or just done)
    FILE* p = popen("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return -1;
    int mhz = -1;
    if (fscanf(p, "%d", &mhz) != 1) mhz = -1;
    pclose(p);
    return mhz;
}
static float percentile(std::vector<float> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(q * v.size()))];
}

__global__ void h2f_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = __half2float(src[i]);
}
// Reads the whole flush buffer (256 MB) so nothing of the previous launch survives in L2. Read-only on
// purpose: dirty lines written back during the next kernel would inflate its time.
__global__ void flush_kernel(const uint4* __restrict__ buf, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = buf[i];  // plain loads: streaming (__ldcs) loads are evict-first and leave L2 partly warm
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;  // practically never true; keeps the loads alive
}

// ------------------------------------------------------------------------------------------------
// synthetic masks
// ------------------------------------------------------------------------------------------------
static void make_mask(std::vector<uint8_t>& mask, const std::vector<uint16_t>& W, int M, int K, double sparsity,
                      const std::string& pattern, std::mt19937& rng) {
    mask.assign((size_t)M * K, 1);
    if (pattern == "iid") {  // every weight pruned independently with probability `sparsity`
        std::bernoulli_distribution B(sparsity);
        for (auto& m : mask) m = B(rng) ? 0 : 1;
    } else if (pattern == "row") {  // every row has exactly round((1 - sparsity) K) nonzeros
        const int keep = (int)std::lround((1.0 - sparsity) * K);
        std::vector<int> idx(K);
        for (int r = 0; r < M; ++r) {
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), rng);
            uint8_t* row = mask.data() + (size_t)r * K;
            std::fill(row, row + K, 0);
            for (int i = 0; i < keep; ++i) row[idx[i]] = 1;
        }
    } else if (pattern == "tile") {  // every row keeps floor/ceil((1 - sparsity) 32) per 32-column segment,
        // row total = round((1 - sparsity) K): the tile-balanced "n:32" mask of ideas/MECHANISMS.md M11
        const int T = K / 32, keep_row = (int)std::lround((1.0 - sparsity) * K);
        const int base = keep_row / T, extra = keep_row - base * T;  // `extra` segments get base + 1
        std::vector<int> seg(T), pos(32);
        for (int r = 0; r < M; ++r) {
            std::iota(seg.begin(), seg.end(), 0);
            std::shuffle(seg.begin(), seg.end(), rng);
            uint8_t* row = mask.data() + (size_t)r * K;
            std::fill(row, row + K, 0);
            for (int t = 0; t < T; ++t) {
                const int keep = base + (seg[t] < extra ? 1 : 0);
                std::iota(pos.begin(), pos.end(), 0);
                std::shuffle(pos.begin(), pos.end(), rng);
                for (int i = 0; i < keep; ++i) row[t * 32 + pos[i]] = 1;
            }
        }
    } else if (pattern == "24") {  // 2 of every 4 consecutive weights along K kept (sparsity = 50%)
        for (size_t g = 0; g < mask.size(); g += 4) {
            int a = rng() % 4, b = rng() % 3;
            if (b >= a) ++b;
            mask[g] = mask[g + 1] = mask[g + 2] = mask[g + 3] = 0;
            mask[g + a] = mask[g + b] = 1;
        }
    } else if (pattern == "le2of4") {  // iid, then each aligned group of 4 along K keeps at most 2 (the
        std::bernoulli_distribution B(sparsity);  // smallest |W| of an over-full group are dropped)
        for (auto& m : mask) m = B(rng) ? 0 : 1;
        for (size_t g = 0; g < mask.size(); g += 4)
            while (mask[g] + mask[g + 1] + mask[g + 2] + mask[g + 3] > 2) {
                int drop = -1; float best = 0;
                for (int i = 0; i < 4; ++i)
                    if (mask[g + i]) { const float a = std::fabs(h2f(W[g + i])); if (drop < 0 || a < best) { drop = i; best = a; } }
                mask[g + drop] = 0;
            }
    } else {
        fprintf(stderr, "unknown pattern %s (iid|row|tile|24|le2of4)\n", pattern.c_str());
        exit(1);
    }
}

// ------------------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string dense_path, mask_path, model = "synthetic", layer = "synthetic", pattern = "iid", csv_path;
    std::string kernel_filter;
    int M = 0, K = 0, iters = 20, warmup = 5, replica_mb = 300, seed = 1;
    double sparsity = -1;
    bool synthetic = false, flush = false, do_time = true;
    std::vector<int> Ns = {1, 8, 16, 32};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return std::string(argv[i]); };
        if (a == "--synthetic") { synthetic = true; M = atoi(argv[++i]); K = atoi(argv[++i]); sparsity = atof(argv[++i]); }
        else if (a == "--pattern") pattern = next();
        else if (a == "--dense") dense_path = next();
        else if (a == "--mask") mask_path = next();
        else if (a == "--M") M = atoi(next().c_str());
        else if (a == "--K") K = atoi(next().c_str());
        else if (a == "--N") Ns = parse_list(next());
        else if (a == "--kernels") kernel_filter = next();
        else if (a == "--flush") flush = true;
        else if (a == "--iters") iters = atoi(next().c_str());
        else if (a == "--warmup") warmup = atoi(next().c_str());
        else if (a == "--replica-mb") replica_mb = atoi(next().c_str());
        else if (a == "--csv") csv_path = next();
        else if (a == "--model") model = next();
        else if (a == "--layer") layer = next();
        else if (a == "--seed") seed = atoi(next().c_str());
        else if (a == "--no-time") do_time = false;
        else if (a == "--list") { for (Kernel* k : registry()) printf("%s\n", k->name()); return 0; }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (M <= 0 || K <= 0 || (!synthetic && dense_path.empty())) {
        fprintf(stderr, "usage: bench --synthetic M K sparsity [--pattern iid|row|24|le2of4] | --dense W.bin --mask m.bin --M M --K K\n");
        return 1;
    }
    if (pattern == "24") sparsity = 0.5;

    // ---------------------------------------------------------------- weights and mask (host)
    const size_t MK = (size_t)M * K;
    std::vector<uint16_t> W(MK);
    std::vector<uint8_t> mask;
    std::mt19937 rng(seed);
    if (synthetic) {
        std::normal_distribution<float> G(0.f, 0.02f);
        for (auto& v : W) v = f2h(G(rng));
        make_mask(mask, W, M, K, sparsity, pattern, rng);
    } else {
        read_file(dense_path, W.data(), MK * 2);
        if (mask_path.empty() || mask_path == "none") mask.assign(MK, 1);
        else { mask.resize(MK); read_file(mask_path, mask.data(), MK); }
    }
    size_t nnz = 0;
    for (size_t i = 0; i < MK; ++i) {
        if (!mask[i]) W[i] = 0;
        nnz += mask[i] != 0;
    }
    const double sparsity_actual = 1.0 - (double)nnz / MK;
    fprintf(stderr, "W %d x %d, %s/%s, sparsity %.4f (%s)\n", M, K, model.c_str(), layer.c_str(), sparsity_actual,
            synthetic ? pattern.c_str() : "file");

    // ---------------------------------------------------------------- device setup
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    std::vector<uint16_t> Xh((size_t)MAX_N * K);
    {
        std::normal_distribution<float> G(0.f, 1.f);
        for (auto& v : Xh) v = f2h(G(rng));
    }
    Packed scratch;  // buffers owned by the harness, freed at exit
    half* X = dev_upload(reinterpret_cast<const half*>(Xh.data()), Xh.size(), scratch);
    float* Y = (float*)dev_alloc((size_t)MAX_N * M * 4, scratch);
    half* Yh = (half*)dev_alloc((size_t)MAX_N * M * 2, scratch);
    float* Yref = (float*)dev_alloc((size_t)MAX_N * M * 4, scratch);
    // fp32 reference for all 32 tokens: Y^T[M x N] = W^T * X^T (column-major view, see plugin.h)
    auto make_ref = [&](const uint16_t* Wsrc, std::vector<float>& out) {
        half* Wd; CUDA_CHECK(cudaMalloc(&Wd, MK * 2));
        CUDA_CHECK(cudaMemcpy(Wd, Wsrc, MK * 2, cudaMemcpyHostToDevice));
        float* Wf; CUDA_CHECK(cudaMalloc(&Wf, MK * 4));
        float* Xf; CUDA_CHECK(cudaMalloc(&Xf, Xh.size() * 4));
        h2f_kernel<<<1024, 256, 0, stream>>>(Wd, Wf, MK);
        h2f_kernel<<<256, 256, 0, stream>>>(X, Xf, Xh.size());
        const float one = 1.f, zero = 0.f;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, MAX_N, K, &one, Wf, K, Xf, K, &zero, Yref, M));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(Wf));
        CUDA_CHECK(cudaFree(Xf));
        CUDA_CHECK(cudaFree(Wd));
        out.resize((size_t)MAX_N * M);
        CUDA_CHECK(cudaMemcpy(out.data(), Yref, out.size() * 4, cudaMemcpyDeviceToHost));
    };
    std::vector<float> yref, yref_k, yout((size_t)MAX_N * M);
    std::vector<uint16_t> youth((size_t)MAX_N * M), Weff;
    make_ref(W.data(), yref);

    uint4* flush_buf = nullptr;
    unsigned* flush_out = nullptr;
    const size_t flush_n = (256ull << 20) / 16;
    if (flush) {
        flush_buf = (uint4*)dev_alloc(flush_n * 16, scratch);
        CUDA_CHECK(cudaMemset(flush_buf, 1, flush_n * 16));
        flush_out = (unsigned*)dev_alloc(16, scratch);
    }

    // ---------------------------------------------------------------- kernel selection
    std::vector<Kernel*> kernels = registry();
    std::sort(kernels.begin(), kernels.end(), [](Kernel* a, Kernel* b) { return strcmp(a->name(), b->name()) < 0; });
    Kernel* cublas_k = nullptr;
    for (Kernel* k : kernels) if (!strcmp(k->name(), "cublas_dense")) cublas_k = k;
    std::vector<Kernel*> selected;
    if (cublas_k) selected.push_back(cublas_k);  // always timed: it is the speedup baseline
    for (Kernel* k : kernels) {
        if (k == cublas_k) continue;
        bool want = kernel_filter.empty();
        for (const std::string& f : split(kernel_filter)) want |= f == k->name();
        if (want) selected.push_back(k);
    }
    bool emit_cublas = kernel_filter.empty();
    for (const std::string& f : split(kernel_filter)) emit_cublas |= f == "cublas_dense";

    // ---------------------------------------------------------------- CSV
    FILE* csv = nullptr;
    const char* header =
        "kernel,model,layer,M,K,N,sparsity_actual,bits_per_weight,us_median,us_p10,us_p90,effective_GBps,"
        "dense_equiv_GBps,speedup_vs_cublas,max_rel_err,mean_rel_err,max_abs_err,sm_clock_MHz,sm_clock_after_MHz,"
        "pass,mode,replicas,quant_rel_err\n";
    if (!csv_path.empty()) {
        std::ifstream probe(csv_path);
        const bool empty = !probe || probe.peek() == std::ifstream::traits_type::eof();
        probe.close();
        csv = fopen(csv_path.c_str(), "a");
        if (!csv) { fprintf(stderr, "cannot open %s\n", csv_path.c_str()); return 1; }
        if (empty) fputs(header, csv);
    }
    fputs(header, stdout);

    std::map<int, float> cublas_us;  // N -> median us of cublas_dense
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const int sms_warm = sm_clock_mhz();  // reference: clock while loading (likely idle)
    fprintf(stderr, "SM clock at start: %d MHz\n", sms_warm);

    // ---------------------------------------------------------------- per kernel
    for (Kernel* k : selected) {
        if (!k->supports_mask(mask.data(), M, K)) {
            fprintf(stderr, "[%s] skipped: mask pattern not supported\n", k->name());
            continue;
        }
        const bool half_out = k->y_half();
        void* Yk = half_out ? (void*)Yh : (void*)Y;
        const size_t ybytes = (size_t)MAX_N * M * (half_out ? 2 : 4);

        std::vector<Packed> reps;
        reps.push_back(k->pack(reinterpret_cast<const half*>(W.data()), mask.data(), M, K));
        CUDA_CHECK(cudaDeviceSynchronize());
        const size_t bytes = reps[0].bytes;
        const double bpw = 8.0 * bytes / MK;
        int R = 1;
        if (do_time && !flush) {
            R = (int)std::max<size_t>(1, ((size_t)replica_mb << 20) / std::max<size_t>(bytes, 1) + 1);
            if (R > 4096) { fprintf(stderr, "[%s] format too small, capping replicas at 4096\n", k->name()); R = 4096; }
            for (int r = 1; r < R; ++r) reps.push_back(k->pack(reinterpret_cast<const half*>(W.data()), mask.data(), M, K));
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        fprintf(stderr, "[%s] %.2f MB packed, %.2f bits/weight, %d replica(s)\n", k->name(), bytes / 1e6, bpw, R);
        // lossy formats: correctness against the reference of the weights the kernel really uses
        const float* yr = yref.data();
        double quant_rel = 0;
        Weff.assign(MK, 0);
        if (k->effective_weights(reps[0], M, K, reinterpret_cast<half*>(Weff.data()))) {
            make_ref(Weff.data(), yref_k);
            yr = yref_k.data();
            double mx = 0, mr = 0;
            for (size_t i = 0; i < yref.size(); ++i) { mx = std::max(mx, (double)std::fabs(yref_k[i] - yref[i])); mr = std::max(mr, (double)std::fabs(yref[i])); }
            quant_rel = mx / std::max(mr, 1e-30);
            fprintf(stderr, "[%s] lossy format: quantisation error max|y_q - y| / max|y| = %.3e (checked against y_q)\n", k->name(), quant_rel);
        }

        for (int N : Ns) {
            if (N > MAX_N || !k->supports(N)) {
                fprintf(stderr, "[%s] N=%d unsupported\n", k->name(), N);
                continue;
            }
            for (auto& p : reps) k->prepare(p, N);
            CUDA_CHECK(cudaDeviceSynchronize());

            // ---- correctness (replica 0)
            CUDA_CHECK(cudaMemsetAsync(Yk, 0, ybytes, stream));
            k->launch(reps[0], X, N, Yk, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGetLastError());
            if (half_out) {
                CUDA_CHECK(cudaMemcpy(youth.data(), Yh, (size_t)N * M * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < (size_t)N * M; ++i) yout[i] = h2f(youth[i]);
            } else {
                CUDA_CHECK(cudaMemcpy(yout.data(), Y, (size_t)N * M * 4, cudaMemcpyDeviceToHost));
            }
            double max_abs = 0, max_ref = 0, sum_abs = 0, sum_ref = 0;
            for (size_t i = 0; i < (size_t)N * M; ++i) {
                const double e = std::fabs((double)yout[i] - yr[i]);
                max_abs = std::max(max_abs, e);
                max_ref = std::max(max_ref, (double)std::fabs(yr[i]));
                sum_abs += e;
                sum_ref += std::fabs(yr[i]);
            }
            const double max_rel = max_abs / std::max(max_ref, 1e-30), mean_rel = sum_abs / std::max(sum_ref, 1e-30);
            const bool pass = std::isfinite(max_rel) && max_rel < 1e-2;

            // ---- timing
            float med = NAN, p10 = NAN, p90 = NAN;
            int clk0 = -1, clk1 = -1;
            if (do_time) {
                std::vector<float> samples;
                static const bool skip_zero = getenv("HARNESS_SKIP_ZERO");  // diagnostic: kernel-only time (wrong Y)
                auto one_launch = [&](const Packed& p) {
                    if (k->zero_y() && !skip_zero) CUDA_CHECK(cudaMemsetAsync(Yk, 0, (size_t)N * M * (half_out ? 2 : 4), stream));
                    k->launch(p, X, N, Yk, stream);
                };
                if (flush) {  // individually timed launches, 256 MB read in between
                    for (int it = 0; it < warmup + iters; ++it) {
                        flush_kernel<<<1024, 256, 0, stream>>>(flush_buf, flush_n, flush_out);
                        CUDA_CHECK(cudaEventRecord(e0, stream));
                        one_launch(reps[0]);
                        CUDA_CHECK(cudaEventRecord(e1, stream));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        if (it == warmup - 1) clk0 = sm_clock_mhz();
                        float ms;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                        if (it >= warmup) samples.push_back(ms * 1000.f);
                    }
                } else {  // one pass over all replicas per sample, captured in a CUDA graph if possible
                    cudaGraphExec_t ge = nullptr;
                    if (k->graph_safe()) {
                        cudaGraph_t g;
                        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                        for (int r = 0; r < R; ++r) one_launch(reps[r]);
                        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
                        CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    auto pass_all = [&]() {
                        if (ge) CUDA_CHECK(cudaGraphLaunch(ge, stream));
                        else for (int r = 0; r < R; ++r) one_launch(reps[r]);
                    };
                    for (int it = 0; it < warmup; ++it) pass_all();
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    clk0 = sm_clock_mhz();
                    for (int it = 0; it < iters; ++it) {
                        CUDA_CHECK(cudaEventRecord(e0, stream));
                        pass_all();
                        CUDA_CHECK(cudaEventRecord(e1, stream));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        float ms;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                        samples.push_back(ms * 1000.f / R);
                    }
                    if (ge) CUDA_CHECK(cudaGraphExecDestroy(ge));
                }
                CUDA_CHECK(cudaGetLastError());
                clk1 = sm_clock_mhz();
                med = percentile(samples, 0.5);
                p10 = percentile(samples, 0.1);
                p90 = percentile(samples, 0.9);
                if (k == cublas_k) cublas_us[N] = med;
            }
            const double eff_gbs = bytes / (med * 1e3), dense_gbs = (MK * 2.0) / (med * 1e3);
            const double speedup = cublas_us.count(N) ? cublas_us[N] / med : NAN;
            fprintf(stderr, "[%s] N=%2d  %8.2f us (p10 %.2f, p90 %.2f)  %6.0f GB/s eff  %6.0f GB/s dense-eq  %5.2fx cuBLAS"
                    "  max_rel %.2e mean_rel %.2e  %s  clk %d/%d\n",
                    k->name(), N, med, p10, p90, eff_gbs, dense_gbs, speedup, max_rel, mean_rel, pass ? "ok" : "FAIL", clk0, clk1);
            if (k == cublas_k && !emit_cublas) continue;
            char row[1024];
            snprintf(row, sizeof row, "%s,%s,%s,%d,%d,%d,%.6f,%.4f,%.3f,%.3f,%.3f,%.1f,%.1f,%.4f,%.3e,%.3e,%.3e,%d,%d,%d,%s,%d,%.3e\n",
                     k->name(), model.c_str(), layer.c_str(), M, K, N, sparsity_actual, bpw, med, p10, p90, eff_gbs,
                     dense_gbs, speedup, max_rel, mean_rel, max_abs, clk0, clk1, pass ? 1 : 0, flush ? "flush" : "replicas", R, quant_rel);
            fputs(row, stdout);
            fflush(stdout);
            if (csv) { fputs(row, csv); fflush(csv); }
        }
        for (auto& p : reps) {
            k->release(p);
            for (void* d : p.dev) CUDA_CHECK(cudaFree(d));
        }
    }
    if (csv) fclose(csv);
    for (void* d : scratch.dev) CUDA_CHECK(cudaFree(d));
    CUBLAS_CHECK(cublasDestroy(cublas));
    return 0;
}
