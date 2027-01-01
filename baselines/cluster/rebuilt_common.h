// Rebuilt for the A6000 runs: the original baselines/common/bench_common.h was excluded by .gitignore ("baselines/*/bench_*").
// Written from its use in the drivers and the protocol in baselines/*/NOTES.md: seed 1, N(0, 0.02) fp16 weights with exactly sp% zeros
// at uniformly random positions, U(-1,1) activations, >= 300 MB of replicas, one CUDA event pair per launch, median/p10/p90,
// SM clock from NVML mid-loop, ok = max|err| / max|ref| < 1e-2. The random streams are not guaranteed identical to the original's.
#pragma once
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#undef CUDA_CHECK
#define CUDA_CHECK(x)                                                                                              \
    do {                                                                                                           \
        cudaError_t e_ = (x);                                                                                      \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } \
    } while (0)
#undef CUBLAS_CHECK
#define CUBLAS_CHECK(x)                                                                                            \
    do {                                                                                                           \
        cublasStatus_t e_ = (x);                                                                                   \
        if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s:%d %s: cublas %d\n", __FILE__, __LINE__, #x, (int)e_); exit(1); } \
    } while (0)

namespace bench {
inline float h2f(uint16_t b) { __half h; memcpy(&h, &b, 2); return __half2float(h); }
inline uint16_t f2h(float f) { __half h = __float2half(f); uint16_t b; memcpy(&b, &h, 2); return b; }

inline std::string fmt(const char* f, ...) {
    char buf[1024]; va_list a; va_start(a, f); vsnprintf(buf, sizeof buf, f, a); va_end(a); return buf;
}
inline std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); v.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; }
    return v;
}
inline int replicas_for(size_t bytes) { return (int)std::max<size_t>(2, (300000000 + bytes - 1) / bytes); }

template <class T> T* upload(const T* h, size_t n) {
    void* d; CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(n, 1) * sizeof(T))); CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); return (T*)d;
}
template <class T> T* upload(const std::vector<T>& v) { return upload(v.data(), v.size()); }
inline std::vector<float> download_half(const half* d, size_t n) {
    std::vector<uint16_t> h(n); CUDA_CHECK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> f(n); for (size_t i = 0; i < n; ++i) f[i] = h2f(h[i]); return f;
}
inline std::vector<float> download_float(const float* d, size_t n) {
    std::vector<float> f(n); CUDA_CHECK(cudaMemcpy(f.data(), d, n * 4, cudaMemcpyDeviceToHost)); return f;
}

// ---- weights / activations
struct WeightArgs { std::string dense, mask, tag; };
inline std::string& tag_columns() { static std::string t; return t; }
inline bool parse_weight_arg(int argc, char** argv, int& i, WeightArgs& w) {
    const std::string a = argv[i];
    if (i + 1 >= argc) return false;
    if (a == "--dense") w.dense = argv[++i];
    else if (a == "--mask") w.mask = argv[++i];
    else if (a == "--tag") w.tag = argv[++i], tag_columns() = w.tag;
    else return false;
    return true;
}
template <class T> std::vector<T> read_file(const std::string& p, size_t n) {
    std::vector<T> v(n); FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "cannot read %zu items from %s\n", n, p.c_str()); exit(1); }
    fclose(f); return v;
}
inline std::vector<uint16_t> make_weights(const WeightArgs& wa, int M, int K, int sp) {
    const size_t n = (size_t)M * K;
    if (!wa.dense.empty()) {
        std::vector<uint16_t> w = read_file<uint16_t>(wa.dense, n);
        if (!wa.mask.empty()) { std::vector<uint8_t> m = read_file<uint8_t>(wa.mask, n); for (size_t i = 0; i < n; ++i) if (!m[i]) w[i] = 0; }
        return w;
    }
    std::mt19937_64 g(1); std::normal_distribution<float> nd(0.f, 0.02f); std::uniform_real_distribution<double> u(0, 1);
    std::vector<uint16_t> w(n);
    size_t need = n - n * (size_t)sp / 100;                       // selection sampling: exactly `need` nonzeros, uniform positions
    for (size_t i = 0; i < n; ++i)
        if (u(g) * (double)(n - i) < (double)need) { uint16_t v; do v = f2h(nd(g)); while (!(v & 0x7fff)); w[i] = v; --need; }
    return w;
}
inline size_t count_nnz(const std::vector<uint16_t>& w) { size_t c = 0; for (uint16_t v : w) c += (v & 0x7fff) != 0; return c; }
inline std::vector<uint16_t> gen_acts(int N, int K) {
    std::mt19937_64 g(2); std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> x((size_t)N * K); for (auto& v : x) v = f2h(u(g)); return x;
}

// ---- reference and check: Y[N][M] = X[N][K] W[M][K]^T, fp16 in/out, fp32 accumulate
inline void cublas_ref(cublasHandle_t h, const half* W, const half* X, half* Y, int M, int K, int N) {
    const float one = 1.f, zero = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one, W, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero, Y, CUDA_R_16F, M,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
struct Err { double max_rel, mean_rel; bool ok() const { return max_rel < 1e-2; } };   // NaN compares false -> not ok
inline Err compare(const std::vector<float>& y, const std::vector<float>& r) {
    double me = 0, mr = 0, se = 0, sr = 0; bool bad = false;
    for (size_t i = 0; i < r.size(); ++i) {
        const double e = std::fabs((double)y[i] - r[i]); if (!std::isfinite(e)) bad = true;
        me = std::max(me, e); mr = std::max(mr, (double)std::fabs(r[i])); se += e; sr += std::fabs(r[i]);
    }
    return bad ? Err{INFINITY, INFINITY} : Err{me / mr, se / sr};
}
// Flash-LLM / SpInfer split-K batching: ceil(T/S) tiles per batch, the last one gets ceil(T/S) - padding, which must be positive.
inline bool splitk_valid(int K, int sk) { const int T = K / 64, b = (T + sk - 1) / sk; return sk <= T && b * sk - T < b; }

// ---- timing
struct Clock {
    nvmlDevice_t d; bool on = false;
    void init() {
        char bus[32]; int dev; CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof bus, dev));
        on = nvmlInit() == NVML_SUCCESS && nvmlDeviceGetHandleByPciBusId(bus, &d) == NVML_SUCCESS;
    }
    int sm() const { unsigned c = 0; return on && nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &c) == NVML_SUCCESS ? (int)c : 0; }
};
__global__ inline void l2_read(const uint4* p, size_t n, uint4* sink) {
    uint4 a = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (size_t)blockDim.x) { uint4 v = p[i]; a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w; }
    if (a.x == 0x12345678u && a.y == 0x9abcdef0u) *sink = a;
}
struct L2Flush {
    uint4* p = nullptr; static constexpr size_t B = 256u << 20;
    void init() { CUDA_CHECK(cudaMalloc((void**)&p, B)); CUDA_CHECK(cudaMemset(p, 1, B)); }
    void run(cudaStream_t s) const { l2_read<<<1024, 256, 0, s>>>(p, B / 16, p); }
};
struct Timing { double med, p10, p90; int clk; };
template <class F>
Timing time_launches(F&& f, int R, cudaStream_t s, const Clock& c, int warm, int iters, const L2Flush* fl) {
    int r = 0; cudaEvent_t a, b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    for (int i = 0; i < warm; ++i, r = (r + 1) % R) { if (fl) fl->run(s); f(r); }
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<double> t; int clk = 0;
    for (int i = 0; i < iters; ++i, r = (r + 1) % R) {
        if (fl) fl->run(s);
        CUDA_CHECK(cudaEventRecord(a, s)); f(r); CUDA_CHECK(cudaEventRecord(b, s)); CUDA_CHECK(cudaEventSynchronize(b));
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms * 1e3);
        if (i == iters / 2) clk = c.sm();
    }
    CUDA_CHECK(cudaGetLastError()); cudaEventDestroy(a), cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t[(size_t)(t.size() * 0.1)], t[(size_t)(t.size() * 0.9)], clk};
}
inline void csv_row(const std::string& path, const char* kernel, const char* source, int M, int K, int N, int sp, const Timing& t, size_t bytes, const std::string& notes) {
    FILE* f = fopen(path.c_str(), "a"); if (!f) { perror(path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) fprintf(f, "kernel,source,M,K,N,sparsity,us_median,us_p10,us_p90,format_bits_per_weight,effective_GBps,dense_equiv_GBps,sm_clock_MHz,notes%s\n", tag_columns().empty() ? "" : ",model,layer,method");
    const std::string line = fmt("%s,%s,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.3f,%.1f,%.1f,%d,%s", kernel, source, M, K, N, sp, t.med, t.p10, t.p90, 8.0 * bytes / ((double)M * K),
                                 bytes / t.med / 1e3, (double)M * K * 2 / t.med / 1e3, t.clk, notes.c_str()) + (tag_columns().empty() ? "" : "," + tag_columns());
    fprintf(f, "%s\n", line.c_str()); fclose(f); printf("%s\n", line.c_str()); fflush(stdout);
}
}  // namespace bench
