// Minimal kernel plugin. Copy this directory to kernels/<your_idea>/ (no leading underscore), rename the
// struct and name(), implement pack() and launch(); `make` in harness/ picks it up by glob.
// Conventions (plugin.h): W is M x K row-major fp16 with pruned entries already zero, mask[m*K+k] = 1 kept;
// X is N x K row-major fp16; Y is N x M row-major fp32 (Y[n][m] = sum_k W[m][k] X[n][k]). Both X and Y
// have 32 rows allocated. launch() must only enqueue work on the stream (it is captured in a CUDA graph).
#include "../../harness/plugin.h"

namespace {
__global__ void naive_spmv(const half* __restrict__ W, const half* __restrict__ X, float* __restrict__ Y, int M,
                           int K, int N) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    for (int n = 0; n < N; ++n) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += __half2float(W[(size_t)m * K + k]) * __half2float(X[(size_t)n * K + k]);
        Y[(size_t)n * M + m] = acc;
    }
}

struct Template : Kernel {
    int M = 0, K = 0;
    const char* name() const override { return "template_naive"; }
    bool supports(int N) const override { return N <= 32; }
    // bool supports_mask(const uint8_t* mask, int M, int K) const override;  // e.g. 2:4 only
    // bool zero_y() const override { return true; }                          // if you use split-K atomics
    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        M = M_; K = K_;
        Packed p;
        // Encode your format on the host here, then upload each buffer with dev_upload(vec, p) (-> p.dev[i]).
        dev_upload(W, (size_t)M * K, p);
        p.bytes = (size_t)M * K * 2;  // bytes the kernel reads per forward: drives bits/weight and GB/s
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        naive_spmv<<<(M + 127) / 128, 128, 0, s>>>((const half*)p.dev[0], X, (float*)Y, M, K, N);
    }
};
REGISTER_KERNEL(Template)
}  // namespace
