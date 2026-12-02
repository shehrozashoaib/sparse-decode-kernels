// Baseline: cuBLAS dense fp16 GEMM, fp32 accumulate, fp32 output (cublasGemmEx). Reads every weight.
#include <cublas_v2.h>

#include "../../plugin.h"

struct CublasDense : Kernel {
    cublasHandle_t h = nullptr;
    void* ws = nullptr;
    int M = 0, K = 0;
    const char* name() const override { return "cublas_dense"; }
    Packed pack(const half* W, const uint8_t*, int M_, int K_) override {
        M = M_; K = K_;
        if (!h) {
            cublasCreate(&h);
            CUDA_CHECK(cudaMalloc(&ws, 32 << 20));
            cublasSetWorkspace(h, ws, 32 << 20);  // no allocation inside graph capture
        }
        Packed p;
        p.bytes = (size_t)M * K * 2;
        dev_upload(W, (size_t)M * K, p);
        return p;
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        // Y^T [M x N] col-major = W^T (W stored row-major M x K = col-major K x M, op T) * X^T (col-major K x N)
        const float one = 1.f, zero = 0.f;
        cublasSetStream(h, s);
        cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one, p.dev[0], CUDA_R_16F, K, X,
                                         CUDA_R_16F, K, &zero, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasGemmEx failed: %d\n", (int)st); exit(1); }
    }
};
REGISTER_KERNEL(CublasDense)
