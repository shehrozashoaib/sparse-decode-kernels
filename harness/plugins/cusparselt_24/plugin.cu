// Baseline: cuSPARSELt 2:4 structured sparsity on the sparse tensor cores (fp16 in, fp32 accumulate,
// fp16 out: cuSPARSELt has no fp32 output for fp16 inputs). Runs only when the mask is 2:4-valid along K.
// Formulation: D [N x M] = X [N x K] (dense A) * W^T (structured B, stored M x K row-major, opB = T),
// all row-major, so D is exactly the harness's Y[n][m]. N is padded up to a multiple of 8 (X and Y
// have 32 rows allocated). The best algorithm is picked once per N with cusparseLtMatmulSearch.
// Bytes = the compressed buffer size (values + 2-bit metadata), about 9 bits/weight.
#include <cusparseLt.h>

#include <map>
#include <tuple>

#include "../../plugin.h"

#define LT_CHECK(x)                                                                            \
    do {                                                                                       \
        cusparseStatus_t s_ = (x);                                                             \
        if (s_ != CUSPARSE_STATUS_SUCCESS) {                                                   \
            fprintf(stderr, "%s:%d %s: cusparseLt status %d\n", __FILE__, __LINE__, #x, (int)s_); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

struct CusparseLt24 : Kernel {
    struct State {
        cusparseLtMatDescriptor_t matB;  // the structured weight matrix (per replica)
        cusparseLtMatDescriptor_t matA, matC;
        cusparseLtMatmulDescriptor_t mm;
        cusparseLtMatmulAlgSelection_t alg;
        cusparseLtMatmulPlan_t plan;
        bool has_plan = false;
        void* ws = nullptr;
        size_t ws_bytes = 0;
        int M = 0, K = 0;  // this matrix's shape (several matrices may be live at once)
    };
    cusparseLtHandle_t h;
    bool init = false;
    int M = 0, K = 0;  // of the last pack(); prepare() reads the shape from the Packed's State
    std::map<std::tuple<int, int, int>, int> best_alg;  // (M, K, N) -> algorithm id found by the search on the first replica

    const char* name() const override { return "cusparselt_24"; }
    bool y_half() const override { return true; }
    bool supports(int N) const override { return N <= 32; }
    bool supports_mask(const uint8_t* mask, int M_, int K_) const override {
        if (M_ % 16 || K_ % 16) return false;
        for (size_t g = 0; g < (size_t)M_ * K_; g += 4)
            if (mask[g] + mask[g + 1] + mask[g + 2] + mask[g + 3] > 2) return false;
        return true;
    }
    static int pad8(int N) { return (N + 7) / 8 * 8; }

    Packed pack(const half* W, const uint8_t*, int M_, int K_) override {
        M = M_; K = K_;
        if (!init) { LT_CHECK(cusparseLtInit(&h)); init = true; }
        State* st = new State;
        st->M = M; st->K = K;
        LT_CHECK(cusparseLtStructuredDescriptorInit(&h, &st->matB, M, K, K, 16, CUDA_R_16F, CUSPARSE_ORDER_ROW,
                                                    CUSPARSELT_SPARSITY_50_PERCENT));
        size_t csize = 0, cbuf = 0;
        LT_CHECK(cusparseLtSpMMACompressedSize2(&h, &st->matB, &csize, &cbuf));
        Packed p;
        p.bytes = csize;
        void* d_comp = dev_alloc(csize, p);  // dev[0]
        half* d_dense; CUDA_CHECK(cudaMalloc(&d_dense, (size_t)M * K * 2));
        void* d_buf; CUDA_CHECK(cudaMalloc(&d_buf, cbuf + 16));
        CUDA_CHECK(cudaMemcpy(d_dense, W, (size_t)M * K * 2, cudaMemcpyHostToDevice));
        LT_CHECK(cusparseLtSpMMACompress2(&h, &st->matB, 0 /*sparse B*/, CUSPARSE_OPERATION_TRANSPOSE, d_dense, d_comp,
                                          d_buf, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_dense));
        CUDA_CHECK(cudaFree(d_buf));
        p.state = st;
        return p;
    }
    void prepare(Packed& p, int N) override {
        State* st = (State*)p.state;
        const int M = st->M, K = st->K;
        const int Np = pad8(N);
        if (st->has_plan) {
            LT_CHECK(cusparseLtMatmulPlanDestroy(&st->plan));
            LT_CHECK(cusparseLtMatDescriptorDestroy(&st->matA));
            LT_CHECK(cusparseLtMatDescriptorDestroy(&st->matC));
        }
        LT_CHECK(cusparseLtDenseDescriptorInit(&h, &st->matA, Np, K, K, 16, CUDA_R_16F, CUSPARSE_ORDER_ROW));
        LT_CHECK(cusparseLtDenseDescriptorInit(&h, &st->matC, Np, M, M, 16, CUDA_R_16F, CUSPARSE_ORDER_ROW));
        LT_CHECK(cusparseLtMatmulDescriptorInit(&h, &st->mm, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE,
                                                &st->matA, &st->matB, &st->matC, &st->matC, CUSPARSE_COMPUTE_32F));
        LT_CHECK(cusparseLtMatmulAlgSelectionInit(&h, &st->alg, &st->mm, CUSPARSELT_MATMUL_ALG_DEFAULT));
        const float one = 1.f, zero = 0.f;
        if (best_alg.count(std::make_tuple(M, K, N))) {
            LT_CHECK(cusparseLtMatmulAlgSetAttribute(&h, &st->alg, CUSPARSELT_MATMUL_ALG_CONFIG_ID, &best_alg[std::make_tuple(M, K, N)], sizeof(int)));
            LT_CHECK(cusparseLtMatmulPlanInit(&h, &st->plan, &st->mm, &st->alg));
            st->has_plan = true;
            size_t need = 0;
            LT_CHECK(cusparseLtMatmulGetWorkspace(&h, &st->plan, &need));
            if (need > st->ws_bytes) { if (st->ws) CUDA_CHECK(cudaFree(st->ws)); CUDA_CHECK(cudaMalloc(&st->ws, need + 16)); st->ws_bytes = need; }
            return;
        }
        // First replica for this N: search over algorithms with scratch X / Y buffers of the right shape.
        LT_CHECK(cusparseLtMatmulPlanInit(&h, &st->plan, &st->mm, &st->alg));
        st->has_plan = true;
        size_t need = 0;
        LT_CHECK(cusparseLtMatmulGetWorkspace(&h, &st->plan, &need));
        if (need > st->ws_bytes) { if (st->ws) CUDA_CHECK(cudaFree(st->ws)); CUDA_CHECK(cudaMalloc(&st->ws, need + 16)); st->ws_bytes = need; }
        half *dX, *dY;
        CUDA_CHECK(cudaMalloc(&dX, (size_t)Np * K * 2));
        CUDA_CHECK(cudaMalloc(&dY, (size_t)Np * M * 2));
        CUDA_CHECK(cudaMemset(dX, 0, (size_t)Np * K * 2));
        cudaStream_t s0 = 0;
        LT_CHECK(cusparseLtMatmulSearch(&h, &st->plan, &one, dX, p.dev[0], &zero, dY, dY, st->ws, &s0, 1));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(dX));
        CUDA_CHECK(cudaFree(dY));
        int id = -1, splitk = -1;
        LT_CHECK(cusparseLtMatmulAlgGetAttribute(&h, &st->alg, CUSPARSELT_MATMUL_ALG_CONFIG_ID, &id, sizeof(int)));
        cusparseLtMatmulAlgGetAttribute(&h, &st->alg, CUSPARSELT_MATMUL_SPLIT_K, &splitk, sizeof(int));
        LT_CHECK(cusparseLtMatmulGetWorkspace(&h, &st->plan, &need));
        if (need > st->ws_bytes) { if (st->ws) CUDA_CHECK(cudaFree(st->ws)); CUDA_CHECK(cudaMalloc(&st->ws, need + 16)); st->ws_bytes = need; }
        best_alg[std::make_tuple(M, K, N)] = id;
        fprintf(stderr, "[cusparselt_24] N=%d (padded %d): search picked alg %d, split-K %d, workspace %zu B\n", N, Np, id, splitk, need);
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        State* st = (State*)p.state;
        const float one = 1.f, zero = 0.f;
        LT_CHECK(cusparseLtMatmul(&h, &st->plan, &one, X, p.dev[0], &zero, Y, Y, st->ws, &s, 1));
    }
    void release(Packed& p) override {
        State* st = (State*)p.state;
        if (st->has_plan) {
            cusparseLtMatmulPlanDestroy(&st->plan);
            cusparseLtMatDescriptorDestroy(&st->matA);
            cusparseLtMatDescriptorDestroy(&st->matC);
        }
        cusparseLtMatDescriptorDestroy(&st->matB);
        if (st->ws) CUDA_CHECK(cudaFree(st->ws));
        delete st;
        p.state = nullptr;
    }
};
REGISTER_KERNEL(CusparseLt24)
