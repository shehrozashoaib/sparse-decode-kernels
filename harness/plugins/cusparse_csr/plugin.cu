// Baseline: cuSPARSE CSR SpMM (cusparseSpMM), fp16 values/activations, fp32 accumulate and output.
// Format bytes = CSR values (2 B) + column indices (4 B) per nonzero + row pointers.
// cuSPARSE's SpMM algorithms differ by 5-10x on these skinny shapes, so prepare() times every CSR
// algorithm once per N on the first replica and keeps the fastest. Descriptors are rebuilt per N because
// cuSPARSE caches per-call analysis inside the sparse-matrix descriptor.
#include <cusparse.h>

#include <map>

#include "../../plugin.h"

#define CUSPARSE_CHECK(x)                                                                             \
    do {                                                                                              \
        cusparseStatus_t s_ = (x);                                                                    \
        if (s_ != CUSPARSE_STATUS_SUCCESS) {                                                          \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cusparseGetErrorString(s_));    \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)

struct CusparseCSR : Kernel {
    struct State {
        int64_t nnz = 0;
        cusparseSpMatDescr_t A = nullptr;
        cusparseDnMatDescr_t B = nullptr, C = nullptr;
        cusparseSpMMAlg_t alg = CUSPARSE_SPMM_ALG_DEFAULT;
        void* ws = nullptr;
        size_t ws_bytes = 0;
    };
    cusparseHandle_t h = nullptr;
    int M = 0, K = 0;
    std::map<int, cusparseSpMMAlg_t> best_alg;  // N -> fastest algorithm (measured on the first replica)
    const char* name() const override { return "cusparse_csr"; }

    Packed pack(const half* W, const uint8_t* mask, int M_, int K_) override {
        M = M_; K = K_;
        if (!h) CUSPARSE_CHECK(cusparseCreate(&h));
        std::vector<int> rowptr(M + 1, 0), col;
        std::vector<uint16_t> val;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k)
                if (mask[(size_t)m * K + k]) {
                    col.push_back(k);
                    val.push_back(reinterpret_cast<const uint16_t*>(W)[(size_t)m * K + k]);
                }
            rowptr[m + 1] = (int)col.size();
        }
        Packed p;
        p.bytes = rowptr.size() * 4 + col.size() * 4 + val.size() * 2;
        dev_upload(rowptr, p);  // dev[0]
        dev_upload(col, p);     // dev[1]
        dev_upload(val, p);     // dev[2]
        State* st = new State;
        st->nnz = (int64_t)col.size();
        p.state = st;
        return p;
    }
    void destroy_descr(State* st) {
        if (st->A) { cusparseDestroySpMat(st->A); cusparseDestroyDnMat(st->B); cusparseDestroyDnMat(st->C); }
        st->A = nullptr;
    }
    // B = X^T: K x N column-major with ld K is exactly X row-major N x K. C = Y^T: M x N col-major, ld M.
    void make_descr(const Packed& p, State* st, int N, const void* X, void* Y) {
        destroy_descr(st);
        CUSPARSE_CHECK(cusparseCreateCsr(&st->A, M, K, st->nnz, p.dev[0], p.dev[1], p.dev[2], CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
        CUSPARSE_CHECK(cusparseCreateDnMat(&st->B, K, N, K, (void*)X, CUDA_R_16F, CUSPARSE_ORDER_COL));
        CUSPARSE_CHECK(cusparseCreateDnMat(&st->C, M, N, M, Y, CUDA_R_32F, CUSPARSE_ORDER_COL));
    }
    void workspace(State* st) {
        const float one = 1.f, zero = 0.f;
        size_t need = 0;
        CUSPARSE_CHECK(cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                               st->A, st->B, &zero, st->C, CUDA_R_32F, st->alg, &need));
        if (need > st->ws_bytes) {
            if (st->ws) CUDA_CHECK(cudaFree(st->ws));
            CUDA_CHECK(cudaMalloc(&st->ws, need + 16));
            st->ws_bytes = need;
        }
    }
    void spmm(State* st, cudaStream_t s) {
        const float one = 1.f, zero = 0.f;
        cusparseSetStream(h, s);
        CUSPARSE_CHECK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, st->A,
                                    st->B, &zero, st->C, CUDA_R_32F, st->alg, st->ws));
    }
    void prepare(Packed& p, int N) override {
        State* st = (State*)p.state;
        if (!best_alg.count(N)) {  // time each algorithm on scratch X / Y, 3 launches each, keep the fastest
            half* X; float* Y;
            CUDA_CHECK(cudaMalloc(&X, (size_t)N * K * 2));
            CUDA_CHECK(cudaMalloc(&Y, (size_t)N * M * 4));
            CUDA_CHECK(cudaMemset(X, 0, (size_t)N * K * 2));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            const cusparseSpMMAlg_t cands[] = {CUSPARSE_SPMM_ALG_DEFAULT, CUSPARSE_SPMM_CSR_ALG1, CUSPARSE_SPMM_CSR_ALG2,
                                               CUSPARSE_SPMM_CSR_ALG3};
            float best = 1e30f;
            for (cusparseSpMMAlg_t a : cands) {
                st->alg = a;
                make_descr(p, st, N, X, Y);
                workspace(st);
                spmm(st, 0);
                CUDA_CHECK(cudaEventRecord(e0, 0));
                for (int i = 0; i < 3; ++i) spmm(st, 0);
                CUDA_CHECK(cudaEventRecord(e1, 0));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                fprintf(stderr, "[cusparse_csr] N=%d alg %d: %.1f us\n", N, (int)a, ms * 1000 / 3);
                if (ms < best) { best = ms; best_alg[N] = a; }
            }
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaFree(X));
            CUDA_CHECK(cudaFree(Y));
        }
        st->alg = best_alg[N];
        make_descr(p, st, N, p.dev[0], p.dev[0]);  // placeholder pointers; launch() sets the real X / Y
        workspace(st);
    }
    void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) override {
        State* st = (State*)p.state;
        CUSPARSE_CHECK(cusparseDnMatSetValues(st->B, (void*)X));
        CUSPARSE_CHECK(cusparseDnMatSetValues(st->C, Y));
        spmm(st, s);
    }
    void release(Packed& p) override {
        State* st = (State*)p.state;
        destroy_descr(st);
        if (st->ws) CUDA_CHECK(cudaFree(st->ws));
        delete st;
        p.state = nullptr;
    }
};
REGISTER_KERNEL(CusparseCSR)
