// cuSPARSE CSR SpMM baseline (fp16 values/activations, fp32 compute, fp16 output), cold L2.
// Written by us as a harness; the kernels are NVIDIA's (cuSPARSE 12.3 from the CUDA 12.4 toolkit).
//
//   bench_cusparse M K sparsity_pct N1,N2,.. out.csv [--iters 50] [--flush]
//
// Algorithms: CUSPARSE_SPMM_ALG_DEFAULT, CUSPARSE_SPMM_CSR_ALG1, CSR_ALG2, CSR_ALG3 (ALG3 after cusparseSpMM_preprocess,
// which is not timed). For N=1 also cusparseSpMV (ALG_DEFAULT). B = X as K x N column-major (= X[N][K]), C = M x N
// column-major (= Y[N][M]), the same layout as the other drivers. CSR = int32 rowptr + int32 colind + fp16 values.
#include <cusparse.h>

#include "bench_common.h"

using namespace bench;

#define CUSPARSE_CHECK(x)                                                                             \
    do {                                                                                              \
        cusparseStatus_t s_ = (x);                                                                    \
        if (s_ != CUSPARSE_STATUS_SUCCESS) {                                                          \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cusparseGetErrorString(s_));   \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s M K sparsity_pct N1,N2,.. out.csv [--iters n] [--flush]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    const std::string csv = argv[5];
    int iters = 50;
    bool use_flush = false;
    WeightArgs wa;
    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (parse_weight_arg(argc, argv, i, wa)) continue;
        if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--flush") use_flush = true;
    }
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    cublasHandle_t cb;
    CUBLAS_CHECK(cublasCreate(&cb));
    CUBLAS_CHECK(cublasSetStream(cb, s));
    cusparseHandle_t cs;
    CUSPARSE_CHECK(cusparseCreate(&cs));
    CUSPARSE_CHECK(cusparseSetStream(cs, s));
    Clock clk;
    clk.init();
    L2Flush flush;
    if (use_flush) flush.init();
    const L2Flush* fl = use_flush ? &flush : nullptr;

    printf("cuSPARSE CSR: M=%d K=%d sparsity=%d%%\n", M, K, sp);
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    // CSR on the host
    std::vector<int> rowptr(M + 1, 0), colind;
    std::vector<uint16_t> vals;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            const uint16_t v = w[(size_t)i * K + j];
            if (v & 0x7fff) colind.push_back(j), vals.push_back(v);
        }
        rowptr[i + 1] = (int)colind.size();
    }
    const size_t nnz = vals.size();
    const size_t bytes = nnz * 6 + (size_t)(M + 1) * 4;
    const int R = replicas_for(bytes);
    printf("nnz = %zu, CSR %.1f MB = %.2f bits/weight, %d replicas\n", nnz, bytes / 1e6, 8.0 * bytes / ((double)M * K), R);

    const std::vector<uint16_t> x = gen_acts(32, K);
    half* dX = upload(reinterpret_cast<const half*>(x.data()), x.size());
    half* dW = upload(reinterpret_cast<const half*>(w.data()), w.size());
    half *dYref, *dY;
    CUDA_CHECK(cudaMalloc(&dYref, (size_t)32 * M * 2));
    CUDA_CHECK(cudaMalloc(&dY, (size_t)32 * M * 2));

    struct CsrDev { int* rp; int* ci; half* v; };
    std::vector<CsrDev> csr(R);
    for (int r = 0; r < R; ++r)
        csr[r] = {upload(rowptr), upload(colind), upload(reinterpret_cast<const half*>(vals.data()), nnz)};
    // Fresh descriptors for every algorithm: cuSPARSE keeps algorithm state inside the descriptors and reusing one set
    // across algorithms (ALG_DEFAULT, then ALG1, ...) produced wrong results at N = 1 for some shapes (see NOTES.md).
    std::vector<cusparseSpMatDescr_t> matA(R);
    auto make_matA = [&]() {
        for (int r = 0; r < R; ++r)
            CUSPARSE_CHECK(cusparseCreateCsr(&matA[r], M, K, (int64_t)nnz, csr[r].rp, csr[r].ci, csr[r].v, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    };
    auto free_matA = [&]() {
        for (int r = 0; r < R; ++r) CUSPARSE_CHECK(cusparseDestroySpMat(matA[r]));
    };
    const float one = 1.f, zero = 0.f;
    struct Alg {
        cusparseSpMMAlg_t alg;
        const char* name;
    };
    const Alg algs[] = {{CUSPARSE_SPMM_ALG_DEFAULT, "cusparse_csr_default"},
                        {CUSPARSE_SPMM_CSR_ALG1, "cusparse_csr_alg1"},
                        {CUSPARSE_SPMM_CSR_ALG2, "cusparse_csr_alg2"},
                        {CUSPARSE_SPMM_CSR_ALG3, "cusparse_csr_alg3"}};

    for (int N : Ns) {
        cublas_ref(cb, dW, dX, dYref, M, K, N);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const std::vector<float> ref = download_half(dYref, (size_t)N * M);
        const char* only = getenv("CUSPARSE_ALGS");  // diagnostics: comma list of kernel names to run
        for (const Alg& a : algs) {
            if (only && !strstr(only, a.name)) continue;
            make_matA();
            cusparseDnMatDescr_t matB, matC;
            CUSPARSE_CHECK(cusparseCreateDnMat(&matB, K, N, K, dX, CUDA_R_16F, CUSPARSE_ORDER_COL));
            CUSPARSE_CHECK(cusparseCreateDnMat(&matC, M, N, M, dY, CUDA_R_16F, CUSPARSE_ORDER_COL));
            size_t bufsz = 0;
            cusparseStatus_t st = cusparseSpMM_bufferSize(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                                          matA[0], matB, &zero, matC, CUDA_R_32F, a.alg, &bufsz);
            if (st != CUSPARSE_STATUS_SUCCESS) {
                printf("%s N=%d: bufferSize -> %s (unsupported for this type combination); skipped\n", a.name, N, cusparseGetErrorString(st));
                free_matA(), cusparseDestroyDnMat(matB), cusparseDestroyDnMat(matC);
                continue;
            }
            void* buf = nullptr;
            CUDA_CHECK(cudaMalloc(&buf, std::max<size_t>(bufsz, getenv("CUSPARSE_BIGBUF") ? (64u << 20) : 16)));
            // ALG3 (and harmlessly the others) may want a preprocess step; it is per-matrix, so run it for every replica, untimed.
            bool pre_ok = true;
            const bool do_pre = a.alg == CUSPARSE_SPMM_CSR_ALG3 && !getenv("CUSPARSE_NO_PREPROCESS");  // documented for ALG3 only
            for (int r = 0; r < R && do_pre; ++r) {
                st = cusparseSpMM_preprocess(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA[r], matB,
                                             &zero, matC, CUDA_R_32F, a.alg, buf);
                if (st != CUSPARSE_STATUS_SUCCESS) {
                    pre_ok = false;
                    break;
                }
            }
            auto launch = [&](int r) {
                cusparseStatus_t e = cusparseSpMM(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA[r], matB,
                                                  &zero, matC, CUDA_R_32F, a.alg, buf);
                if (e != CUSPARSE_STATUS_SUCCESS) {
                    fprintf(stderr, "cusparseSpMM(%s) failed: %s\n", a.name, cusparseGetErrorString(e));
                    exit(1);
                }
            };
            CUDA_CHECK(cudaMemsetAsync(dY, 0, (size_t)N * M * 2, s));
            st = cusparseSpMM(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA[0], matB, &zero, matC,
                              CUDA_R_32F, a.alg, buf);
            if (st != CUSPARSE_STATUS_SUCCESS) {
                printf("%s N=%d: SpMM -> %s; skipped\n", a.name, N, cusparseGetErrorString(st));
                CUDA_CHECK(cudaFree(buf));
                free_matA(), cusparseDestroyDnMat(matB), cusparseDestroyDnMat(matC);
                continue;
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            const Err err = compare(download_half(dY, (size_t)N * M), ref);
            Timing t = time_launches(launch, R, s, clk, 5, iters, fl);
            csv_row(csv, a.name, "official", M, K, N, sp, t, bytes,
                    fmt("max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d;buffer=%zuB;preprocess=%d%s", err.max_rel, err.mean_rel, R,
                        bufsz, (int)pre_ok, err.ok() ? "" : ";WRONG"));
            CUDA_CHECK(cudaFree(buf));
            free_matA(), cusparseDestroyDnMat(matB), cusparseDestroyDnMat(matC);
        }
        // SpMV for N = 1
        if (N == 1 && (!only || strstr(only, "spmv"))) {
            make_matA();
            cusparseDnVecDescr_t vx, vy;
            CUSPARSE_CHECK(cusparseCreateDnVec(&vx, K, dX, CUDA_R_16F));
            CUSPARSE_CHECK(cusparseCreateDnVec(&vy, M, dY, CUDA_R_16F));
            size_t bufsz = 0;
            cusparseStatus_t st = cusparseSpMV_bufferSize(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA[0], vx, &zero, vy, CUDA_R_32F,
                                                          CUSPARSE_SPMV_ALG_DEFAULT, &bufsz);
            if (st != CUSPARSE_STATUS_SUCCESS) {
                printf("cusparse_spmv N=1: bufferSize -> %s; skipped\n", cusparseGetErrorString(st));
            } else {
                void* buf = nullptr;
                CUDA_CHECK(cudaMalloc(&buf, std::max<size_t>(bufsz, getenv("CUSPARSE_BIGBUF") ? (64u << 20) : 16)));
                auto launch = [&](int r) {
                    cusparseSpMV(cs, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA[r], vx, &zero, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, buf);
                };
                CUDA_CHECK(cudaMemsetAsync(dY, 0, (size_t)M * 2, s));
                launch(0);
                CUDA_CHECK(cudaStreamSynchronize(s));
                const Err err = compare(download_half(dY, (size_t)M), ref);
                Timing t = time_launches(launch, R, s, clk, 5, iters, fl);
                csv_row(csv, "cusparse_csr_spmv", "official", M, K, 1, sp, t, bytes,
                        fmt("max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d%s", err.max_rel, err.mean_rel, R, err.ok() ? "" : ";WRONG"));
                CUDA_CHECK(cudaFree(buf));
            }
            free_matA();
        }
    }
    return 0;
}
