// Sputnik (google-research/sputnik, SC'20) SpMM baseline, cold L2. Harness only; kernels are libsputnik's.
//
//   bench_sputnik M K sparsity_pct N1,N2,.. out.csv [--iters 50] [--flush]
//
// Two entry points are timed: the fp16 CudaSpmm (half2 values, short2 column indices, half2 dense/output; needs an even
// number of nonzeros per row -> rows with odd nnz get one explicit zero, and N even) and the fp32 CudaSpmm (used for
// N = 1 and as a reference point). Sputnik wants B row-major K x N and writes C row-major M x N, so X is transposed on
// the host for it and the result is compared against the transposed cuBLAS reference. Rows are ordered by decreasing
// nnz (the library's SortedRowSwizzle policy, which its own benchmarks use).
#include <cuda_fp16.h>

#include "bench_common.h"
#include "sputnik/sputnik.h"

using namespace bench;

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s M K sparsity_pct N1,N2,.. out.csv [--iters n] [--flush]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    const std::string csv = argv[5];
    int iters = 50;
    bool use_flush = false, fp16_only = false;
    WeightArgs wa;
    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (parse_weight_arg(argc, argv, i, wa)) continue;
        if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--flush") use_flush = true;
        else if (a == "--fp16-only") fp16_only = true;
    }
    if (K > 32767) {
        fprintf(stderr, "fp16 sputnik uses 16-bit column indices; K must be < 32768\n");
        return 1;
    }
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    cublasHandle_t cb;
    CUBLAS_CHECK(cublasCreate(&cb));
    CUBLAS_CHECK(cublasSetStream(cb, s));
    Clock clk;
    clk.init();
    L2Flush flush;
    if (use_flush) flush.init();
    const L2Flush* fl = use_flush ? &flush : nullptr;

    printf("Sputnik: M=%d K=%d sparsity=%d%%\n", M, K, sp);
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    // CSR, with rows padded to an even nnz count (explicit zero at column 0) for the half2 kernels.
    std::vector<int> rowptr(M + 1, 0), colind;
    std::vector<uint16_t> vals;
    size_t nnz_true = 0, padded_rows = 0;
    for (int i = 0; i < M; ++i) {
        int cnt = 0;
        for (int j = 0; j < K; ++j) {
            const uint16_t v = w[(size_t)i * K + j];
            if (v & 0x7fff) colind.push_back(j), vals.push_back(v), ++cnt;
        }
        nnz_true += cnt;
        if (cnt & 1) colind.push_back(0), vals.push_back(0), ++padded_rows;
        rowptr[i + 1] = (int)colind.size();
    }
    const size_t nnz = vals.size();
    // row swizzle: rows sorted by decreasing length
    std::vector<int> row_indices(M);
    std::iota(row_indices.begin(), row_indices.end(), 0);
    std::stable_sort(row_indices.begin(), row_indices.end(),
                     [&](int a, int b) { return rowptr[a + 1] - rowptr[a] > rowptr[b + 1] - rowptr[b]; });
    const size_t bytes16 = nnz * (2 + 2) + (size_t)(M + 1) * 4 + (size_t)M * 4;
    const size_t bytes32 = nnz * (4 + 4) + (size_t)(M + 1) * 4 + (size_t)M * 4;
    const int R16 = replicas_for(bytes16), R32 = replicas_for(bytes32);
    printf("nnz = %zu (+%zu padding entries in %zu odd rows), fp16 CSR %.1f MB = %.2f bits/weight (%d replicas), fp32 CSR %.2f bits/weight (%d replicas)\n",
           nnz_true, nnz - nnz_true, padded_rows, bytes16 / 1e6, 8.0 * bytes16 / ((double)M * K), R16, 8.0 * bytes32 / ((double)M * K), R32);

    std::vector<int16_t> colind16(colind.begin(), colind.end());
    std::vector<float> vals32(nnz);
    for (size_t i = 0; i < nnz; ++i) vals32[i] = h2f(vals[i]);
    struct Rep16 { half2* v; short2* c; int* rp; int* ri; };
    struct Rep32 { float* v; int* c; int* rp; int* ri; };
    std::vector<Rep16> r16(R16);
    std::vector<Rep32> r32(R32);
    for (int r = 0; r < R16; ++r)
        r16[r] = {reinterpret_cast<half2*>(upload(vals.data(), nnz)), reinterpret_cast<short2*>(upload(colind16.data(), nnz)),
                  upload(rowptr), upload(row_indices)};
    for (int r = 0; r < R32 && !fp16_only; ++r) r32[r] = {upload(vals32), upload(colind), upload(rowptr), upload(row_indices)};

    // activations: X[N][K] for the reference; Xt[K][N] row-major for sputnik
    const std::vector<uint16_t> x = gen_acts(32, K);
    half* dX = upload(reinterpret_cast<const half*>(x.data()), x.size());
    half* dW = upload(reinterpret_cast<const half*>(w.data()), w.size());
    half* dYref;
    CUDA_CHECK(cudaMalloc(&dYref, (size_t)32 * M * 2));
    half* dY16;
    float* dY32;
    CUDA_CHECK(cudaMalloc(&dY16, (size_t)32 * M * 2));
    CUDA_CHECK(cudaMalloc(&dY32, (size_t)32 * M * 4));

    for (int N : Ns) {
        cublas_ref(cb, dW, dX, dYref, M, K, N);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const std::vector<float> ref_nm = download_half(dYref, (size_t)N * M);  // [N][M]
        std::vector<float> ref((size_t)M * N);                                   // [M][N]
        for (int n = 0; n < N; ++n)
            for (int m = 0; m < M; ++m) ref[(size_t)m * N + n] = ref_nm[(size_t)n * M + m];
        std::vector<uint16_t> xt((size_t)K * N);
        std::vector<float> xt32((size_t)K * N);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) xt[(size_t)k * N + n] = x[(size_t)n * K + k], xt32[(size_t)k * N + n] = h2f(x[(size_t)n * K + k]);
        half* dXt = upload(reinterpret_cast<const half*>(xt.data()), xt.size());
        float* dXt32 = upload(xt32);

        // fp16
        if (N % 2 == 0) {
            auto launch = [&](int r) {
                cudaError_t e = sputnik::CudaSpmm(M, K, N, (int)nnz, r16[r].ri, r16[r].v, r16[r].rp, r16[r].c,
                                                  reinterpret_cast<const half2*>(dXt), reinterpret_cast<half2*>(dY16), s);
                if (e != cudaSuccess) fprintf(stderr, "sputnik fp16 CudaSpmm: %s\n", cudaGetErrorString(e)), exit(1);
            };
            CUDA_CHECK(cudaMemsetAsync(dY16, 0, (size_t)M * N * 2, s));
            launch(0);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const Err err = compare(download_half(dY16, (size_t)M * N), ref);
            Timing t = time_launches(launch, R16, s, clk, 5, iters, fl);
            csv_row(csv, "sputnik_fp16", "official", M, K, N, sp, t, bytes16,
                    fmt("max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d;padded_rows=%zu%s", err.max_rel, err.mean_rel, R16, padded_rows,
                        err.ok() ? "" : ";WRONG"));
        } else {
            printf("sputnik_fp16: N=%d unsupported (half2 kernels need even N); fp32 only\n", N);
        }
        // fp32
        if (!fp16_only) {
            auto launch = [&](int r) {
                cudaError_t e = sputnik::CudaSpmm(M, K, N, (int)nnz, r32[r].ri, r32[r].v, r32[r].rp, r32[r].c, dXt32, dY32, s);
                if (e != cudaSuccess) fprintf(stderr, "sputnik fp32 CudaSpmm: %s\n", cudaGetErrorString(e)), exit(1);
            };
            CUDA_CHECK(cudaMemsetAsync(dY32, 0, (size_t)M * N * 4, s));
            launch(0);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const Err err = compare(download_float(dY32, (size_t)M * N), ref);
            Timing t = time_launches(launch, R32, s, clk, 5, iters, fl);
            csv_row(csv, "sputnik_fp32", "official", M, K, N, sp, t, bytes32,
                    fmt("max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d%s", err.max_rel, err.mean_rel, R32, err.ok() ? "" : ";WRONG"));
        }
        CUDA_CHECK(cudaFree(dXt));
        CUDA_CHECK(cudaFree(dXt32));
    }
    return 0;
}
