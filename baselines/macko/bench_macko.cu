// Cold-L2 driver for MACKO-SpMV (vlejd/macko_spmv, arXiv 2511.13061): N = 1 SpMV, fp16 values + 4-bit delta column codes.
// Harness only: the format is produced by the repo's own compress_rows_cpu (cpu_compressor.cuh) and the kernel is the
// repo's macko_spmv<true> launched exactly as c_benchmarking/benchmark.cu does (grid UPDIV(M, 32), block (32, 32)).
//
//   bench_macko M K sparsity_pct N1,.. out.csv [--iters 50] [--flush] [--dense f --mask f --tag model,layer,method]
// Only N = 1 is run (MACKO is an SpMV); other N in the list are reported as unsupported.
#include "bench_common.h"
#include "cpu_compressor.cuh"
#include "kernels.cuh"

using namespace bench;

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s M K sparsity_pct N1,.. out.csv [--iters n] [--flush] [--dense f --mask f --tag t]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    const std::string csv = argv[5];
    int iters = 50;
    bool use_flush = false;
    WeightArgs wa;
    for (int i = 6; i < argc; ++i) {
        if (parse_weight_arg(argc, argv, i, wa)) continue;
        std::string a = argv[i];
        if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--flush") use_flush = true;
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

    printf("MACKO-SpMV: M=%d K=%d sparsity=%d%%\n", M, K, sp);
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    const size_t nnz = count_nnz(w);
    int *row_idx = nullptr, csize = 0, cpad = 0;
    unsigned char* deltas = nullptr;
    __half* vals = nullptr;
    compress_rows_cpu(reinterpret_cast<const __half*>(w.data()), M, K, &row_idx, &deltas, &vals, &csize, &cpad);
    const size_t bytes = (size_t)cpad * 2 + (size_t)cpad / 2 + (size_t)(M + 1) * 4;
    const int R = replicas_for(bytes);
    printf("nnz = %zu, MACKO entries %d (padded %d, %.1f%% padding), %.1f MB = %.2f bits/weight, %d replicas\n", nnz, csize, cpad,
           100.0 * (csize - (double)nnz) / std::max<size_t>(nnz, 1), bytes / 1e6, 8.0 * bytes / ((double)M * K), R);
    struct Rep { __half* v; unsigned char* d; int* r; };
    std::vector<Rep> reps(R);
    for (int r = 0; r < R; ++r) reps[r] = {upload(vals, cpad), upload(deltas, cpad / 2), upload(row_idx, M + 1)};
    free(row_idx), free(deltas), free(vals);

    const std::vector<uint16_t> x = gen_acts(32, K);
    half* dX = upload(reinterpret_cast<const half*>(x.data()), x.size());
    half* dW = upload(reinterpret_cast<const half*>(w.data()), w.size());
    half *dYref, *dY;
    CUDA_CHECK(cudaMalloc(&dYref, (size_t)32 * M * 2));
    CUDA_CHECK(cudaMalloc(&dY, (size_t)32 * M * 2));
    for (int N : Ns) {
        if (N != 1) {
            printf("macko_spmv: N=%d unsupported (SpMV kernel); skipped\n", N);
            continue;
        }
        cublas_ref(cb, dW, dX, dYref, M, K, 1);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const std::vector<float> ref = download_half(dYref, (size_t)M);
        auto launch = [&](int r) {
            dim3 grid(UPDIV(M, BLOCK_SIZE)), block(WARP_SIZE, BLOCK_SIZE);
            macko_spmv<true><<<grid, block, 0, s>>>(reps[r].v, reps[r].d, reps[r].r, reinterpret_cast<const __half*>(dX), M, K, 1.0f, 0.0f,
                                                    reinterpret_cast<__half*>(dY));
        };
        CUDA_CHECK(cudaMemsetAsync(dY, 0, (size_t)M * 2, s));
        launch(0);
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGetLastError());
        const Err err = compare(download_half(dY, (size_t)M), ref);
        Timing t = time_launches(launch, R, s, clk, 5, iters, fl);
        csv_row(csv, "macko_spmv", "official", M, K, 1, sp, t, bytes,
                fmt("max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d;padding_entries=%d%s", err.max_rel, err.mean_rel, R, csize - (int)nnz,
                    err.ok() ? "" : ";WRONG"));
    }
    return 0;
}
