// Cold-L2 driver for the OFFICIAL SpInfer SpMM (HPMLL/SpInfer_EuroSys25, libSpMM_API.so, sm_89) and for the
// Flash-LLM copy bundled in SpInfer's kernel_benchmark (Flashllm_utils.cuh, header-only, namespace flash_llm_utils).
// Harness only: formats come from the repos' own reformatting tools, kernels from their own code.
//
//   bench_spinfer M K sparsity_pct N1,N2,.. out.csv [--splitk 1,2,..] [--iters 50] [--flush] [--no-bundled-flashllm]
//
// The official spmm_test.cu times 10000 back-to-back launches on one buffer set (warm L2). Here every timed
// launch reads a different replica of the compressed weights (>= 300 MB rotated) or runs after a 256 MB read-flush.
// Split_K is swept and the fastest kept (the official run_all_main.sh hand-picks it per shape).
#include "SpMM_API.cuh"            // SpInfer's own API header
#include "Flashllm_utils.cuh"      // SpInfer's bundled Flash-LLM (header-only)
#include "bench_common.h"

using namespace bench;

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s M K sparsity_pct N1,N2,.. out.csv [--splitk l] [--iters n] [--flush] [--no-bundled-flashllm]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    const std::string csv = argv[5];
    std::vector<int> splitks = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    int iters = 50;
    bool use_flush = false, bundled = true;
    WeightArgs wa;
    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (parse_weight_arg(argc, argv, i, wa)) continue;
        if (a == "--splitk") splitks = parse_list(argv[++i]);
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--flush") use_flush = true;
        else if (a == "--no-bundled-flashllm") bundled = false;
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

    printf("SpInfer official: M=%d K=%d sparsity=%d%%  (%s)\n", M, K, sp, use_flush ? "256 MB read-flush" : "replicas >= 300 MB");
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    printf("nnz = %zu\n", count_nnz(w));
    const std::vector<uint16_t> x = gen_acts(32, K);
    half* dX = upload(reinterpret_cast<const half*>(x.data()), x.size());
    half* dW = upload(reinterpret_cast<const half*>(w.data()), w.size());
    half *dYref, *dY;
    CUDA_CHECK(cudaMalloc(&dYref, (size_t)32 * M * 2));
    CUDA_CHECK(cudaMalloc(&dY, (size_t)32 * M * 2));
    const int max_sk = *std::max_element(splitks.begin(), splitks.end());
    half* ws;
    CUDA_CHECK(cudaMalloc(&ws, (size_t)M * 32 * max_sk * 2));

    // Generic "sweep Split_K, verify, time, write a row" for a launcher f(replica, N, split_k).
    auto run_kernel = [&](const char* kname, const char* source, int R, size_t fmt_bytes,
                          const std::function<void(int, int, int)>& f, const std::string& extra_notes) {
        for (int N : Ns) {
            if (N != 8 && N != 16 && N != 32 && N != 64 && N != 128 && N % 128) {
                printf("%s: N=%d unsupported (needs 8,16,32,64,128 or a multiple of 128); skipped\n", kname, N);
                continue;
            }
            cublas_ref(cb, dW, dX, dYref, M, K, N);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> ref = download_half(dYref, (size_t)N * M);
            int best_sk = -1, bad_sk = -1;
            double best_us = 1e30, bad_us = 1e30;
            Err best_err{}, bad_err{};
            for (int sk : splitks) {
                if (!splitk_valid(K, sk)) {
                    printf("   splitk=%d skipped: padding >= tiles per batch (kernel reads out of bounds)\n", sk);
                    continue;
                }
                CUDA_CHECK(cudaMemsetAsync(dY, 0, (size_t)N * M * 2, s));
                f(0, N, sk);
                cudaError_t e = cudaStreamSynchronize(s);
                if (e != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                    printf("%s N=%d splitk=%d: launch error %s\n", kname, N, sk, cudaGetErrorString(e));
                    exit(1);
                }
                Err err = compare(download_half(dY, (size_t)N * M), ref);
                Timing q = time_launches([&](int r) { f(r, N, sk); }, R, s, clk, 3, 10, fl);
                if (!err.ok()) {
                    printf("%s N=%d splitk=%d: WRONG RESULT max_rel=%.2e (%.2f us)\n", kname, N, sk, err.max_rel, q.med);
                    if (q.med < bad_us) bad_us = q.med, bad_sk = sk, bad_err = err;
                    continue;
                }
                printf("   %s N=%2d splitk=%2d  %8.2f us  (err %.1e)\n", kname, N, sk, q.med, err.max_rel);
                if (q.med < best_us) best_us = q.med, best_sk = sk, best_err = err;
            }
            bool incorrect = false;
            if (best_sk < 0 && bad_sk >= 0) {
                printf("%s N=%d: no Split_K gives a correct result; timing the fastest one, flagged INCORRECT\n", kname, N);
                best_sk = bad_sk, best_err = bad_err, incorrect = true;
            }
            if (best_sk < 0) {
                printf("%s N=%d: nothing to time\n", kname, N);
                continue;
            }
            Timing t = time_launches([&](int r) { f(r, N, best_sk); }, R, s, clk, 5, iters, fl);
            csv_row(csv, kname, source, M, K, N, sp, t, fmt_bytes,
                    fmt("splitk=%d;max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d%s%s", best_sk, best_err.max_rel,
                        best_err.mean_rel, R, extra_notes.c_str(), incorrect ? ";INCORRECT_RESULT" : ""));
        }
    };

    // ---------------- SpInfer (TCA-BME bitmap format, kernel SpMM_SplitK_API_bitmap_v3) ----------------
    {
        half* vals_cpu = nullptr;
        int *off_local = nullptr, *off_median = nullptr, *off_global = nullptr;
        uint64_t* bitmap_cpu = nullptr;
        int max_nnz = 0;
        std::vector<uint16_t> wc = w;  // the tool takes a non-const pointer
        const int num_gtiles = InitSparseMatrixA_bitmap(reinterpret_cast<half*>(wc.data()), M, K, 8, 16, 64, 8, 64, 64,
                                                        &vals_cpu, &off_local, &off_median, &off_global, &bitmap_cpu, max_nnz);
        const int num_ltiles = num_gtiles * 64, num_mtiles = num_gtiles * 4;   // as in spmm_test.cu
        const int val_count = off_global[num_gtiles];
        if (max_nnz % 64) max_nnz = (max_nnz / 64 + 1) * 64;
        const size_t bytes = (size_t)val_count * 2 + (size_t)(num_gtiles + 1) * 4 + (size_t)num_mtiles * 4 + (size_t)num_ltiles * 8;
        const int R = replicas_for(bytes);
        printf("spinfer: %d values, %d global tiles, max_nnz_intile %d, %.1f MB = %.2f bits/weight, %d replicas\n", val_count,
               num_gtiles, max_nnz, bytes / 1e6, 8.0 * bytes / ((double)M * K), R);
        std::vector<half*> d_vals(R);
        std::vector<int*> d_og(R), d_om(R);
        std::vector<uint64_t*> d_bm(R);
        for (int r = 0; r < R; ++r) {
            d_vals[r] = upload(vals_cpu, val_count);
            d_og[r] = upload(off_global, num_gtiles + 1);
            d_om[r] = upload(off_median, num_mtiles);
            d_bm[r] = upload(bitmap_cpu, num_ltiles);
        }
        int* d_maxnnz = upload(&max_nnz, 1);
        free(vals_cpu), free(off_local), free(off_median), free(off_global), free(bitmap_cpu);
        run_kernel("spinfer", "official", R, bytes,
                   [&](int r, int N, int sk) {
                       SpMM_SplitK_API_bitmap_v3(s, nullptr, d_vals[r], d_og[r], d_om[r], d_bm[r], d_maxnnz, dX, dY, M, N, K, ws, sk);
                   },
                   fmt(";max_nnz_intile=%d", max_nnz));
        for (int r = 0; r < R; ++r) cudaFree(d_vals[r]), cudaFree(d_og[r]), cudaFree(d_om[r]), cudaFree(d_bm[r]);
    }

    // ---------------- Flash-LLM as bundled in SpInfer (NoReorder, the variant SpInfer's benchmark uses) ----------------
    if (bundled) {
        uint32_t* nz_cpu = nullptr;
        int* off_cpu = nullptr;
        std::vector<uint16_t> wc = w;
        const int num_offsets = flash_llm_utils::InitSparseMatrixA_API_NoReorder(reinterpret_cast<half*>(wc.data()), M, 0, K, &nz_cpu, &off_cpu);
        const size_t nnz_padded = (size_t)off_cpu[num_offsets - 1] * 4;
        const size_t bytes = nnz_padded * 4 + (size_t)num_offsets * 4;
        const int R = replicas_for(bytes);
        std::vector<uint32_t*> d_nz(R);
        std::vector<int*> d_off(R);
        for (int r = 0; r < R; ++r) d_nz[r] = upload(nz_cpu, nnz_padded), d_off[r] = upload(off_cpu, num_offsets);
        free(nz_cpu), free(off_cpu);
        run_kernel("flashllm_noreorder", "spinfer-bundled", R, bytes,
                   [&](int r, int N, int sk) {
                       flash_llm_utils::SpMM_SplitK_API(s, nullptr, reinterpret_cast<const uint4*>(d_nz[r]), d_off[r], dX, dY, M, N, K, ws, sk);
                   },
                   "");
    }
    return 0;
}
