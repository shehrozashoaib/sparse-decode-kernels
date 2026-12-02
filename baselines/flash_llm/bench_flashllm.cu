// Cold-L2 driver for the OFFICIAL Flash-LLM SpMM (AlibabaResearch/flash-LLM, libSpMM_API.so built for sm_89).
// Harness only: the sparse format is produced by Flash-LLM's own InitSparseMatrixA_API (+ _NoReorder) and the
// kernel is Flash-LLM's SpMM_SplitK_API. Nothing of the kernel is re-implemented here.
//
//   bench_flashllm M K sparsity_pct N1,N2,.. out.csv [--splitk 1,2,4,..] [--iters 50] [--flush] [--cublas-N 1,2,4,8,16,32]
//
// Why a separate driver: the official kernel_benchmark/spmm_test.cu times 10000 back-to-back launches on the
// same buffers (warm L2: a 4096x4096 70%-sparse matrix is ~11 MB, the 4090 has 72 MB of L2), and it also needs
// sputnik/sparTA/cuSPARSELt to build. Here every timed launch reads a different replica of the compressed
// weights (>= 300 MB rotated), or optionally a 256 MB read-flush runs between launches (--flush).
// Split_K is a free parameter of Flash-LLM (the official scripts hand-pick it per shape); we sweep it and keep
// the fastest, which is the most favourable choice for the baseline.
#include "SpMM_API.cuh"
#include "bench_common.h"

using namespace bench;

struct Compressed {
    std::vector<uint32_t*> nz;   // one per replica
    std::vector<int*> off;       // one per replica
    int num_offsets = 0;
    size_t nnz_padded = 0;       // uint32 entries (fp16 value + 16-bit index each)
    size_t bytes = 0;
};

static Compressed build_compressed(std::vector<uint16_t> w, int M, int K, bool reorder) {
    uint32_t* nz_cpu = nullptr;
    int* off_cpu = nullptr;
    // N is unused by the reformatting tool (the format is the same for every N)
    const int num_offsets = reorder ? InitSparseMatrixA_API(reinterpret_cast<half*>(w.data()), M, 0, K, &nz_cpu, &off_cpu)
                                    : InitSparseMatrixA_API_NoReorder(reinterpret_cast<half*>(w.data()), M, 0, K, &nz_cpu, &off_cpu);
    Compressed c;
    c.num_offsets = num_offsets;
    c.nnz_padded = (size_t)off_cpu[num_offsets - 1] * 4;  // VECTOR_SIZE = 4 (see spmm_test.cu)
    c.bytes = c.nnz_padded * 4 + (size_t)num_offsets * 4;
    const int R = replicas_for(c.bytes);
    for (int r = 0; r < R; ++r) {
        c.nz.push_back(upload(nz_cpu, c.nnz_padded));
        c.off.push_back(upload(off_cpu, num_offsets));
    }
    free(nz_cpu);
    free(off_cpu);
    return c;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s M K sparsity_pct N1,N2,.. out.csv [--splitk l] [--iters n] [--flush] [--cublas-N l]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    const std::string csv = argv[5];
    std::vector<int> splitks = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    std::vector<int> cublas_Ns;
    int iters = 50;
    bool use_flush = false;
    WeightArgs wa;
    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (parse_weight_arg(argc, argv, i, wa)) continue;
        if (a == "--splitk") splitks = parse_list(argv[++i]);
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--flush") use_flush = true;
        else if (a == "--cublas-N") cublas_Ns = parse_list(argv[++i]);
    }
    if (M % 256 || K % 64) {
        fprintf(stderr, "Flash-LLM needs M %% 256 == 0 and K %% 64 == 0\n");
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

    printf("Flash-LLM official: M=%d K=%d sparsity=%d%%  (%s)\n", M, K, sp, use_flush ? "256 MB read-flush" : "replicas >= 300 MB");
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    const size_t nnz = count_nnz(w);
    printf("nnz = %zu (%.2f%% sparse)\n", nnz, 100.0 * (1.0 - (double)nnz / ((double)M * K)));
    const std::vector<uint16_t> x = gen_acts(32, K);
    half* dX = upload(reinterpret_cast<const half*>(x.data()), x.size());
    half* dYref;
    CUDA_CHECK(cudaMalloc(&dYref, (size_t)32 * M * 2));
    half* dY;
    CUDA_CHECK(cudaMalloc(&dY, (size_t)32 * M * 2));

    // dense replicas for the cuBLAS reference / dense baseline
    const size_t dense_bytes = (size_t)M * K * 2;
    const int Rd = replicas_for(dense_bytes);
    std::vector<half*> dW(cublas_Ns.empty() ? 1 : Rd);
    for (auto& p : dW) p = upload(reinterpret_cast<const half*>(w.data()), w.size());

    // --- cuBLAS dense reference rows (same cold-L2 protocol) ---
    for (int N : cublas_Ns) {
        Timing t = time_launches([&](int r) { cublas_ref(cb, dW[r], dX, dYref, M, K, N); }, Rd, s, clk, 5, iters, fl);
        csv_row(csv, "cublas_dense_fp16", "official", M, K, N, sp, t, dense_bytes, "cublasGemmEx fp16/fp32acc");
    }

    // --- Flash-LLM, with and without ahead-of-time reordering ---
    for (int variant = 0; variant < 2; ++variant) {
        const bool reorder = variant == 0;
        const char* kname = reorder ? "flashllm" : "flashllm_noreorder";
        Compressed c = build_compressed(w, M, K, reorder);
        const int R = (int)c.nz.size();
        printf("%s: %zu padded nz (x4 B) + %d offsets = %.1f MB, %.2f bits/weight, %d replicas\n", kname, c.nnz_padded,
               c.num_offsets, c.bytes / 1e6, 8.0 * c.bytes / ((double)M * K), R);
        for (int N : Ns) {
            if (N != 8 && N != 16 && N != 32 && N != 64 && N != 128 && N % 128) {
                printf("%s: N=%d unsupported by SpMM_SplitK_API (needs 8,16,32,64,128 or a multiple of 128); skipped\n", kname, N);
                continue;
            }
            cublas_ref(cb, dW[0], dX, dYref, M, K, N);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> ref = download_half(dYref, (size_t)N * M);
            int best_sk = -1, bad_sk = -1;
            double best_us = 1e30, bad_us = 1e30;
            Err best_err{}, bad_err{};
            half* ws = nullptr;
            const int max_sk = *std::max_element(splitks.begin(), splitks.end());
            CUDA_CHECK(cudaMalloc(&ws, (size_t)M * N * max_sk * 2));
            for (int sk : splitks) {
                if (!splitk_valid(K, sk)) {
                    printf("   splitk=%d skipped: padding >= tiles per batch (kernel reads out of bounds)\n", sk);
                    continue;
                }
                auto launch = [&](int r) {
                    cudaError_t e = SpMM_SplitK_API(s, nullptr, reinterpret_cast<const uint4*>(c.nz[r]), c.off[r], dX, dY, M, N, K, ws, sk);
                    if (e != cudaSuccess) {
                        fprintf(stderr, "SpMM_SplitK_API failed: %s\n", cudaGetErrorString(e));
                        exit(1);
                    }
                };
                CUDA_CHECK(cudaMemsetAsync(dY, 0, (size_t)N * M * 2, s));
                launch(0);
                CUDA_CHECK(cudaStreamSynchronize(s));
                Err err = compare(download_half(dY, (size_t)N * M), ref);
                Timing q = time_launches(launch, R, s, clk, 3, 10, fl);
                if (!err.ok()) {
                    printf("%s N=%d splitk=%d: WRONG RESULT max_rel=%.2e (%.2f us)\n", kname, N, sk, err.max_rel, q.med);
                    if (q.med < bad_us) bad_us = q.med, bad_sk = sk, bad_err = err;
                    continue;
                }
                printf("   N=%2d splitk=%2d  %8.2f us  (err %.1e)\n", N, sk, q.med, err.max_rel);
                if (q.med < best_us) best_us = q.med, best_sk = sk, best_err = err;
            }
            bool incorrect = false;
            if (best_sk < 0 && bad_sk >= 0) {  // record the cost anyway, clearly flagged
                printf("%s N=%d: no Split_K gives a correct result; timing the fastest one, flagged INCORRECT\n", kname, N);
                best_sk = bad_sk, best_err = bad_err, incorrect = true;
            }
            if (best_sk < 0) {
                printf("%s N=%d: nothing to time\n", kname, N);
                CUDA_CHECK(cudaFree(ws));
                continue;
            }
            auto launch = [&](int r) {
                SpMM_SplitK_API(s, nullptr, reinterpret_cast<const uint4*>(c.nz[r]), c.off[r], dX, dY, M, N, K, ws, best_sk);
            };
            Timing t = time_launches(launch, R, s, clk, 5, iters, fl);
            csv_row(csv, kname, "official", M, K, N, sp, t, c.bytes,
                    fmt("splitk=%d;max_rel_err=%.1e;mean_rel_err=%.1e;replicas=%d;reorder=%d%s", best_sk, best_err.max_rel,
                        best_err.mean_rel, R, (int)reorder, incorrect ? ";INCORRECT_RESULT" : ""));
            CUDA_CHECK(cudaFree(ws));
        }
        for (auto p : c.nz) CUDA_CHECK(cudaFree(p));
        for (auto p : c.off) CUDA_CHECK(cudaFree(p));
    }
    return 0;
}
