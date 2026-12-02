// Writes one of our matrices (iid synthetic or dense*mask) as a MatrixMarket "coordinate pattern general" file for DASP,
// whose driver re-randomises the values anyway (initVec(csrValA)); with --values writes "coordinate real general" with the
// fp16 values (row-major order), the input GeneralSparse expects. usage: make_mtx M K sparsity_pct out.mtx [--values] [--dense f --mask f]
#include "bench_common.h"
using namespace bench;
int main(int argc, char** argv) {
    if (argc < 5) return fprintf(stderr, "usage: %s M K sparsity_pct out.mtx [--dense f --mask f]\n", argv[0]), 1;
    const int M = atoi(argv[1]), K = atoi(argv[2]), sp = atoi(argv[3]);
    WeightArgs wa;
    bool values = false;
    for (int i = 5; i < argc; ++i)
        if (std::string(argv[i]) == "--values") values = true;
        else parse_weight_arg(argc, argv, i, wa);
    std::vector<uint16_t> w = make_weights(wa, M, K, sp);
    const size_t nnz = count_nnz(w);
    FILE* f = fopen(argv[4], "w");
    if (!f) return perror(argv[4]), 1;
    fprintf(f, "%%%%MatrixMarket matrix coordinate %s general\n%d %d %zu\n", values ? "real" : "pattern", M, K, nnz);
    std::string buf;
    buf.reserve(1 << 24);
    char line[32];
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j)
            if (w[(size_t)i * K + j] & 0x7fff) {
                if (values) buf.append(line, snprintf(line, sizeof line, "%d %d %.6g\n", i + 1, j + 1, h2f(w[(size_t)i * K + j])));
                else buf.append(line, snprintf(line, sizeof line, "%d %d\n", i + 1, j + 1));
            }
        if (buf.size() > (1u << 24) - 64) fwrite(buf.data(), 1, buf.size(), f), buf.clear();
    }
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    printf("%s: %d x %d, nnz %zu\n", argv[4], M, K, nnz);
    return 0;
}
