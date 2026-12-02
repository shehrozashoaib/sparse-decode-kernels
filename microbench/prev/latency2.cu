#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
__global__ void chase(const unsigned* __restrict__ next, unsigned start, int steps, unsigned* out, long long* cyc) {
    unsigned p = start; long long t0 = clock64();
    for (int i = 0; i < steps; ++i) p = __ldcg(next + p);
    long long t1 = clock64(); *out = p; *cyc = t1 - t0;
}
int main() {
    for (size_t mb : {4, 32, 256}) {          // 4 MB: L2 hit; 256 MB: every line a DRAM miss (72 MB L2)
        size_t n = mb << 20 >> 2, m = n / 32;
        std::vector<unsigned> perm(m); for (size_t i = 0; i < m; ++i) perm[i] = i;
        srand(1); for (size_t i = m - 1; i > 0; --i) std::swap(perm[i], perm[rand() % (i + 1)]);
        std::vector<unsigned> h(n, 0);
        for (size_t i = 0; i < m; ++i) h[perm[i] * 32] = perm[(i + 1) % m] * 32;
        unsigned* d; cudaMalloc(&d, n * 4); cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
        unsigned* o; long long* c; cudaMalloc(&o, 4); cudaMalloc(&c, 8);
        int steps = (int)std::min<size_t>(m, 400000);   // walk each line at most once: no reuse
        if (mb == 4) { chase<<<1,1>>>(d, perm[0]*32, steps, o, c); cudaDeviceSynchronize(); }  // L2 case: warm on purpose
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); chase<<<1, 1>>>(d, perm[0] * 32, steps, o, c); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); long long cyc; cudaMemcpy(&cyc, c, 8, cudaMemcpyDeviceToHost);
        printf("%4zu MB, %6d dependent loads: %6.0f ns/load, %5.0f SM cycles at %.2f GHz  -> %4.0f cycles at 2.23 GHz (ncu base)\n",
               mb, steps, ms * 1e6 / steps, (double)cyc / steps, (double)cyc / (ms * 1e6), ms * 1e6 / steps * 2.23);
        cudaFree(d); cudaFree(o); cudaFree(c);
    }
}
