// Loaded DRAM latency: a single-thread pointer chase over a 256 MB random cycle (128 B stride, every
// load a DRAM miss, each line visited once) in a high-priority stream, while a streaming kernel in a
// second stream reads a 1 GB buffer repeatedly. The streaming load is varied by its grid size (blocks of
// 256 threads, 1 x 16 B load per thread per iteration, grid-stride) and its achieved bandwidth is measured
// at the same time (its own events), so each row reports (achieved background GB/s, chase ns and cycles).
// The chase is launched first and finishes while the background is still running (checked via events).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__global__ void chase(const unsigned* __restrict__ next, unsigned start, int steps, long long spin, unsigned* out, long long* cyc) {
    long long ts = clock64(); while (clock64() - ts < spin) { }      // let the background kernel become resident first
    unsigned p = start; long long t0 = clock64(); unsigned long long n0 = gtimer();
    for (int i = 0; i < steps; ++i) p = __ldcg(next + p);
    long long t1 = clock64(); unsigned long long n1 = gtimer(); *out = p; cyc[0] = t1 - t0; cyc[1] = (long long)(n1 - n0);
}
__global__ void stream_rd(const uint4* __restrict__ a, size_t n, int passes, unsigned* out) {
    unsigned acc = 0;
    for (int r = 0; r < passes; ++r)
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
            uint4 v = __ldcs(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    if (acc == 0x12345678u) *out = acc;
}
int main() {
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    // chase buffer
    const size_t mb = 256, n = mb << 20 >> 2, m = n / 32;
    std::vector<unsigned> perm(m); for (size_t i = 0; i < m; ++i) perm[i] = i;
    srand(1); for (size_t i = m - 1; i > 0; --i) std::swap(perm[i], perm[rand() % (i + 1)]);
    std::vector<unsigned> h(n, 0);
    for (size_t i = 0; i < m; ++i) h[perm[i] * 32] = perm[(i + 1) % m] * 32;
    unsigned* d; cudaMalloc(&d, n * 4); cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
    unsigned* o; long long* c; cudaMalloc(&o, 4); cudaMalloc(&c, 16);
    // background buffer: 1 GB
    const size_t bbytes = 1ull << 30, bn = bbytes / 16;
    uint4* bg; unsigned* bo; cudaMalloc(&bg, bbytes); cudaMalloc(&bo, 4); cudaMemset(bg, 1, bbytes);
    int lo, hi; cudaDeviceGetStreamPriorityRange(&lo, &hi);
    cudaStream_t s_chase, s_bg; cudaStreamCreateWithPriority(&s_chase, cudaStreamNonBlocking, hi); cudaStreamCreateWithPriority(&s_bg, cudaStreamNonBlocking, lo);
    cudaEvent_t c0, c1, b0, b1; cudaEventCreate(&c0); cudaEventCreate(&c1); cudaEventCreate(&b0); cudaEventCreate(&b1);
    const int steps = 20000;
    // each run walks a disjoint 20000-line segment of the chain (never touched before -> no L2 hits);
    // segment r starts at chain position r*steps
    std::vector<unsigned> seg_start; { size_t pos = 0; for (int r = 0; r < 16; ++r) { seg_start.push_back(perm[pos % m] * 32); pos += steps; } }
    int run = 0;
    stream_rd<<<1024, 256, 0, s_bg>>>(bg, bn, 4, bo); cudaStreamSynchronize(s_bg);   // clocks up before the unloaded row
    printf("loaded_latency.cu: 256 MB pointer chase (%d dependent DRAM loads, disjoint segment per row) vs background streaming read, %d SMs\n", steps, sms);
    printf("%-26s %10s %10s %12s %10s %10s %8s\n", "background grid", "bg GB/s", "bg ms", "chase+spin ms", "ns/load", "cyc/load", "GHz");
    for (int blocks : {0, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024}) {
        // background duration target ~40-60 ms at full bandwidth; scale passes with the grid so low-bw runs do not take forever
        int passes = blocks == 0 ? 0 : std::max(2, std::min(48, blocks / 8));
        if (blocks) { stream_rd<<<blocks, 256, 0, s_bg>>>(bg, bn, 1, bo); cudaStreamSynchronize(s_bg); }   // warm (clocks up)
        const long long spin = 1000000;   // ~0.4 ms: background launch latency is ~10 us
        cudaEventRecord(c0, s_chase); chase<<<1, 1, 0, s_chase>>>(d, seg_start[run++], steps, spin, o, c); cudaEventRecord(c1, s_chase);
        if (blocks) { cudaEventRecord(b0, s_bg); stream_rd<<<blocks, 256, 0, s_bg>>>(bg, bn, passes, bo); cudaEventRecord(b1, s_bg); }
        cudaDeviceSynchronize();
        float cms = 0, bms = 0, overlap = 0; cudaEventElapsedTime(&cms, c0, c1);
        if (blocks) { cudaEventElapsedTime(&bms, b0, b1); cudaEventElapsedTime(&overlap, c1, b1); }
        long long cyc[2]; cudaMemcpy(cyc, c, 16, cudaMemcpyDeviceToHost); double ns = (double)cyc[1] / steps;
        double gbs = blocks ? (double)passes * bbytes / (bms * 1e-3) / 1e9 : 0;
        char lbl[64]; snprintf(lbl, 64, blocks ? "%d blk x 256 thr (%dx%d)" : "none (unloaded)", blocks, passes, 1);
        printf("%-26s %10.0f %10.1f %12.1f %10.0f %10.0f %8.2f%s\n", lbl, gbs, bms, cms, ns, (double)cyc[0] / steps, (double)cyc[0] / cyc[1],
               (blocks && overlap < 0) ? "  [WARNING: chase outlived background]" : "");
    }
    return 0;
}
