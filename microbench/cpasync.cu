// cp.async sustained throughput vs. outstanding copies: 1 block per SM, 4/8/12 warps, each thread keeps
// D (1..8) 16-byte cp.async.cg copies in flight (pipelined with commit/wait_group: before each new issue
// the oldest group has landed, so the depth oscillates between D-1 and D) from a 300 MB buffer that each
// block streams through its own contiguous 1/128 slice (rotating; the slices are 2.3 MB each so nothing
// is reused before 300 MB have gone by: L2 defeated). Also the "batch" form (issue D, wait all, repeat)
// which is what a simple multi-stage pipeline does per stage. Reports bytes/cycle/SM (clock64) and GB/s.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__device__ __forceinline__ void cp16(unsigned saddr, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

template <int D, bool PIPE>
__global__ void cpa(const unsigned char* __restrict__ buf, size_t slice, int iters, unsigned* out, long long* cyc) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nt = blockDim.x;
    const unsigned char* base = buf + (size_t)blockIdx.x * slice;
    unsigned sbase = (unsigned)__cvta_generic_to_shared(smem) + threadIdx.x * 16;
    const size_t step = (size_t)nt * 16;              // bytes per block per issue round
    size_t off = threadIdx.x * 16;
    long long t0 = clock64();
    if (PIPE) {
#pragma unroll
        for (int d = 0; d < D; ++d) { cp16(sbase + d * nt * 16, base + off); commit(); off += step; if (off >= slice) off -= slice; }
        for (int i = 0; i < iters; ++i) {
            wait_group<D - 1>();                        // oldest group landed -> its slot is free
            cp16(sbase + (i % D) * nt * 16, base + off); commit();
            off += step; if (off >= slice) off -= slice;
        }
        wait_group<0>();
    } else {
        for (int i = 0; i < iters / D; ++i) {
#pragma unroll
            for (int d = 0; d < D; ++d) { cp16(sbase + d * nt * 16, base + off); off += step; if (off >= slice) off -= slice; }
            commit(); wait_group<0>();
        }
    }
    long long t1 = clock64();
    __syncthreads();
    out[blockIdx.x * nt + threadIdx.x] = ((unsigned*)smem)[threadIdx.x];
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

static int g_sms; static unsigned char* dbuf; static unsigned* dout; static long long* dcyc; static size_t g_slice;
template <int D, bool PIPE>
static void run() {
    printf("D=%d %-5s", D, PIPE ? "pipe" : "batch");
    for (int warps : {4, 8, 12}) {
        int th = warps * 32;
        size_t per_round = (size_t)th * 16;
        int iters = (int)(4 * g_slice / per_round);               // 4 passes over the slice = 1.2 GB total per run
        iters = (iters / D) * D;
        size_t smem = (size_t)D * th * 16;
        cpa<D, PIPE><<<g_sms, th, smem>>>(dbuf, g_slice, iters, dout, dcyc); cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); cpa<D, PIPE><<<g_sms, th, smem>>>(dbuf, g_slice, iters, dout, dcyc); cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaError_t err = cudaGetLastError(); if (err != cudaSuccess) { printf(" ERR %s", cudaGetErrorString(err)); continue; }
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        std::vector<long long> h(g_sms); cudaMemcpy(h.data(), dcyc, g_sms * 8, cudaMemcpyDeviceToHost);
        std::sort(h.begin(), h.end()); double med = h[g_sms / 2];
        double bytes_blk = (double)iters * per_round;
        double bpc = bytes_blk / med, gbs = bytes_blk * g_sms / (ms * 1e-3) / 1e9, ghz = med / (ms * 1e6);
        printf(" | %2dw: %5.2f B/cyc/SM %5.0f GB/s (%.2f GHz, %5.1f KB in flight)", warps, bpc, gbs, ghz, D * th * 16 / 1024.0);
    }
    printf("\n");
}
int main() {
    cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
    const size_t total = 300ull << 20; g_slice = (total / g_sms) & ~(size_t)4095;
    cudaMalloc(&dbuf, g_slice * g_sms); cudaMemset(dbuf, 1, g_slice * g_sms);
    cudaMalloc(&dout, g_sms * 512 * 4); cudaMalloc(&dcyc, g_sms * 8);
    cudaFuncSetAttribute(cpa<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    cudaFuncSetAttribute(cpa<8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
    printf("cpasync.cu: 16 B cp.async.cg per thread, D outstanding, 1 block/SM, %d SMs, slice %.2f MB per SM (%.0f MB total, rotating)\n",
           g_sms, g_slice / 1048576.0, g_slice * g_sms / 1048576.0);
    run<1, true>(); run<2, true>(); run<3, true>(); run<4, true>(); run<6, true>(); run<8, true>();
    run<1, false>(); run<2, false>(); run<4, false>(); run<8, false>();
    return 0;
}
