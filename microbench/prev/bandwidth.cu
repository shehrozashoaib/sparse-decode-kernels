// Achievable DRAM bandwidth on this GPU: read-only streaming (what a GEMV does) and copy.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* __restrict__ a, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldcs(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}
__global__ void cp(const uint4* __restrict__ a, uint4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = __ldcs(a + i);
}
int main() {
    const size_t bytes = 1ull << 30, n = bytes / 16;     // 1 GB: 14x the L2
    uint4 *a, *b; unsigned* o; cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&o, 4); cudaMemset(a, 1, bytes);
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float ms;
    for (int bps : {1, 2, 4, 8, 16}) {
        int grid = sms * bps;
        rd<<<grid, 256>>>(a, n, o); cudaDeviceSynchronize();
        cudaEventRecord(e0); for (int r = 0; r < 5; ++r) rd<<<grid, 256>>>(a, n, o); cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); double rgb = 5.0 * bytes / (ms * 1e-3) / 1e9;
        cp<<<grid, 256>>>(a, b, n); cudaDeviceSynchronize();
        cudaEventRecord(e0); for (int r = 0; r < 5; ++r) cp<<<grid, 256>>>(a, b, n); cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); double cgb = 5.0 * 2 * bytes / (ms * 1e-3) / 1e9;
        printf("%2d blocks/SM x 256 threads: read-only %5.0f GB/s   copy (read+write) %5.0f GB/s\n", bps, rgb, cgb);
    }
}
