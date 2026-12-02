// Machine constants for the model: shared-memory load latency, HMMA (f32 accumulate) issue cost per SMSP,
// and integer-ALU warp-instruction cost per SMSP. All in SM cycles via clock64().
#include <cstdio>
#include <cuda_runtime.h>
__global__ void lds_latency(unsigned* out, long long* cyc) {
    __shared__ unsigned s[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = (i * 33 + 1) & 1023;   // a long cycle
    __syncthreads();
    unsigned p = 0; long long t0 = clock64();
    for (int i = 0; i < 4096; ++i) p = s[p];
    long long t1 = clock64(); out[threadIdx.x] = p; if (threadIdx.x == 0) *cyc = t1 - t0;
}
__global__ void hmma_rate(float* out, long long* cyc) {   // one warp per SMSP when launched with 128 threads
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[2] = {0x3c003c00u, 0x3c003c00u};
    float c[8][4] = {};
    long long t0 = clock64();
    for (int i = 0; i < 1024; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)       // 8 independent accumulators: throughput, not latency
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    long long t1 = clock64();
    float s = 0; for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void imad_rate(unsigned* out, long long* cyc) {
    unsigned x[8]; for (int j = 0; j < 8; ++j) x[j] = threadIdx.x + j;
    long long t0 = clock64();
    for (int i = 0; i < 1024; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x[j]) : "r"(x[(j + 1) & 7]), "r"(i));
    }
    long long t1 = clock64();
    unsigned s = 0; for (int j = 0; j < 8; ++j) s += x[j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
int main() {
    unsigned* o; float* fo; long long* c; cudaMalloc(&o, 1 << 20); cudaMalloc(&fo, 1 << 20); cudaMalloc(&c, 4096);
    long long h[4];
    lds_latency<<<1, 32>>>(o, c); cudaMemcpy(h, c, 8, cudaMemcpyDeviceToHost);
    printf("shared-memory load latency (dependent LDS chain): %.1f cycles\n", h[0] / 4096.0);
    for (int warps : {1, 2, 4}) {   // warps per SMSP: 4 warps/block = 1 per SMSP
        hmma_rate<<<1, 128 * warps>>>(fo, c); cudaMemcpy(h, c, 8, cudaMemcpyDeviceToHost);
        printf("HMMA m16n8k16 f32-acc, %d warp(s)/SMSP: %.1f cycles per warp-instruction per SMSP\n", warps, h[0] / (1024.0 * 8 * warps));
        imad_rate<<<1, 128 * warps>>>(o, c); cudaMemcpy(h, c, 8, cudaMemcpyDeviceToHost);
        printf("IMAD,                  %d warp(s)/SMSP: %.2f cycles per warp-instruction per SMSP\n", warps, h[0] / (1024.0 * 8 * warps));
    }
}
