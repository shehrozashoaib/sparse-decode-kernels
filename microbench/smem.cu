// Shared-memory throughput: SM cycles per warp-level LDS.32/64/128 and STS.32/64/128 under three address
// patterns, and the implied bytes/cycle/SM. One block per SM, 4/8/16/32 warps, each thread issues 16
// independent accesses per unrolled iteration (asm volatile ld/st.volatile.shared (ptxas merges identical non-volatile shared accesses), addresses fixed per slot).
// Patterns (per warp): conflict-free (lane * width), 2-way (lane * 2 * width: every bank hit by 2 lanes
// for .32; twice the natural wavefront count for .64/.128), random (16 random width-aligned offsets per
// lane in a 4 KB window, different per slot). cycles per warp-instruction at SM level =
// block_cycles / (iters * 16 * warps); with 4 schedulers issuing, the MIO/L1 pipe is the bottleneck.
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define NS 16
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }

template <int W, int PAT, bool STORE>
__global__ void smem_tp(unsigned* out, long long* cyc, int iters) {
    __shared__ __align__(16) unsigned char buf[8192];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) ((unsigned*)buf)[i] = i;
    __syncthreads();
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned base = (unsigned)__cvta_generic_to_shared(buf);
    unsigned addr[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        unsigned off;
        if (PAT == 0) off = lane * W + s * 256;                         // conflict-free; s*256 keeps the bank map, defeats CSE
        else if (PAT == 1) off = lane * 2 * W + s * 256;                // 2-way / double wavefronts
        else off = (hash32(lane * 977u + s * 7919u + warp * 31u) & 4095) & ~(W - 1);   // random, aligned
        addr[s] = base + off;
    }
    unsigned acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    unsigned v0 = threadIdx.x, v1 = v0 + 1, v2 = v0 + 2, v3 = v0 + 3;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            if (STORE) {
                if (W == 4) asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(addr[s]), "r"(v0));
                else if (W == 8) asm volatile("st.volatile.shared.v2.u32 [%0], {%1,%2};" :: "r"(addr[s]), "r"(v0), "r"(v1));
                else asm volatile("st.volatile.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr[s]), "r"(v0), "r"(v1), "r"(v2), "r"(v3));
            } else {
                unsigned r0, r1, r2, r3;
                if (W == 4) { asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(r0) : "r"(addr[s])); acc0 ^= r0; }
                else if (W == 8) { asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr[s])); acc0 ^= r0; acc1 ^= r1; }
                else { asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr[s])); acc0 ^= r0; acc1 ^= r1; acc2 ^= r2; acc3 ^= r3; }
            }
        }
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

static int g_sms; static unsigned* dout; static long long* dcyc;
template <int W, int PAT, bool STORE>
static void run(const char* name) {
    const int iters = 512;
    printf("%-22s", name);
    for (int warps : {4, 8, 16, 32}) {
        int th = warps * 32;
        smem_tp<W, PAT, STORE><<<g_sms, th>>>(dout, dcyc, iters); cudaDeviceSynchronize();
        smem_tp<W, PAT, STORE><<<g_sms, th>>>(dout, dcyc, iters); cudaDeviceSynchronize();
        std::vector<long long> h(g_sms); cudaMemcpy(h.data(), dcyc, g_sms * 8, cudaMemcpyDeviceToHost);
        std::sort(h.begin(), h.end()); double med = h[g_sms / 2];
        double per = med / ((double)iters * NS * warps);           // SM cycles per warp-instruction
        printf(" | %2dw: %5.2f cyc %6.1f B/cyc", warps, per, 32.0 * W / per);
    }
    printf("\n");
}
int main() {
    cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaMalloc(&dout, g_sms * 1024 * 4); cudaMalloc(&dcyc, g_sms * 8);
    printf("smem.cu: SM cycles per warp-level shared access (and bytes/cycle/SM); 1 block/SM, %d SMs, 16 independent accesses per thread per iteration\n", g_sms);
    run<4, 0, false>("LDS.32 conflict-free");  run<4, 1, false>("LDS.32 2-way");  run<4, 2, false>("LDS.32 random");
    run<8, 0, false>("LDS.64 conflict-free");  run<8, 1, false>("LDS.64 2-way");  run<8, 2, false>("LDS.64 random");
    run<16, 0, false>("LDS.128 conflict-free"); run<16, 1, false>("LDS.128 2-way"); run<16, 2, false>("LDS.128 random");
    run<4, 0, true>("STS.32 conflict-free");   run<4, 1, true>("STS.32 2-way");   run<4, 2, true>("STS.32 random");
    run<8, 0, true>("STS.64 conflict-free");   run<8, 1, true>("STS.64 2-way");   run<8, 2, true>("STS.64 random");
    run<16, 0, true>("STS.128 conflict-free");  run<16, 1, true>("STS.128 2-way");  run<16, 2, true>("STS.128 random");
    return 0;
}
