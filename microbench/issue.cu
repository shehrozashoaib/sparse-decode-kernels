// Issue cost (SM cycles per warp-instruction per scheduler) of the instructions the sparse-decode designs
// lean on. Method: 1 block per SM (grid = #SMs), 4/8/16 warps per block, each warp runs ITERS x UNROLL
// copies of one instruction (inline PTX, verified with cuobjdump -sass), timed with clock64 by thread 0 of
// each block; median over blocks. "dep" = one dependent chain per thread (exposes latency at 1 warp per
// scheduler); "ind" = 16 (8 for mma) independent chains, i.e. throughput.
//   cycles per warp-instr per scheduler = block_cycles / (ITERS * UNROLL * warps_per_block / 4)
// Loop overhead is ~3 SASS instructions per UNROLL (128) body: <= 2.5%, not subtracted.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define UNROLL 128
#define NCH 16     // independent chains for ALU-class ops
#define NMMA 8     // independent accumulators for mma-class ops

// ---------- scalar 32-bit ops: x = op(x, y, z) ----------
#define DEF_SCALAR(NAME, PTX, TYPE, CON, INIT)                                                             \
__global__ void NAME##_dep(unsigned* out, long long* cyc, int iters) {                                       \
    TYPE x = INIT(threadIdx.x * 2654435761u + 12345u), y = INIT(threadIdx.x ^ 0x5bd1e995u), z = INIT(blockIdx.x + 7u); \
    long long t0 = clock64();                                                                                 \
    for (int i = 0; i < iters; ++i) {                                                                         \
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) asm volatile(PTX : "+" CON(x) : CON(y), CON(z)); \
    }                                                                                                         \
    long long t1 = clock64();                                                                                 \
    out[blockIdx.x * blockDim.x + threadIdx.x] = *(unsigned*)&x; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0; \
}                                                                                                             \
__global__ void NAME##_ind(unsigned* out, long long* cyc, int iters) {                                       \
    TYPE x[NCH]; TYPE y = INIT(threadIdx.x ^ 0x5bd1e995u), z = INIT(blockIdx.x + 7u);                        \
    for (int j = 0; j < NCH; ++j) x[j] = INIT(threadIdx.x * 2654435761u + 977u * j);                         \
    long long t0 = clock64();                                                                                 \
    for (int i = 0; i < iters; ++i) {                                                                         \
        _Pragma("unroll") for (int u = 0; u < UNROLL; ++u) asm volatile(PTX : "+" CON(x[u % NCH]) : CON(y), CON(z)); \
    }                                                                                                         \
    long long t1 = clock64();                                                                                 \
    unsigned s = 0; for (int j = 0; j < NCH; ++j) s += *(unsigned*)&x[j];                                     \
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;          \
}
__device__ __forceinline__ unsigned uinit(unsigned v) { return v; }
__device__ __forceinline__ float finit(unsigned v) { return (float)(v & 0xffff) * 1e-5f + 1.0f; }

DEF_SCALAR(popc,  "popc.b32 %0, %0;",                      unsigned, "r", uinit)   // -> POPC
DEF_SCALAR(flo,   "bfind.u32 %0, %0;",                     unsigned, "r", uinit)   // -> FLO.U32
DEF_SCALAR(brev,  "brev.b32 %0, %0;",                      unsigned, "r", uinit)   // -> BREV
DEF_SCALAR(prmt,  "prmt.b32 %0, %0, %1, %2;",              unsigned, "r", uinit)   // -> PRMT
DEF_SCALAR(lop3,  "lop3.b32 %0, %0, %1, %2, 0x96;",        unsigned, "r", uinit)   // -> LOP3.LUT
DEF_SCALAR(imad,  "mad.lo.u32 %0, %0, %1, %2;",            unsigned, "r", uinit)   // -> IMAD
DEF_SCALAR(iadd3, "add.u32 %0, %0, %1; add.u32 %0, %0, %2;", unsigned, "r", uinit) // -> IADD3 (ptxas fuses; check SASS)
DEF_SCALAR(shl,   "shl.b32 %0, %0, %1;",                   unsigned, "r", uinit)   // -> SHF.L
DEF_SCALAR(shfl_idx,  "shfl.sync.idx.b32 %0, %0, %1, 0x1f, 0xffffffff;",  unsigned, "r", uinit) // -> SHFL.IDX
DEF_SCALAR(shfl_bfly, "shfl.sync.bfly.b32 %0, %0, %1, 0x1f, 0xffffffff;", unsigned, "r", uinit) // -> SHFL.BFLY
DEF_SCALAR(hfma2, "fma.rn.f16x2 %0, %0, %1, %2;",          unsigned, "r", uinit)   // -> HFMA2
DEF_SCALAR(ffma,  "fma.rn.f32 %0, %0, %1, %2;",            float,    "f", finit)   // -> FFMA
DEF_SCALAR(fadd,  "add.f32 %0, %0, %1;",                   float,    "f", finit)   // -> FADD
// fp16 <-> fp32 round trip, PTX cvt: on sm_89 cvt.f32.f16 -> HADD2.F32 (fp16 pipe), cvt.rn.f16.f32 -> F2FP.PACK_AB.
// Two SASS instructions per asm statement: report per-statement cycles / 2.
DEF_SCALAR(cvt_rt, "{.reg .b16 h; cvt.rn.f16.f32 h, %0; cvt.f32.f16 %0, h;}", float, "f", finit)
// half2 -> float2 (what __half22float2 compiles to), independent only: 16 inputs, 32 cvt + 16 FADD per iteration.
// Reported separately with its SASS histogram.

// __half22float2 chain: h -> float2 (2x HADD2.F32) -> LOP3 of the two bit patterns -> next h. 3 SASS per statement.
__global__ void h22f2_dep(unsigned* out, long long* cyc, int iters) {
    unsigned h = (threadIdx.x * 2654435761u + 977u) & 0x3bff3bffu;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) { float2 f = __half22float2(*(half2*)&h); h = __float_as_uint(f.x) ^ __float_as_uint(f.y) ^ 0x3c003c00u; }
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = h; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void h22f2_ind(unsigned* out, long long* cyc, int iters) {
    unsigned h[NCH]; for (int j = 0; j < NCH; ++j) h[j] = (threadIdx.x * 2654435761u + 977u * j) & 0x3bff3bffu;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) { float2 f = __half22float2(*(half2*)&h[u % NCH]); h[u % NCH] = __float_as_uint(f.x) ^ __float_as_uint(f.y) ^ 0x3c003c00u; }
    }
    long long t1 = clock64();
    unsigned s = 0; for (int j = 0; j < NCH; ++j) s ^= h[j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

// ---------- mma ----------
#define MMA_F32 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
#define MMA_F16 "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
#define SP_F32  "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0x0;"
#define SP_F16  "mma.sp.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,0x0;"

__global__ void hmma_f32_dep(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[2] = {0x3c003c00u, 0x3c003c00u};
    float c[4] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            asm volatile(MMA_F32 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = c[0] + c[1] + c[2] + c[3]; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void hmma_f32_ind(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[2] = {0x3c003c00u, 0x3c003c00u};
    float c[NMMA][4] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int j = u % NMMA;
            asm volatile(MMA_F32 : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    long long t1 = clock64();
    float s = 0; for (int j = 0; j < NMMA; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void hmma_f16_dep(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[2] = {0x3c003c00u, 0x3c003c00u};
    unsigned c[2] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            asm volatile(MMA_F16 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = __uint_as_float(c[0] ^ c[1]); if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void hmma_f16_ind(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[2] = {0x3c003c00u, 0x3c003c00u};
    unsigned c[NMMA][2] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int j = u % NMMA;
            asm volatile(MMA_F16 : "+r"(c[j][0]), "+r"(c[j][1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    long long t1 = clock64();
    unsigned s = 0; for (int j = 0; j < NMMA; ++j) s ^= c[j][0] ^ c[j][1];
    out[blockIdx.x * blockDim.x + threadIdx.x] = __uint_as_float(s); if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void spmma_f32_dep(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    unsigned e = 0xeeeeeeeeu; float c[4] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            asm volatile(SP_F32 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e));
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = c[0] + c[1] + c[2] + c[3]; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void spmma_f32_ind(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    unsigned e = 0xeeeeeeeeu; float c[NMMA][4] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int j = u % NMMA;
            asm volatile(SP_F32 : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e));
        }
    }
    long long t1 = clock64();
    float s = 0; for (int j = 0; j < NMMA; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void spmma_f16_dep(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    unsigned e = 0xeeeeeeeeu; unsigned c[2] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            asm volatile(SP_F16 : "+r"(c[0]), "+r"(c[1])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e));
    }
    long long t1 = clock64();
    out[blockIdx.x * blockDim.x + threadIdx.x] = __uint_as_float(c[0] ^ c[1]); if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
__global__ void spmma_f16_ind(float* out, long long* cyc, int iters) {
    unsigned a[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b[4] = {0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u};
    unsigned e = 0xeeeeeeeeu; unsigned c[NMMA][2] = {}; long long t0 = clock64();
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int j = u % NMMA;
            asm volatile(SP_F16 : "+r"(c[j][0]), "+r"(c[j][1])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(e));
        }
    }
    long long t1 = clock64();
    unsigned s = 0; for (int j = 0; j < NMMA; ++j) s ^= c[j][0] ^ c[j][1];
    out[blockIdx.x * blockDim.x + threadIdx.x] = __uint_as_float(s); if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

// ---------- driver ----------
static int g_sms;
template <class F>
static void run(const char* name, F launch, int iters, int per_stmt, double& cyc_out, double& ghz_out) {
    // returns median cycles per warp-instruction per scheduler
    static long long* dcyc = nullptr; static void* dout = nullptr;
    if (!dcyc) { cudaMalloc(&dcyc, g_sms * 8); cudaMalloc(&dout, g_sms * 1024 * 4); }
    printf("%-14s", name);
    for (int warps : {4, 8, 16}) {
        int threads = warps * 32;
        launch(dout, dcyc, iters, threads); cudaDeviceSynchronize();   // warm-up
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0); launch(dout, dcyc, iters, threads); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { printf(" ERR %s", cudaGetErrorString(err)); continue; }
        std::vector<long long> h(g_sms); cudaMemcpy(h.data(), dcyc, g_sms * 8, cudaMemcpyDeviceToHost);
        std::sort(h.begin(), h.end());
        double med = h[g_sms / 2];
        double per = med / ((double)iters * UNROLL * per_stmt * (warps / 4.0));
        double ghz = med / (ms * 1e6);
        printf(" | %dw: %6.2f (%.2f GHz)", warps, per, ghz);
        cyc_out = per; ghz_out = ghz;
    }
    printf("\n");
}
#define RUN(K, OUT_T, ITERS, PER) run(#K, [](void* o, long long* c, int it, int th) { K<<<g_sms, th>>>((OUT_T*)o, c, it); }, ITERS, PER, cy, gh)

int main() {
    cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0);
    double cy, gh;
    printf("issue.cu: cycles per warp-instruction per scheduler (SMSP); 1 block per SM, %d SMs; UNROLL=%d\n", g_sms, UNROLL);
    printf("columns: 4 / 8 / 16 warps per SM = 1 / 2 / 4 warps per scheduler. 'dep' at 4w = latency; 'ind' = throughput\n");
    const int IT = 256, ITM = 64;
    RUN(popc_dep, unsigned, IT, 1);  RUN(popc_ind, unsigned, IT, 1);
    RUN(flo_dep, unsigned, IT, 1);   RUN(flo_ind, unsigned, IT, 1);
    RUN(brev_dep, unsigned, IT, 1);  RUN(brev_ind, unsigned, IT, 1);
    RUN(prmt_dep, unsigned, IT, 1);  RUN(prmt_ind, unsigned, IT, 1);
    RUN(lop3_dep, unsigned, IT, 1);  RUN(lop3_ind, unsigned, IT, 1);
    RUN(imad_dep, unsigned, IT, 1);  RUN(imad_ind, unsigned, IT, 1);
    RUN(iadd3_dep, unsigned, IT, 1); RUN(iadd3_ind, unsigned, IT, 1);
    RUN(shl_dep, unsigned, IT, 1);   RUN(shl_ind, unsigned, IT, 1);
    RUN(shfl_idx_dep, unsigned, IT, 1);  RUN(shfl_idx_ind, unsigned, IT, 1);
    RUN(shfl_bfly_dep, unsigned, IT, 1); RUN(shfl_bfly_ind, unsigned, IT, 1);
    RUN(hfma2_dep, unsigned, IT, 1); RUN(hfma2_ind, unsigned, IT, 1);
    RUN(ffma_dep, unsigned, IT, 1);  RUN(ffma_ind, unsigned, IT, 1);
    RUN(fadd_dep, unsigned, IT, 1);  RUN(fadd_ind, unsigned, IT, 1);
    RUN(cvt_rt_dep, unsigned, IT, 2); RUN(cvt_rt_ind, unsigned, IT, 2);   // per SASS instruction (2 per statement)
    RUN(h22f2_dep, unsigned, IT, 3); RUN(h22f2_ind, unsigned, IT, 3);     // per SASS instruction (2 HADD2.F32 + 1 LOP3 per statement)
    RUN(hmma_f32_dep, float, ITM, 1); RUN(hmma_f32_ind, float, ITM, 1);
    RUN(hmma_f16_dep, float, ITM, 1); RUN(hmma_f16_ind, float, ITM, 1);
    RUN(spmma_f32_dep, float, ITM, 1); RUN(spmma_f32_ind, float, ITM, 1);
    RUN(spmma_f16_dep, float, ITM, 1); RUN(spmma_f16_ind, float, ITM, 1);
    return 0;
}
