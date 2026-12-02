#pragma once
// Kernel plugin interface for the common benchmark harness (see README.md).
//
// Every candidate kernel is one subclass of Kernel in kernels/<name>/plugin.cu, registered with
// REGISTER_KERNEL. The harness (bench.cu) owns the data and the protocol; the plugin owns its weight
// format and its launch. Shapes: W is M x K (out x in), X is N x K row-major fp16 (token-major, k
// contiguous), Y is N x M row-major (Y[n][m] = sum_k W[m][k] X[n][k]) fp32, or fp16 if y_half().
// X and Y are allocated with at least 32 rows, so a plugin may read/write rows N..31 (e.g. to pad N).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x)                                                                          \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

// One device-resident copy of the packed weights. The harness makes several (replicas) to defeat L2.
struct Packed {
    size_t bytes = 0;         // bytes the kernel reads per forward pass: -> bits/weight and GB/s
    std::vector<void*> dev;   // cudaMalloc'd buffers; the harness cudaFree()s them after release()
    void* state = nullptr;    // plugin-private (descriptors, plans, workspaces); freed in release()
};

struct Kernel {
    virtual ~Kernel() {}
    virtual const char* name() const = 0;
    // Which batch sizes this kernel handles (N <= 32 in the sweeps).
    virtual bool supports(int N) const { return true; }
    // Which masks this kernel handles (e.g. 2:4 only). mask[m*K+k] = 1 kept, 0 pruned.
    virtual bool supports_mask(const uint8_t* mask, int M, int K) const { return true; }
    // Encode W (dense fp16 row-major M x K, pruned entries already zero) into device buffers.
    // Called once per replica, outside timing. Must set Packed::bytes.
    virtual Packed pack(const half* W, const uint8_t* mask, int M, int K) = 0;
    // Optional per-N setup outside timing (library plans, algorithm search, workspaces).
    virtual void prepare(Packed& p, int N) {}
    // The timed call. Enqueue on stream s only (no sync, no allocation): it is captured into a graph.
    virtual void launch(const Packed& p, const half* X, int N, void* Y, cudaStream_t s) = 0;
    virtual void release(Packed& p) {}
    // Y must be zeroed before launch (split-K atomics). The memset is inside the timed region.
    virtual bool zero_y() const { return false; }
    // Writes fp16 Y instead of fp32 (library constraint, e.g. cuSPARSELt).
    virtual bool y_half() const { return false; }
    // Launches cannot be captured into a CUDA graph; the harness then times direct launches.
    virtual bool graph_safe() const { return true; }
    // Lossy formats (quantised values): fill W_eff (M x K fp16 row-major) with the weights the kernel
    // effectively multiplies with and return true; the harness then checks correctness against an fp32
    // reference of W_eff and reports the quantisation error (reference(W_eff) vs reference(W)) separately.
    virtual bool effective_weights(const Packed& p, int M, int K, half* W_eff) const { return false; }
};

void register_kernel(Kernel* k);  // defined in bench.cu
#define REGISTER_KERNEL(T)                                     \
    static struct T##_registrar {                              \
        T##_registrar() { static T k; register_kernel(&k); }   \
    } T##_registrar_instance;

// Helpers for plugins.
template <class T>
inline T* dev_upload(const T* src, size_t n, Packed& p) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(T) + 16));
    if (n) CUDA_CHECK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    p.dev.push_back(d);
    return d;
}
template <class T>
inline T* dev_upload(const std::vector<T>& v, Packed& p) { return dev_upload(v.data(), v.size(), p); }
inline void* dev_alloc(size_t bytes, Packed& p) {
    void* d;
    CUDA_CHECK(cudaMalloc(&d, bytes + 16));
    p.dev.push_back(d);
    return d;
}
