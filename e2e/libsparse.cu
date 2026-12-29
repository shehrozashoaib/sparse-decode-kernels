// C shim around the harness kernel plugins (harness/plugin.h) so PyTorch can drive them through ctypes.
// Every function enqueues on the stream it is given and allocates nothing in launch, so a decode step that
// calls sp_launch() can be captured into a CUDA graph exactly like the harness does.
#include "plugin.h"

#include <cstring>
#include <mutex>
#include <string>

static std::vector<Kernel*>& registry() { static std::vector<Kernel*> r; return r; }
void register_kernel(Kernel* k) { registry().push_back(k); }

struct Handle { Kernel* k; Packed p; int M, K; };

extern "C" {
// comma-separated names of the registered plugins
int sp_list(char* buf, int n) {
    std::string s;
    for (Kernel* k : registry()) { if (!s.empty()) s += ","; s += k->name(); }
    if ((int)s.size() + 1 > n) return -1;
    std::memcpy(buf, s.c_str(), s.size() + 1);
    return (int)s.size();
}
// W: host fp16 M x K row-major with pruned entries zero; mask: host uint8 M x K (1 = kept). NULL if the
// plugin does not exist or rejects the mask/shape.
void* sp_pack(const char* name, const void* W, const uint8_t* mask, int M, int K) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    for (Kernel* k : registry()) {
        if (std::strcmp(k->name(), name)) continue;
        if (!k->supports_mask(mask, M, K)) return nullptr;
        Handle* h = new Handle;
        h->k = k; h->M = M; h->K = K;
        h->p = k->pack(reinterpret_cast<const half*>(W), mask, M, K);
        return h;
    }
    return nullptr;
}
int sp_supports_n(void* h, int N) { return ((Handle*)h)->k->supports(N); }
int sp_zero_y(void* h) { return ((Handle*)h)->k->zero_y(); }
int sp_y_half(void* h) { return ((Handle*)h)->k->y_half(); }
int sp_graph_safe(void* h) { return ((Handle*)h)->k->graph_safe(); }
long long sp_bytes(void* h) { return (long long)((Handle*)h)->p.bytes; }
void sp_prepare(void* h, int N) { Handle* H = (Handle*)h; H->k->prepare(H->p, N); }
// X: device fp16, at least 32 rows x K; Y: device fp32 (or fp16 if y_half) at least 32 rows x M.
// Y is zeroed here when the kernel needs it (split-K atomics), on the same stream.
void sp_launch(void* h, const void* X, int N, void* Y, void* stream) {
    Handle* H = (Handle*)h;
    cudaStream_t s = (cudaStream_t)stream;
    if (H->k->zero_y()) CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t)N * H->M * (H->k->y_half() ? 2 : 4), s));
    H->k->launch(H->p, reinterpret_cast<const half*>(X), N, Y, s);
}
void sp_release(void* h) {
    Handle* H = (Handle*)h;
    H->k->release(H->p);
    for (void* d : H->p.dev) cudaFree(d);
    delete H;
}
}
