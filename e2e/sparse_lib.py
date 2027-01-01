"""ctypes wrapper of libsparse.so (the harness plugins) and a drop-in nn.Linear replacement.

SparseLinear keeps the packed weights on the device and calls the plugin's launch on torch's current stream,
so a model built from SparseLinear modules can be captured into a CUDA graph. X and Y scratch buffers are
32 rows (the harness contract: plugins may touch rows N..31) and are shared per (K) / (M) across modules,
which is safe because launches are stream-ordered and each output is converted to a fresh fp16 tensor
before the next launch.
"""
import ctypes, os
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_HERE, "libsparse.so"))
_lib.sp_list.restype = ctypes.c_int
_lib.sp_list.argtypes = [ctypes.c_char_p, ctypes.c_int]
_lib.sp_pack.restype = ctypes.c_void_p
_lib.sp_pack.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
for f in ("sp_zero_y", "sp_y_half", "sp_graph_safe"):
    getattr(_lib, f).restype = ctypes.c_int
    getattr(_lib, f).argtypes = [ctypes.c_void_p]
_lib.sp_supports_n.restype = ctypes.c_int
_lib.sp_supports_n.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.sp_bytes.restype = ctypes.c_longlong
_lib.sp_bytes.argtypes = [ctypes.c_void_p]
_lib.sp_prepare.restype = None
_lib.sp_prepare.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.sp_launch.restype = None
_lib.sp_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
_lib.sp_release.restype = None
_lib.sp_release.argtypes = [ctypes.c_void_p]


def kernels():
    buf = ctypes.create_string_buffer(4096)
    _lib.sp_list(buf, 4096)
    return buf.value.decode().split(",")


_scratch_x, _scratch_y = {}, {}


def _xbuf(K):
    if K not in _scratch_x:
        _scratch_x[K] = torch.zeros(32, K, dtype=torch.float16, device="cuda")
    return _scratch_x[K]


def _ybuf(M, half):
    key = (M, half)
    if key not in _scratch_y:
        _scratch_y[key] = torch.zeros(32, M, dtype=torch.float16 if half else torch.float32, device="cuda")
    return _scratch_y[key]


class Packed:
    """One packed weight matrix. W (M x K fp16, pruned entries zero) and mask (M x K uint8) on the host."""

    def __init__(self, kernel: str, W: torch.Tensor, mask: torch.Tensor):
        assert W.dtype == torch.float16 and mask.dtype == torch.uint8 and W.shape == mask.shape
        W = W.contiguous().cpu(); mask = mask.contiguous().cpu()
        self._keep = (W, mask)  # K1 caches encodings by host pointer: keep both alive while the handle lives
        self.M, self.K = W.shape
        self.kernel = kernel
        self.h = _lib.sp_pack(kernel.encode(), W.data_ptr(), mask.data_ptr(), self.M, self.K)
        if not self.h:
            raise ValueError(f"{kernel} rejects this mask / shape ({self.M} x {self.K})")
        self.zero_y = bool(_lib.sp_zero_y(self.h))
        self.y_half = bool(_lib.sp_y_half(self.h))
        self.bytes = int(_lib.sp_bytes(self.h))
        self._prepared = set()

    def supports(self, N):
        return bool(_lib.sp_supports_n(self.h, N))

    def prepare(self, N):
        # cusparselt_24 holds one plan per matrix, for the last N prepared: going back to an earlier N (the 32-row
        # prefill after an N = 1 decode) must rebuild it, or the library computes only the smaller plan's rows.
        # N is constant inside a timed decode, so this never runs there. The other plugins keep every N they prepared.
        if self.kernel == "cusparselt_24" and N not in self._prepared:
            self._prepared.clear()
        if N not in self._prepared:
            _lib.sp_prepare(self.h, N)
            self._prepared.add(N)

    def launch(self, X: torch.Tensor, N: int, Y: torch.Tensor):
        """X: (>=32, K) fp16 cuda, Y: (>=32, M) fp32 (fp16 if y_half) cuda; enqueues on the current stream."""
        _lib.sp_launch(self.h, X.data_ptr(), N, Y.data_ptr(), torch.cuda.current_stream().cuda_stream)

    def release(self):
        if self.h:
            _lib.sp_release(self.h)
            self.h = None
            self._keep = None

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class SparseLinear(torch.nn.Module):
    """y = x W^T (+ b) with W held in the plugin's format. x: (..., K) fp16 with at most 32 rows in total."""

    def __init__(self, kernel: str, W: torch.Tensor, mask: torch.Tensor, bias=None):
        super().__init__()
        self.p = Packed(kernel, W, mask)
        self.in_features, self.out_features = self.p.K, self.p.M
        self.bias = None if bias is None else torch.nn.Parameter(bias.detach().clone().to("cuda", torch.float16), requires_grad=False)

    def _run(self, x2):
        N = x2.shape[0]
        xb = _xbuf(self.p.K)
        xb[:N].copy_(x2)
        yb = _ybuf(self.p.M, self.p.y_half)
        self.p.prepare(N)
        self.p.launch(xb, N, yb)
        return yb[:N].to(torch.float16) if not self.p.y_half else yb[:N].clone()

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        N = x2.shape[0]
        if N > 32:  # prefill: the kernels are decode kernels (N <= 32); run them in 32-row chunks, untimed
            y = torch.cat([self._run(x2[i:i + 32]) for i in range(0, N, 32)], 0)
        else:
            y = self._run(x2)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], self.p.M)
