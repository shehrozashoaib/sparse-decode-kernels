"""Run an e2e/ script with the cuSPARSELt plan bug worked around. usage: cd e2e; python ../slurm/run_e2e_fixed.py decode_bench.py <args>
cusparselt_24 holds ONE plan per matrix, for the last N prepared, but sparse_lib.Packed.prepare() skips any N it has seen before,
so going back to an earlier N (e.g. the 32-row prefill after an N=1 decode) launches a plan of the wrong size.
Here the plan is rebuilt whenever N changes. Within a timed decode N is constant, so nothing is added to the timings."""
import ctypes, os, runpy, sys
# Same cuSPARSELt (0.8.0) everywhere: torch links its own 0.7.1 under the same library name and would win, so preload ours and verify.
LT = os.path.expanduser("~/venvs/vllm/lib/python3.12/site-packages/nvidia/cusparselt/lib/libcusparseLt.so.0")
if os.environ.get("LD_PRELOAD") != LT:
    os.environ["LD_PRELOAD"] = LT
    os.execv(sys.executable, [sys.executable] + sys.argv)
sys.path.insert(0, os.getcwd())
import sparse_lib as sl
# torch may also map its own copy; what counts is the one the process-wide symbol lookup (which binds libsparse.so) resolves to.
class _DlInfo(ctypes.Structure):
    _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p), ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]


_g = ctypes.CDLL(None)
for _f in ("cusparseLtInit", "cusparseLtMatmulPlanInit", "cusparseLtMatmulSearch", "cusparseLtMatmul"):
    _i = _DlInfo(); _g.dladdr(ctypes.cast(getattr(_g, _f), ctypes.c_void_p), ctypes.byref(_i))
    if os.path.realpath(_i.fname.decode()) != os.path.realpath(LT): sys.exit(f"wrong cuSPARSELt: {_f} -> {_i.fname}")
print("cuSPARSELt 0.8.0 in use:", LT, flush=True)

_orig = sl.Packed.prepare


def prepare(self, N):
    if self.kernel == "cusparselt_24" and getattr(self, "_last_N", None) != N:
        self._prepared.discard(N)
        self._last_N = N
    _orig(self, N)


if os.environ.get("NOFIX") != "1": sl.Packed.prepare = prepare
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
