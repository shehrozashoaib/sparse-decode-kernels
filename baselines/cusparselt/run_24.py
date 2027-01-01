"""cuSPARSELt 2:4 (and CUTLASS 2:4) + cuBLAS dense via torch, cold L2, same CSV format as the C++ drivers.

Adapted from /home/shehroz/sparse_llm/profile/profile_24.py (same product Y[M x N] = W[M x K] X[K x N], same
2:4 magnitude pruning, same 256 MB READ flush between launches). cuSPARSELt needs N % 8 == 0, so 2:4 rows exist for
N in {8, 16, 32} only; cuBLAS is recorded at N in {1, 2, 4, 8, 16, 32}.

    python run_24.py --out ../results/cusparselt.csv [--shapes 4096x4096,11008x4096,...] [--iters 50]
"""
import argparse
import ctypes
import os
import statistics
import subprocess
import sys
import time

# torch ships its own cuSPARSELt (0.7.1 in torch 2.10+cu128). To time another version, name its library in $CUSPARSELT_LIB or in lib_path.txt
# next to this file; it is preloaded (same soname, so it wins) and the version actually bound is written into every row's notes.
_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib_path.txt")
LT_LIB = os.environ.get("CUSPARSELT_LIB") or (open(_cfg).read().strip() if os.path.exists(_cfg) else "")
if LT_LIB and os.environ.get("LD_PRELOAD") != LT_LIB:
    if not os.path.exists(LT_LIB):
        sys.exit(f"cuSPARSELt library not found: {LT_LIB}")
    os.environ["LD_PRELOAD"] = LT_LIB
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)

import torch
from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="4096x4096,11008x4096,4096x11008,16384x4096,4096x16384")
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--out", required=True)
ap.add_argument("--dense", help="real weights: fp16 row-major M x K file (with --mask, --M, --K, --tag)")
ap.add_argument("--mask", help="uint8 M x K mask, 1 = kept; must be a valid 2:4 pattern along K")
ap.add_argument("--M", type=int)
ap.add_argument("--K", type=int)
ap.add_argument("--tag", help="model,layer,method -> extra CSV columns")
ap.add_argument("--N", default="1,2,4,8,16,32")
args = ap.parse_args()
import numpy as np
dev = "cuda"


def lt_version():
    torch.cuda.init()
    g, h = ctypes.CDLL(None), ctypes.c_void_p()
    try:
        g.cusparseLtInit
    except AttributeError:  # not preloaded: torch's own copy is only visible inside torch
        return "torch-bundled"
    v = []
    assert g.cusparseLtInit(ctypes.byref(h)) == 0
    for part in (0, 1, 2):  # CUSPARSELT_VERSION_MAJOR / MINOR / PATCH components
        x = ctypes.c_int()
        assert g.cusparseLtGetProperty(part, ctypes.byref(x)) == 0
        v.append(str(x.value))
    g.cusparseLtDestroy(ctypes.byref(h))
    return ".".join(v)


LT_VERSION = lt_version()
print("cuSPARSELt", LT_VERSION)
HEADER = ("kernel,source,M,K,N,sparsity,us_median,us_p10,us_p90,format_bits_per_weight,effective_GBps,"
          "dense_equiv_GBps,sm_clock_MHz,notes" + (",model,layer,method" if args.tag else "") + "\n")
EXTRA = ("," + args.tag) if args.tag else ""
if not os.path.exists(args.out) or os.path.getsize(args.out) == 0:
    with open(args.out, "w") as f:
        f.write(HEADER)


def sm_clock():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


flush = torch.ones(256 << 20, dtype=torch.uint8, device=dev)


def timed(fn, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        flush.sum()
        fn()
    torch.cuda.synchronize()
    ts, clk = [], 0
    for i in range(iters):
        flush.sum()  # READ 256 MB: evicts W from L2 without leaving dirty lines behind
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end) * 1e3)
        if i == iters // 2:
            clk = sm_clock()
    ts.sort()
    return ts[len(ts) // 2], ts[int(len(ts) * 0.1)], ts[int(len(ts) * 0.9)], clk


def row(kernel, source, M, K, N, sparsity, t, nbytes, notes):
    med, p10, p90, clk = t
    bits = 8 * nbytes / (M * K)
    line = (f"{kernel},{source},{M},{K},{N},{sparsity},{med:.2f},{p10:.2f},{p90:.2f},{bits:.3f},"
            f"{nbytes / med / 1e3:.1f},{M * K * 2 / med / 1e3:.1f},{clk},{notes}{EXTRA}\n")
    with open(args.out, "a") as f:
        f.write(line)
    print(line, end="")


shapes = [f"{args.M}x{args.K}"] if args.dense else args.shapes.split(",")
for shape in shapes:
    M, K = (int(v) for v in shape.split("x"))
    if args.dense:  # real pruned weights: dense * mask (the mask is expected to be 2:4 along K)
        W = torch.from_numpy(np.fromfile(args.dense, dtype=np.float16).reshape(M, K)).to(dev)
        mk = torch.from_numpy(np.fromfile(args.mask, dtype=np.uint8).reshape(M, K)).to(dev)
        W24 = (W * mk.to(W.dtype)).contiguous()
        if (mk.view(M, K // 4, 4).sum(-1) > 2).any():
            raise SystemExit("mask is not 2:4 along K")
    else:
        torch.manual_seed(0)
        W = torch.randn(M, K, device=dev, dtype=torch.float16)
        g = W.view(M, K // 4, 4)
        keep = g.abs().argsort(dim=-1, descending=True)[..., :2]
        mask = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, keep, True)
        W24 = (g * mask).view(M, K).contiguous()
    SparseSemiStructuredTensor._FORCE_CUTLASS = False
    Ws_lt = to_sparse_semi_structured(W24)
    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    Ws_ct = to_sparse_semi_structured(W24)
    SparseSemiStructuredTensor._FORCE_CUTLASS = False
    dense_bytes = W.numel() * 2
    lt_bytes = Ws_lt.packed.numel() * Ws_lt.packed.element_size()
    ct_bytes = sum(t.numel() * t.element_size() for t in (Ws_ct.packed, Ws_ct.meta) if t is not None)
    print(f"W {M}x{K}: cuSPARSELt packed {8 * lt_bytes / W.numel():.2f} b/w, CUTLASS packed+meta {8 * ct_bytes / W.numel():.2f} b/w")

    for N in (int(v) for v in args.N.split(",")):
        xt = torch.randn(K, N, device=dev, dtype=torch.float16)
        t = timed(lambda: W @ xt, args.iters)
        row("cublas_dense_fp16", "torch", M, K, N, 0, t, dense_bytes, "torch W@X fp16 (fp32 acc)")
        if N % 8:
            continue
        y_ref = (W24 @ xt).float()
        try:
            r = torch._cslt_sparse_mm_search(Ws_lt.packed, xt)
            alg = r if isinstance(r, int) else tuple(int(v) for v in r)
        except Exception as e:
            alg = None
        def lt_best():
            if isinstance(alg, int):
                return torch._cslt_sparse_mm(Ws_lt.packed, xt, alg_id=alg)
            if isinstance(alg, tuple):
                return torch._cslt_sparse_mm(Ws_lt.packed, xt, alg_id=alg[0], split_k=alg[1], split_k_mode=alg[2])
            return Ws_lt @ xt
        for name, fn, nbytes, note in (("cusparselt_24", lambda: Ws_lt @ xt, lt_bytes, "torch default alg"),
                                       ("cusparselt_24_best", lt_best, lt_bytes, f"alg search -> {alg}"),
                                       ("cutlass_24", lambda: Ws_ct @ xt, ct_bytes, "torch CUTLASS backend")):
            err = (fn().float() - y_ref).abs().max().item() / y_ref.abs().max().item()
            t = timed(fn, args.iters)
            row(name, "official", M, K, N, 50, t, nbytes, f"{note};lt={LT_VERSION};max_rel_err={err:.1e}".replace(",", ";"))
