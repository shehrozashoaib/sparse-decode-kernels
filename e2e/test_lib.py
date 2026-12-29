"""Unit test: every plugin vs torch on a random le2of4 / 2:4 mask at N = 1, 8, 32 (needs the GPU lock)."""
import sys, torch
sys.path.insert(0, "../weights/scripts")
from maskstats import le2of4_rows_mask, n_m_mask, topk_rows_mask
import sparse_lib as sl
torch.manual_seed(0)
print("plugins:", sl.kernels())
M, K = 4096, 11008
W = torch.randn(M, K, dtype=torch.float16)
score = torch.rand(M, K)
cases = [("k2_comp24", le2of4_rows_mask(score, 0.7)), ("k2_comp24_w4", le2of4_rows_mask(score, 0.7)),
         ("k1_rowgather", topk_rows_mask(score, 0.7)), ("k0_sp24", n_m_mask(score)), ("cusparselt_24", n_m_mask(score))]
X = torch.randn(32, K, dtype=torch.float16, device="cuda")
for name, mask in cases:
    Wm = W * mask.to(W.dtype)
    lin = sl.SparseLinear(name, Wm, mask)
    ref = (X.float() @ Wm.cuda().float().T)
    for N in (1, 8, 32):
        if not lin.p.supports(N):
            print(f"{name:16s} N={N:2d} unsupported"); continue
        y = lin(X[:N]).float()
        err = (y - ref[:N]).abs().max().item() / ref[:N].abs().max().item()
        # graph capture check
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(2): lin(X[:N])
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            yg = lin(X[:N])
        g.replay(); torch.cuda.synchronize()
        errg = (yg.float() - ref[:N]).abs().max().item() / ref[:N].abs().max().item()
        print(f"{name:16s} N={N:2d} bits/w={8*lin.p.bytes/(M*K):5.2f} max_rel_err={err:.2e} graph={errg:.2e} {'PASS' if max(err,errg) < (3e-2 if 'w4' in name else 1e-2) else 'FAIL'}")
    lin.p.release()

# several matrices of different shapes live at once, launched alternately (the end-to-end use)
print("--- multi-matrix interleave")
score2 = torch.rand(11008, 4096); W2 = torch.randn(11008, 4096, dtype=torch.float16)
for name, mk1, mk2 in [("k2_comp24", le2of4_rows_mask(score, 0.7), le2of4_rows_mask(score2, 0.7)),
                       ("k1_rowgather", topk_rows_mask(score, 0.7), topk_rows_mask(score2, 0.7)),
                       ("k0_sp24", n_m_mask(score), n_m_mask(score2)), ("cusparselt_24", n_m_mask(score), n_m_mask(score2))]:
    A = sl.SparseLinear(name, W * mk1.half(), mk1); B = sl.SparseLinear(name, W2 * mk2.half(), mk2)
    refA = X.float() @ (W * mk1.half()).cuda().float().T; X2 = torch.randn(32, 4096, dtype=torch.float16, device="cuda")
    refB = X2.float() @ (W2 * mk2.half()).cuda().float().T
    ok = True
    for N in (1, 8, 32):
        for _ in range(2):
            ea = ((A(X[:N]).float() - refA[:N]).abs().max() / refA.abs().max()).item()
            eb = ((B(X2[:N]).float() - refB[:N]).abs().max() / refB.abs().max()).item()
            ok &= max(ea, eb) < 1e-2
    print(f"{name:16s} two shapes interleaved: {'PASS' if ok else 'FAIL'}")
    A.p.release(); B.p.release()
