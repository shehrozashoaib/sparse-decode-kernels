"""cuSPARSELt with N going back to an earlier value (the case test_lib.py does not cover)."""
import sys, torch
sys.path.insert(0, "../weights/scripts")
from maskstats import n_m_mask
import sparse_lib as sl
torch.manual_seed(0); M, K = 4096, 4096
mk = n_m_mask(torch.rand(M, K)); W = torch.randn(M, K, dtype=torch.float16) * mk.half()
X = torch.randn(32, K, dtype=torch.float16, device="cuda"); ref = X.float() @ W.cuda().float().T
bad = 0
for name in ("cusparselt_24", "k0_sp24", "k2_comp24"):
    lin = sl.SparseLinear(name, W, mk)
    for N in (32, 1, 32, 8, 32, 1):
        sl._ybuf(M, lin.p.y_half).zero_()
        e = ((lin(X[:N]).float() - ref[:N]).abs().max(1).values / ref.abs().max())
        ok = int((e < 1e-2).sum()); bad += ok != N
        print(f"{name:14s} N={N:2d} correct rows {ok}/{N} {'PASS' if ok == N else 'WRONG'}")
sys.exit(bad > 0)
