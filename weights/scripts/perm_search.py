"""Input-channel (column) permutation search for the <=2-of-4 constraint.

Given the unconstrained Wanda mask R (M x K, per-row top-k) find a permutation of the K input columns that minimises
    excess(perm) = sum_rows sum_groups max(0, |kept in group| - 2)      (groups = 4 consecutive permuted columns)
which is exactly the number of kept weights that a greedy <=2-of-4 mask must displace in the permuted order. We also
report the number of over-full groups (count > 2). The permutation is shared by all M rows (it is applied to x at run time).

Algorithm: (a) sort columns by kept-count (density), split into 4 quartiles, build group g from one column of each quartile
in snake order (densest with sparsest); (b) local search: batches of candidate column swaps (one column drawn from a group
proportionally to its cost, one uniformly), exact batched delta evaluation, accept the best non-conflicting improving swaps,
until the time budget is exhausted. Works on CPU or GPU (same code, torch).
Related: Pool & Yu, NeurIPS 2021 (channel permutations for 2:4, maximise retained magnitude); here the objective is the
conflict count of a given unstructured mask, and the mask is then re-pruned under the constraint in the permuted order.
"""
import time
import torch


def group_counts(R, perm):
    M, K = R.shape
    return R[:, perm].view(M, K // 4, 4).sum(2, dtype=torch.int16)


def objective(R, perm):
    C = group_counts(R, perm)
    ex = torch.clamp(C - 2, min=0)
    return int(ex.sum().item()), int((C > 2).sum().item())


def interleave_init(R):
    K = R.shape[1]
    G = K // 4
    order = torch.argsort(R.sum(0, dtype=torch.int32), descending=True)   # densest first
    q = [order[i * G:(i + 1) * G] for i in range(4)]
    rev = torch.arange(G - 1, -1, -1, device=R.device)
    perm = torch.stack([q[0], q[1][rev], q[2], q[3][rev]], 1).reshape(-1)  # group g = (q0[g], q1[G-1-g], q2[g], q3[G-1-g])
    return perm


def local_search(R, perm, budget_s, batch=2048, seed=0, log=None):
    """R: (M,K) uint8 tensor, perm: (K,) long. Returns improved perm (same device). In-place safe (perm is cloned)."""
    dev = R.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    M, K = R.shape
    G = K // 4
    perm = perm.clone()
    C = group_counts(R, perm)                                   # (M, G) int16
    cost_g = torch.clamp(C - 2, min=0).sum(0).float()           # (G,)
    t0 = time.time()
    n_acc = n_rounds = 0
    while time.time() - t0 < budget_s:
        n_rounds += 1
        w = cost_g + 1e-3
        g1 = torch.multinomial(w.cpu(), batch, replacement=True, generator=g).to(dev)
        g2 = torch.randint(0, G, (batch,), generator=g).to(dev)
        a = g1 * 4 + torch.randint(0, 4, (batch,), generator=g).to(dev)
        b = g2 * 4 + torch.randint(0, 4, (batch,), generator=g).to(dev)
        Ra = R[:, perm[a]].to(torch.int16)
        Rb = R[:, perm[b]].to(torch.int16)
        d = Ra - Rb                                              # moving b into g1 and a into g2 changes C1 by -d, C2 by +d
        C1 = C[:, g1]; C2 = C[:, g2]
        delta = (torch.clamp(C1 - d - 2, min=0) - torch.clamp(C1 - 2, min=0)
                 + torch.clamp(C2 + d - 2, min=0) - torch.clamp(C2 - 2, min=0)).sum(0)
        delta[g1 == g2] = 0
        imp = torch.nonzero(delta < 0).flatten()
        if imp.numel() == 0:
            continue
        order = imp[torch.argsort(delta[imp])]
        used = torch.zeros(G, dtype=torch.bool, device=dev)
        for i in order.tolist():
            x, y = int(g1[i]), int(g2[i])
            if used[x] or used[y]:
                continue
            used[x] = used[y] = True
            pa, pb = int(a[i]), int(b[i])
            perm[pa], perm[pb] = perm[pb].item(), perm[pa].item()
            C[:, x] -= d[:, i]; C[:, y] += d[:, i]
            cost_g[x] = torch.clamp(C[:, x] - 2, min=0).sum().float()
            cost_g[y] = torch.clamp(C[:, y] - 2, min=0).sum().float()
            n_acc += 1
        if log and n_rounds % 50 == 0:
            log(f"  t={time.time()-t0:5.1f}s rounds={n_rounds} swaps={n_acc} excess={int(cost_g.sum().item())}")
    return perm, {"rounds": n_rounds, "swaps": n_acc, "seconds": time.time() - t0}


def search(R, budget_s, seed=0, log=None):
    """Full pipeline. Returns perm (long, on R.device) and a dict of before/after objectives."""
    M, K = R.shape
    ident = torch.arange(K, device=R.device)
    ex0, of0 = objective(R, ident)
    perm = interleave_init(R)
    ex1, of1 = objective(R, perm)
    perm, info = local_search(R, perm, budget_s, seed=seed, log=log)
    ex2, of2 = objective(R, perm)
    kept = int(R.sum().item()); groups = M * (K // 4)
    stats = {"excess_identity": ex0, "excess_interleave": ex1, "excess_final": ex2,
             "overfull_identity": of0, "overfull_interleave": of1, "overfull_final": of2,
             "excess_frac_identity": ex0 / kept, "excess_frac_final": ex2 / kept,
             "overfull_frac_identity": of0 / groups, "overfull_frac_interleave": of1 / groups, "overfull_frac_final": of2 / groups,
             "kept": kept, **info}
    return perm, stats


def invert(perm):
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    return inv


if __name__ == "__main__":   # quick CPU test on an exported layer
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from maskstats import topk_rows_mask, le2of4_rows_mask, displaced_frac
    c = torch.load(sys.argv[1], weights_only=False)
    name = sys.argv[2]; s = float(sys.argv[3]); budget = float(sys.argv[4]); dev = sys.argv[5] if len(sys.argv) > 5 else "cpu"
    T = c["targets"][name]
    W = T["weight"].to(dev); S = W.float().abs() * T["xnorm"].to(dev).view(1, -1)
    R = topk_rows_mask(S, s)
    dens = R.float().mean(0)
    print(f"{name} {tuple(W.shape)} s={s}: column density quantiles 1/10/50/90/99%:",
          [round(float(torch.quantile(dens, q)), 3) for q in (0.01, 0.1, 0.5, 0.9, 0.99)])
    perm, st = search(R, budget, log=print)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()})
    m_plain = le2of4_rows_mask(S, s); m_perm = le2of4_rows_mask(S[:, perm], s)[:, invert(perm)]
    print(f"displaced vs wanda: le2of4 {displaced_frac(m_plain, R):.4f}  le2of4_perm {displaced_frac(m_perm, R):.4f}; "
          f"retained score frac: le2of4 {float((S*m_plain).sum()/(S*R).sum()):.4f} le2of4_perm {float((S*m_perm).sum()/(S*R).sum()):.4f}")
