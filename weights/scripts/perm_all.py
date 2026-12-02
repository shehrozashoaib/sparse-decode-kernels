"""Compute and cache a <=2-of-4 column permutation for EVERY decoder Linear of a model at one sparsity (GPU, via gpu_run.sh).
The unconstrained Wanda mask R is computed from the cached calibration norms (tmp/ppl_<tag>/allnorms.pt, same as PPL runs);
perm_search.search() runs for --budget seconds per layer. Output: <out>.pt = {module_name: {"perm": int32 K-vector, stats...}}.
--shared-blocks L1,L2,...: additionally search ONE permutation shared by q/k/v (and gate/up) of those blocks (concatenated R)
and record its objective versus the per-layer optimum (the kernel can then use one gather of x for all three projections).
usage: perm_all.py <repo> <work_dir> <sparsity> <budget_s> <out.pt> [--shared-blocks 0,16,31] [--shared-budget 30]
"""
import argparse, json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskstats import topk_rows_mask
from perm_search import search, objective, invert
from ppl_eval import target_linears, all_norms, USE_ST

SHARED = [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj"), ("fc1",)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo"); p.add_argument("work"); p.add_argument("sparsity", type=float); p.add_argument("budget", type=float)
    p.add_argument("out"); p.add_argument("--shared-blocks", default=""); p.add_argument("--shared-budget", type=float, default=30)
    p.add_argument("--only", default="", help="comma list of substrings; restrict to matching modules")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.repo, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(a.repo, torch_dtype=torch.float16, device_map="cuda", low_cpu_mem_usage=True,
                                                 use_safetensors=USE_ST(a.repo))
    model.eval()
    targets = target_linears(model)
    xnorm = all_norms(model, tok, targets, a.work, 128, 2048, 0)
    out = torch.load(a.out) if os.path.exists(a.out) else {}
    names = [n for n in targets if not a.only or any(s in n for s in a.only.split(","))]
    print(f"model loaded ({time.time()-t0:.0f}s); {len(names)} layers, budget {a.budget}s each", flush=True)
    masks = {}
    for i, n in enumerate(names):
        if n in out and "perm" in out[n]:
            continue
        W = targets[n].weight.data
        S = W.float().abs() * xnorm[n].cuda().view(1, -1)
        R = topk_rows_mask(S, a.sparsity)
        perm, st = search(R, a.budget)
        out[n] = {"perm": perm.to(torch.int32).cpu(), **st, "sparsity": a.sparsity, "budget_s": a.budget}
        print(f"[{i+1}/{len(names)}] {n} {tuple(W.shape)} excess {st['excess_frac_identity']:.4f} -> {st['excess_frac_final']:.4f} "
              f"(overfull {st['overfull_frac_identity']:.4f} -> {st['overfull_frac_final']:.4f}, {st['swaps']} swaps)", flush=True)
        if (i + 1) % 16 == 0:
            torch.save(out, a.out)
    torch.save(out, a.out)
    if a.shared_blocks:
        for L in [int(x) for x in a.shared_blocks.split(",")]:
            for grp in SHARED:
                mem = [n for n in targets if f".{L}." in n and any(n.endswith(g) for g in grp)]
                if len(mem) < 2:
                    continue
                Rs = []
                for n in mem:
                    W = targets[n].weight.data
                    Rs.append(topk_rows_mask(W.float().abs() * xnorm[n].cuda().view(1, -1), a.sparsity))
                R = torch.cat(Rs, 0)
                perm, st = search(R, a.shared_budget)
                # objective of the shared perm on each member vs that member's own perm
                per = {}
                for n, Rn in zip(mem, Rs):
                    ex_sh, of_sh = objective(Rn, perm)
                    own = out[n]
                    per[n] = {"excess_frac_shared": ex_sh / own["kept"], "excess_frac_own": own["excess_frac_final"],
                              "excess_frac_identity": own["excess_frac_identity"]}
                key = f"shared:{mem[0].rsplit('.',1)[0]}:{'+'.join(m.rsplit('.',1)[1] for m in mem)}"
                out[key] = {"perm": perm.to(torch.int32).cpu(), "members": mem, **st, "per_member": per, "sparsity": a.sparsity,
                            "budget_s": a.shared_budget}
                print(f"{key}: shared excess {st['excess_frac_identity']:.4f} -> {st['excess_frac_final']:.4f}; per member own/shared: " +
                      ", ".join(f"{m.rsplit('.',1)[1]} {v['excess_frac_own']:.4f}/{v['excess_frac_shared']:.4f}" for m, v in per.items()), flush=True)
        torch.save(out, a.out)
    print(f"DONE {a.out} total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
