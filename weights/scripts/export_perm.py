"""Export wanda_le2of4_perm masks + permutations for the exported blocks of a model tag.

For every exported layer and sparsity: start from the whole-model GPU permutation cache if present (tmp/perm_<tag>/s<pct>.pt,
from perm_all.py), continue the local search on CPU for --budget seconds (60 s default, as specified), re-prune with the
<=2-of-4 constraint in the permuted order, and write
   <tag>/<layer>.wanda_le2of4_perm.s<pct>.mask.bin   uint8 M x K in the STORED (original) column order
   <tag>/<layer>.wanda_le2of4_perm.s<pct>.perm.bin   int32 K-vector: W_perm = W[:, perm], x_perm = x[perm]; the <=2-of-4
                                                      constraint holds in that order: mask[:, perm].view(M,K/4,4).sum(2) <= 2
Manifest records get displaced_frac_vs_wanda, overfull/excess fractions before/after, and group4 stats in permuted order.
Shared permutations (q/k/v, gate/up of the same block) are read from the cache (searched on GPU by perm_all.py) and their
objective cost recorded per layer under "shared_perm"; the shared perm vectors are exported as <tag>/layerNN_<members>.wanda_le2of4_perm.s<pct>.sharedperm.bin.
usage: export_perm.py <work_dir(calib.pt)> <tag> <out_root> <perm_cache_dir> [--budget 60] [--sparsities 50,60,70,80]
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskstats import topk_rows_mask, le2of4_rows_mask, displaced_frac, write_mask, mask_record, mask_stats, save_manifest
from perm_search import search, local_search, interleave_init, objective, invert
from wanda_prune import short_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work"); p.add_argument("tag"); p.add_argument("out_root"); p.add_argument("cache_dir")
    p.add_argument("--budget", type=float, default=60); p.add_argument("--sparsities", default="50,60,70,80")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    c = torch.load(os.path.join(a.work, "calib.pt"), weights_only=False)
    outdir = os.path.join(a.out_root, a.tag)
    mpath = os.path.join(outdir, "manifest.json")
    entries = json.load(open(mpath))
    byname = {e["hf_module"]: e for e in entries}
    for pct in [int(x) for x in a.sparsities.split(",")]:
        s = pct / 100
        cpath = os.path.join(a.cache_dir, f"s{pct}.pt")
        cache = torch.load(cpath) if os.path.exists(cpath) else {}
        for n, T in c["targets"].items():
            e = byname[n]
            lname = short_name(n)
            method = "wanda_le2of4_perm"
            if any(m["method"] == method and abs(m["sparsity_target"] - s) < 1e-9 for m in e["masks"]):
                continue
            t0 = time.time()
            W = T["weight"]; M, K = W.shape
            S = W.float().abs() * T["xnorm"].view(1, K)
            R = topk_rows_mask(S, s)
            ex_id, of_id = objective(R, torch.arange(K))
            if n in cache:
                perm0 = cache[n]["perm"].long(); src = f"gpu cache ({cache[n]['budget_s']}s)"
            else:
                perm0 = interleave_init(R); src = "interleave init"
            ex_0, of_0 = objective(R, perm0)
            perm, info = local_search(R, perm0, a.budget, seed=1)
            ex_f, of_f = objective(R, perm)
            inv = invert(perm)
            mask = le2of4_rows_mask(S[:, perm], s)[:, inv]
            assert (mask[:, perm].view(M, K // 4, 4).sum(2) <= 2).all()
            rel = f"{a.tag}/{lname}.{method}.s{pct}.mask.bin"
            write_mask(mask, os.path.join(a.out_root, rel))
            prel = f"{a.tag}/{lname}.{method}.s{pct}.perm.bin"
            perm.to(torch.int32).numpy().astype("<i4").tofile(os.path.join(a.out_root, prel))
            rec = mask_record(method, str(pct), mask, rel)
            kept = int(R.sum()); groups = M * (K // 4)
            pst = mask_stats(mask[:, perm])
            m_plain = le2of4_rows_mask(S, s)
            rec.update({"perm_path": prel, "perm_semantics": "W_perm = W[:, perm]; x_perm = x[perm]; constraint holds in permuted order",
                        "displaced_frac_vs_wanda": displaced_frac(mask, R),
                        "displaced_frac_vs_wanda_unpermuted_le2of4": displaced_frac(m_plain, R),
                        "retained_score_frac": float((S * mask).sum() / (S * R).sum()),
                        "retained_score_frac_unpermuted_le2of4": float((S * m_plain).sum() / (S * R).sum()),
                        "excess_frac": {"identity": ex_id / kept, "start": ex_0 / kept, "final": ex_f / kept},
                        "overfull_frac": {"identity": of_id / groups, "start": of_0 / groups, "final": of_f / groups},
                        "search": {"start_from": src, "cpu_budget_s": a.budget, **info},
                        "group4_hist_permuted": pst["group4_hist"], "group4_gt2_frac_permuted": pst["group4_gt2_frac"],
                        "tile64_nnz_permuted": pst["tile64_nnz"],
                        "note": "<=2 of 4 along permuted k; mask stored in original column order"})
            # shared-permutation cost, if the cache has one covering this layer
            for key, v in cache.items():
                if key.startswith("shared:") and n in v.get("members", []):
                    pm = v["per_member"][n]
                    rec["shared_perm"] = {"members": [m.rsplit(".", 1)[1] for m in v["members"]],
                                          "excess_frac_shared": pm["excess_frac_shared"], "excess_frac_own_gpu": pm["excess_frac_own"],
                                          "excess_frac_own_final": ex_f / kept}
                    sp = os.path.join(outdir, f"{lname.split('_')[0]}_{'_'.join(rec['shared_perm']['members'])}.{method}.s{pct}.sharedperm.bin")
                    if not os.path.exists(sp):
                        v["perm"].to(torch.int32).numpy().astype("<i4").tofile(sp)
                    rec["shared_perm"]["path"] = os.path.relpath(sp, a.out_root)
            e["masks"].append(rec)
            save_manifest(entries, mpath)
            print(f"{lname} s={pct}: excess/kept {ex_id/kept:.4f} -> {ex_0/kept:.4f} ({src}) -> {ex_f/kept:.4f}; "
                  f"displaced {rec['displaced_frac_vs_wanda_unpermuted_le2of4']:.4f} -> {rec['displaced_frac_vs_wanda']:.4f}; "
                  f"retained score {rec['retained_score_frac_unpermuted_le2of4']:.4f} -> {rec['retained_score_frac']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    print("DONE", a.tag)


if __name__ == "__main__":
    main()
