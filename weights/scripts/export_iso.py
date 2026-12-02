"""Export extra-sparsity Wanda masks for the iso-perplexity (accuracy-matched) study.

Same calibration cache, same mask code path (maskstats.build_mask) as wanda_prune.py export, but only the methods and
sparsities the accuracy-matched comparison needs (default: wanda and wanda_le2of4 at 55/65/75%). Writes
   weights/<tag>/<layer>.<method>.s<pct>.mask.bin          (skipped if present)
and merges harness-format entries into weights/manifest_iso.json:
   {model: "<tag>:<method>", layer, M, K, dense, masks: [{sparsity, path, method, pattern, sparsity_actual, ...}]}
so `harness/sweep.py --manifest weights/manifest_iso.json --models <tag>:<method>` runs exactly these masks.

usage: python export_iso.py <work_dir(calib.pt)> <tag> <out_root(weights/)> [--sparsities 55,65,75]
                            [--methods wanda,wanda_le2of4] [--layers substr,substr] [--threads N]
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskstats import build_mask, write_mask, mask_record, displaced_frac, topk_rows_mask
from wanda_prune import short_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work"); p.add_argument("tag"); p.add_argument("out_root")
    p.add_argument("--sparsities", default="55,65,75")
    p.add_argument("--methods", default="wanda,wanda_le2of4")
    p.add_argument("--layers", default="", help="comma list of substrings of the short layer name to keep")
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() // 2))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    pcts = [int(s) for s in a.sparsities.split(",")]
    methods = a.methods.split(",")
    keep = [s for s in a.layers.split(",") if s]
    out_root = os.path.abspath(a.out_root)
    man_path = os.path.join(out_root, "manifest_iso.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else []
    by_key = {(e["model"], e["layer"]): e for e in man}

    c = torch.load(os.path.join(a.work, "calib.pt"), weights_only=False)
    os.makedirs(os.path.join(out_root, a.tag), exist_ok=True)
    for n in c["targets"]:
        lname = short_name(n)
        if keep and not any(s in lname for s in keep):
            continue
        t0 = time.time()
        T = c["targets"][n]
        W = T["weight"]
        M, K = W.shape
        dense_rel = f"{a.tag}/{lname}.dense.bin"
        if not os.path.exists(os.path.join(out_root, dense_rel)):
            sys.exit(f"missing dense export {dense_rel}: run wanda_prune.py export first")
        absW = W.float().abs()
        wanda = absW * T["xnorm"].view(1, K)
        n_new = 0
        for method in methods:
            key = (f"{a.tag}:{method}", lname)
            e = by_key.get(key)
            if e is None:
                e = dict(model=key[0], layer=lname, M=M, K=K, dense=dense_rel, masks=[])
                by_key[key] = e; man.append(e)
            have = {round(m["sparsity"], 4) for m in e["masks"]}
            for pct in pcts:
                if round(pct / 100, 4) in have:
                    continue
                rel = f"{a.tag}/{lname}.{method}.s{pct}.mask.bin"
                mask = build_mask(method, wanda, absW, pct / 100)
                if not os.path.exists(os.path.join(out_root, rel)):
                    write_mask(mask, os.path.join(out_root, rel))
                rec = mask_record(method, str(pct), mask, rel)
                if method != "wanda":
                    rec["displaced_frac_vs_wanda"] = displaced_frac(mask, topk_rows_mask(wanda, pct / 100))
                rec["sparsity"] = rec["sparsity_target"]
                e["masks"].append(rec)
                n_new += 1
            e["masks"].sort(key=lambda m: m["sparsity"])
        json.dump(man, open(man_path, "w"), indent=1)
        print(f"{a.tag} {lname} {M}x{K}: {n_new} new masks ({time.time() - t0:.0f}s)", flush=True)
    print("DONE", a.tag, "manifest_iso.json entries:", len(man), "masks:", sum(len(e["masks"]) for e in man))


if __name__ == "__main__":
    main()
