"""SparseGPT (Frantar & Alistarh, ICML'23) with a <= 2-of-4 mask rule, plus whole-model wikitext-2 perplexity.

Why this exists: the accuracy-matched (iso-perplexity) comparison needs the best mask each kernel family can get. One-shot
Wanda puts the <= 2-of-4 mask 16-25% above the unconstrained mask in perplexity; a reconstruction pruner that knows the
constraint should close part of that gap. This is our own implementation of the SparseGPT algorithm (OBS column-wise
pruning with Hessian-based error feedback, block size 128, 1% dampening, sequential layer-by-layer calibration), written
from the paper; the mask rule is new.

Methods
  sgpt          unstructured: per 128-column block, prune the fraction s of entries with the smallest w^2 / [H^-1]_ii^2
                (global threshold within the block, as in the reference implementation)
  sgpt_le2of4   <= 2 nonzeros per aligned group of 4 along k, overall sparsity s >= 0.5: at block start the 2 smallest-score
                entries of every group are forced out and the extra (s - 0.5) fraction is removed by a block-global threshold
                over the remaining candidates; while sweeping the block's columns the identity of the kept entries inside each
                group is re-decided from the error-updated weights (adaptive, like the reference N:M path) with the per-row
                kept count of that group held fixed
  sgpt_2of4     exactly 2 of 4 (reference adaptive N:M path; s is ignored and reported as 0.5)
Calibration and evaluation protocol are identical to ppl_eval.py (128 x 2048 wikitext-2 train windows, seed 0; test ppl on
non-overlapping 2048 windows). Inputs to each decoder block come from the ALREADY PRUNED previous blocks (sequential).

Mask export (for the kernel harness): with --export, every Linear of blocks --export-blocks gets
    weights/<tag>/<layerNN_name>.<method>.s<pct>.mask.bin   (uint8 M x K, 1 = kept)
and an entry in weights/manifest_iso.json under model "<tag>:<method>" (same format as export_iso.py).

usage: sparsegpt_prune.py <repo> <work_dir> <method> <sparsity> <out.jsonl> --tag TAG [--export --export-blocks 0,16,31
       --export-root weights/] [--quant w4] [--nsamples 128 --seqlen 2048 --seed 0 --blocksize 128 --percdamp 0.01]
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wanda_prune import find_blocks, get_calib_data, USE_ST, short_name
from ppl_eval import eval_ppl, quantize_w4
from maskstats import write_mask, mask_stats

DEV = torch.device("cuda")


# ----------------------------------------------------------------------------- the pruner (one Linear)
@torch.no_grad()
def sparsegpt_layer(W, H, sparsity, mode, blocksize=128, percdamp=0.01):
    """W: (M, K) weight (any float dtype, modified copy returned), H: (K, K) fp32 Hessian 2/n sum x x^T.
    Returns (W_pruned same dtype, mask uint8 (1 = kept), total OBS loss)."""
    dtype = W.dtype
    W = W.float().clone()
    M, K = W.shape
    assert K % blocksize == 0 and blocksize % 4 == 0
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    H += torch.eye(K, device=H.device) * damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    Hinv = torch.linalg.cholesky(H, upper=True)
    keep = torch.ones(M, K, dtype=torch.bool, device=W.device)
    total_loss = 0.0
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        d1 = torch.diag(Hinv1)
        # ---- block-start mask (True = prune)
        if mode == "sgpt":
            tmp = W1 ** 2 / d1.reshape(1, -1) ** 2
            thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
            prune1 = tmp <= thresh
        elif mode == "sgpt_le2of4":
            tmp = W1 ** 2 / d1.reshape(1, -1) ** 2
            g = tmp.view(M, count // 4, 4)
            order = torch.argsort(g, dim=2, descending=True)
            forced = torch.zeros_like(g, dtype=torch.bool)
            forced.scatter_(2, order[:, :, 2:], True)          # the 2 smallest of each group go
            forced = forced.view(M, count)
            n_extra = int(round(tmp.numel() * sparsity)) - int(forced.sum().item())
            prune1 = forced.clone()
            if n_extra > 0:
                allowed = tmp.masked_fill(forced, float("inf")).flatten()
                thresh = torch.sort(allowed)[0][n_extra - 1]
                prune1 |= (tmp <= thresh) & ~forced
            kcount = 4 - prune1.view(M, count // 4, 4).sum(2)   # kept per (row, group), fixed for the block
        elif mode == "sgpt_2of4":
            prune1 = torch.zeros_like(W1, dtype=torch.bool)
        else:
            raise ValueError(mode)
        # ---- column sweep with error feedback
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if i % 4 == 0:
                sc = W1[:, i:i + 4] ** 2 / d1[i:i + 4].reshape(1, -1) ** 2       # current (updated) scores of the group
                if mode == "sgpt_2of4":
                    prune1[:, i:i + 4] = False
                    prune1.scatter_(1, i + torch.topk(sc, 2, dim=1, largest=False)[1], True)
                elif mode == "sgpt_le2of4":
                    rank = torch.argsort(torch.argsort(sc, dim=1, descending=True), dim=1)   # 0 = largest
                    prune1[:, i:i + 4] = rank >= kcount[:, i // 4].unsqueeze(1)
            q = w.clone()
            q[prune1[:, i]] = 0
            Q1[:, i] = q
            total_loss += float(((w - q) ** 2 / d ** 2).sum().item()) / 2
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        W[:, i1:i2] = Q1
        keep[:, i1:i2] = ~prune1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    W[~keep] = 0
    return W.to(dtype), keep.to(torch.uint8), total_loss


# ----------------------------------------------------------------------------- sequential driver
class _Catch(Exception):
    pass


@torch.no_grad()
def run(model, tok, a):
    lname, blocks = find_blocks(model)
    data, _ = get_calib_data(tok, a.nsamples, a.seqlen, a.seed)
    n = data.shape[0]
    # capture the inputs of block 0 (and its kwargs: attention mask, position ids / embeddings, ...)
    inps, kw = [], {}

    def pre(mod, args, kwargs):
        inps.append(args[0].squeeze(0) if args[0].dim() == 3 else args[0])
        if not kw:
            kw.update({k: v for k, v in kwargs.items() if k not in ("past_key_value", "past_key_values", "use_cache")})
        raise _Catch
    h = blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
    for j in range(n):
        try:
            model(data[j:j + 1].to(DEV))
        except _Catch:
            pass
    h.remove()
    inps = torch.stack(inps)               # (n, seqlen, hidden) fp16 on GPU
    outs = torch.zeros_like(inps)
    kw.pop("use_cache", None)
    export_blocks = set(int(x) for x in a.export_blocks.split(",")) if a.export else set()
    exported = []
    losses = {}
    t_blocks = time.time()
    for L, blk in enumerate(blocks):
        lin = {nm: m for nm, m in blk.named_modules() if isinstance(m, nn.Linear)}
        H = {nm: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=DEV) for nm, m in lin.items()}
        cnt = {nm: 0 for nm in lin}

        def mk_hook(nm):
            def hook(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()      # (tokens, K)
                t = x.shape[0] if a.hscale == "tokens" else inp[0].shape[0]   # reference counts sequences, not tokens (same H up to a scale)
                H[nm] *= cnt[nm] / (cnt[nm] + t)
                cnt[nm] += t
                x = math.sqrt(2 / cnt[nm]) * x
                H[nm] += x.t().matmul(x)
            return hook
        hs = [m.register_forward_hook(mk_hook(nm)) for nm, m in lin.items()]
        for j in range(n):
            blk(inps[j].unsqueeze(0), **kw)
        for hh in hs:
            hh.remove()
        if a.nonseq:                        # diagnostic: feed the next block the UNPRUNED outputs (dense upstream)
            for j in range(n):
                o = blk(inps[j].unsqueeze(0), **kw)
                outs[j] = (o[0] if isinstance(o, (tuple, list)) else o).squeeze(0)
        for nm, m in lin.items():
            Wn, mask, loss = sparsegpt_layer(m.weight.data, H[nm], a.sparsity, a.method, a.blocksize, a.percdamp)
            m.weight.data.copy_(Wn)
            losses[f"{lname}.{L}.{nm}"] = loss
            if L in export_blocks:
                exported.append((short_name(f"{lname}.{L}.{nm}"), m.out_features, m.in_features, mask.cpu()))
            del H[nm]
        for j in range(0 if a.nonseq else n):   # outputs of the PRUNED block feed the next one
            o = blk(inps[j].unsqueeze(0), **kw)
            outs[j] = (o[0] if isinstance(o, (tuple, list)) else o).squeeze(0)
        inps, outs = outs, inps
        done = L + 1
        el = time.time() - t_blocks
        print(f"  block {L:2d}/{len(blocks)}: loss {sum(losses[k] for k in losses if f'.{L}.' in k):.3e}  "
              f"({el:.0f}s, eta {el / done * (len(blocks) - done):.0f}s)", flush=True)
    del inps, outs
    torch.cuda.empty_cache()
    return losses, exported


def export_masks(exported, a, pct_label):
    man_path = os.path.join(a.export_root, "manifest_iso.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else []
    by_key = {(e["model"], e["layer"]): e for e in man}
    for lname, M, K, mask in exported:
        key = (f"{a.tag}:{a.method}", lname)
        e = by_key.get(key)
        dense_rel = f"{a.tag}/{lname}.dense.bin"
        if e is None:
            e = dict(model=key[0], layer=lname, M=M, K=K, dense=dense_rel, masks=[])
            by_key[key] = e; man.append(e)
        e["masks"] = [m for m in e["masks"] if abs(m["sparsity"] - a.sparsity) > 1e-6]
        rel = f"{a.tag}/{lname}.{a.method}.s{pct_label}.mask.bin"
        write_mask(mask, os.path.join(a.export_root, rel))
        st = mask_stats(mask)
        rec = {"method": a.method, "sparsity_target": a.sparsity, "sparsity": a.sparsity, "pattern": "unstructured",
               "sparsity_actual": st.pop("sparsity_actual"), "path": rel, "pruner": "sparsegpt"}
        rec.update(st)
        e["masks"].append(rec); e["masks"].sort(key=lambda m: m["sparsity"])
    json.dump(man, open(man_path, "w"), indent=1)
    print(f"exported {len(exported)} masks -> {man_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo"); p.add_argument("work"); p.add_argument("method", choices=["sgpt", "sgpt_le2of4", "sgpt_2of4"])
    p.add_argument("sparsity", type=float); p.add_argument("out"); p.add_argument("--tag", default=None)
    p.add_argument("--quant", default=None, choices=[None, "w4"])
    p.add_argument("--also-w4", action="store_true", help="after the fp16 perplexity, RTN-int4 the kept weights and write a second '<method>+w4' record")
    p.add_argument("--nsamples", type=int, default=128); p.add_argument("--seqlen", type=int, default=2048); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--blocksize", type=int, default=128); p.add_argument("--percdamp", type=float, default=0.01)
    p.add_argument("--hscale", default="tokens", choices=["tokens", "samples"], help="Hessian normalisation (diagnostic; selection is scale-invariant)")
    p.add_argument("--nonseq", action="store_true", help="diagnostic: dense (unpruned) upstream activations instead of sequential")
    p.add_argument("--export", action="store_true"); p.add_argument("--export-blocks", default="0,16,31")
    p.add_argument("--export-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    a = p.parse_args()
    if a.method == "sgpt_2of4":
        a.sparsity = 0.5
    if a.method == "sgpt_le2of4":
        assert a.sparsity >= 0.5 - 1e-9, "<=2-of-4 needs s >= 0.5"
    a.export_root = os.path.abspath(a.export_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.repo, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(a.repo, torch_dtype=torch.float16, device_map="cuda", low_cpu_mem_usage=True,
                                                 use_safetensors=USE_ST(a.repo))
    model.eval(); model.config.use_cache = False
    t_load = time.time() - t0
    print(f"loaded {a.repo} in {t_load:.0f}s; {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    t1 = time.time()
    losses, exported = run(model, tok, a)
    # achieved sparsity over the pruned Linear modules
    lname, blocks = find_blocks(model)
    kept = total = 0
    for blk in blocks:
        for m in blk.modules():
            if isinstance(m, nn.Linear):
                kept += int((m.weight != 0).sum().item()); total += m.weight.numel()
    achieved = 1 - kept / total
    if a.quant == "w4":
        quantize_w4({f"{lname}.{L}.{nm}": m for L, blk in enumerate(blocks) for nm, m in blk.named_modules() if isinstance(m, nn.Linear)})
    torch.cuda.synchronize(); t_prune = time.time() - t1
    t2 = time.time()
    ppl, nwin, ntok = eval_ppl(model, tok, a.seqlen)
    t_eval = time.time() - t2
    method_label = a.method + (f"+{a.quant}" if a.quant else "")
    pct_label = f"{a.sparsity * 100:g}"
    if exported:
        export_masks(exported, a, pct_label)
    rec = {"model": a.tag or a.repo.split("/")[-1], "hf_repo": a.repo, "method": method_label, "base_method": a.method,
           "pruner": {"name": "sparsegpt", "impl": "weights/scripts/sparsegpt_prune.py", "blocksize": a.blocksize, "percdamp": a.percdamp,
                      "sequential": True, "mask_rule": a.method, "obs_loss_total": sum(losses.values())},
           "quant": ({"name": "w4", "def": "same RTN int4 as ppl_eval.py"} if a.quant == "w4" else None),
           "sparsity_target": a.sparsity, "sparsity_achieved": achieved, "ppl": ppl,
           "eval": {"dataset": "wikitext-2-raw-v1/test", "seqlen": a.seqlen, "windows": nwin, "tokens_total": ntok, "tokens_scored": nwin * (a.seqlen - 1)},
           "calibration": {"dataset": "wikitext-2-raw-v1/train", "nsamples": a.nsamples, "seqlen": a.seqlen, "seed": a.seed,
                           "activations": "sequential (pruned upstream blocks)"},
           "pruned_modules": len(losses), "dtype": "fp16", "perms": None, "perm_search": None, "gpu": torch.cuda.get_device_name(0),
           "exported_masks": len(exported), "time_s": {"load": round(t_load), "prune": round(t_prune), "eval": round(t_eval)}}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"RESULT {rec['model']} {method_label} s={a.sparsity} achieved={achieved:.4f} ppl={ppl:.3f} "
          f"(load {t_load:.0f}s prune {t_prune:.0f}s eval {t_eval:.0f}s)", flush=True)
    if a.also_w4 and a.quant is None:
        t3 = time.time()
        quantize_w4({f"{lname}.{L}.{nm}": m for L, blk in enumerate(blocks) for nm, m in blk.named_modules() if isinstance(m, nn.Linear)})
        ppl4, _, _ = eval_ppl(model, tok, a.seqlen)
        rec4 = dict(rec, method=a.method + "+w4", ppl=ppl4, exported_masks=0,
                    quant={"name": "w4", "def": "same RTN int4 as ppl_eval.py (per row per 128-col tile over kept weights)"},
                    time_s=dict(rec["time_s"], eval_w4=round(time.time() - t3)))
        with open(a.out, "a") as f:
            f.write(json.dumps(rec4) + "\n")
        print(f"RESULT {rec['model']} {a.method}+w4 s={a.sparsity} ppl={ppl4:.3f} (eval {time.time() - t3:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
