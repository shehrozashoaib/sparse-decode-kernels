"""Whole-model pruning + wikitext-2 perplexity for one (method, sparsity) configuration. GPU: run via ./gpu_run.sh.

Protocol (identical for every row of PPL.md):
  * model loaded in fp16 on the GPU; all nn.Linear modules inside the decoder blocks are pruned
    (q/k/v/o + MLP; embeddings, lm_head and layer norms untouched) with the same uniform per-layer sparsity;
  * Wanda score |W_ij| * ||X_j||_2 with ||X_j||_2 accumulated over 128 random 2048-token windows of the
    wikitext-2-raw-v1 TRAIN split (seed 0) on the DENSE model (forward hooks on every target Linear, not the
    sequential layer-by-layer variant); the norms are computed once per model and cached in <work>/allnorms.pt;
  * masks via maskstats.build_mask (same code as the exported masks); weights multiplied in place;
  * perplexity on wikitext-2-raw-v1 TEST: documents joined with "\n\n", tokenized once, split into
    non-overlapping windows of 2048 tokens (the trailing partial window is dropped), NLL averaged over all
    predicted tokens, ppl = exp(mean NLL). Same as the GPTQ/SparseGPT/Wanda evaluation code.
usage: python ppl_eval.py <repo> <work_dir> <method> <sparsity 0..1> <out.jsonl> [--tag TAG]
"""
import argparse, json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # everything is pre-downloaded; never touch the (2 MB/s) network under the GPU lock
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskstats import build_mask, le2of4_rows_mask
from wanda_prune import find_blocks, get_calib_data, USE_ST


def target_linears(model):
    lname, blocks = find_blocks(model)
    out = {}
    for L, blk in enumerate(blocks):
        for n, m in blk.named_modules():
            if isinstance(m, torch.nn.Linear):
                out[f"{lname}.{L}.{n}"] = m
    return out


def all_norms(model, tok, targets, work, nsamples, seqlen, seed):
    path = os.path.join(work, "allnorms.pt")
    if os.path.exists(path):
        d = torch.load(path)
        if set(d["xnorm"]) == set(targets):
            return d["xnorm"]
    sq = {k: torch.zeros(m.in_features, dtype=torch.float64, device="cuda") for k, m in targets.items()}
    hooks = []
    for k, m in targets.items():
        def hook(mod, inp, out, k=k):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            sq[k] += (x * x).sum(0).double()
        hooks.append(m.register_forward_hook(hook))
    data, _ = get_calib_data(tok, nsamples, seqlen, seed)
    t0 = time.time()
    with torch.no_grad():
        for i in range(data.shape[0]):
            model(data[i:i + 1].cuda())
    for h in hooks:
        h.remove()
    xn = {k: v.sqrt().float().cpu() for k, v in sq.items()}
    os.makedirs(work, exist_ok=True)
    torch.save({"xnorm": xn, "nsamples": nsamples, "seqlen": seqlen, "seed": seed, "dataset": "wikitext-2-raw-v1/train"}, path)
    print(f"calibration norms computed in {time.time()-t0:.0f}s -> {path}", flush=True)
    return xn


@torch.no_grad()
def prune(targets, xnorm, method, sparsity, perms=None):
    kept = total = 0
    for k, m in targets.items():
        W = m.weight.data
        absW = W.float().abs()
        score = absW * xnorm[k].to(W.device).view(1, -1) if method.startswith("wanda") else absW
        if method == "wanda_le2of4_perm":
            # <=2-of-4 in the permuted column order, mapped back to the stored order. Relabelling the input channels
            # (gather on x + permuted W columns) gives bit-identical outputs, so evaluating with the un-permuted W and
            # this mask equals evaluating the permuted model.
            perm = perms[k]["perm"].long().to(W.device)
            inv = torch.empty_like(perm); inv[perm] = torch.arange(perm.numel(), device=W.device)
            mask = le2of4_rows_mask(score[:, perm], sparsity)[:, inv]
        else:
            mask = build_mask(method, score, absW, sparsity)
        W.mul_(mask.to(W.dtype))
        kept += int(mask.sum().item()); total += mask.numel()
        del absW, score, mask
    return 1.0 - kept / total


@torch.no_grad()
def quantize_w4(targets, tile=128):
    """Exactly the k2_comp24_w4 pack-time quantiser (kernels/K2_comp24/plugin.cu, W4 variant): symmetric RTN, no zero
    point, per output row per 128-column tile over the KEPT (nonzero) weights: s = fp16(max|w| / 7) (s = 1 if the tile
    row is empty), u = clamp(lrint(w / s) + 8, 0, 15), w_hat = fp16((u - 8) * s); pruned weights stay zero.
    Applied to a dense model this is plain per-row-per-128 RTN int4 (4.25 b/w)."""
    for k, m in targets.items():
        W = m.weight.data
        M, K = W.shape
        assert K % tile == 0
        kept = W != 0
        Wt = W.float().view(M, K // tile, tile)
        amax = Wt.abs().amax(2, keepdim=True)
        s = (amax / 7.0).half().float()
        s = torch.where(amax > 0, s, torch.ones_like(s))
        u = torch.clamp(torch.round(Wt / s) + 8, 0, 15)     # torch.round = half-to-even, like lrint
        W.copy_(((u - 8) * s).view(M, K).half() * kept)


@torch.no_grad()
def eval_ppl(model, tok, seqlen):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    enc = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids
    n = enc.shape[1] // seqlen
    nlls = []
    for i in range(n):
        x = enc[:, i * seqlen:(i + 1) * seqlen].cuda()
        out = model(x, labels=x)
        nlls.append(out.loss.float() * (seqlen - 1))
    nll = torch.stack(nlls).sum() / (n * (seqlen - 1))
    return float(torch.exp(nll).item()), n, enc.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo"); p.add_argument("work"); p.add_argument("method"); p.add_argument("sparsity", type=float)
    p.add_argument("out"); p.add_argument("--tag", default=None)
    p.add_argument("--perms", default=None, help="perm cache (.pt from perm_all.py) for method wanda_le2of4_perm")
    p.add_argument("--quant", default=None, choices=[None, "w4"], help="after pruning, quantise kept weights (w4 = k2_comp24_w4 int4 RTN)")
    p.add_argument("--nsamples", type=int, default=128); p.add_argument("--seqlen", type=int, default=2048); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.repo, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(a.repo, torch_dtype=torch.float16, device_map="cuda", low_cpu_mem_usage=True,
                                                 use_safetensors=USE_ST(a.repo))
    model.eval(); model.config.use_cache = False
    t_load = time.time() - t0
    targets = target_linears(model)
    xnorm = all_norms(model, tok, targets, a.work, a.nsamples, a.seqlen, a.seed) if a.method != "dense" else None
    t1 = time.time()
    perms = torch.load(a.perms) if a.perms else None
    if a.method == "wanda_le2of4_perm":
        assert perms is not None and all(k in perms for k in targets), "perm cache missing layers"
    achieved = prune(targets, xnorm, a.method, a.sparsity, perms) if a.method != "dense" else 0.0
    if a.quant == "w4":
        quantize_w4(targets)
    torch.cuda.synchronize(); t_prune = time.time() - t1
    t2 = time.time()
    ppl, nwin, ntok = eval_ppl(model, tok, a.seqlen)
    t_eval = time.time() - t2
    method_label = a.method + (f"+{a.quant}" if a.quant else "")
    rec = {"model": a.tag or a.repo.split("/")[-1], "hf_repo": a.repo, "method": method_label, "base_method": a.method,
           "quant": ({"name": "w4", "def": "symmetric RTN int4, no zero point, per output row per 128-column tile over kept weights; "
                      "s = fp16(max|w|/7), u = clamp(lrint(w/s)+8, 0, 15), w_hat = fp16((u-8)s); pruned weights stay 0; "
                      "identical to kernels/K2_comp24/plugin.cu W4 pack"} if a.quant == "w4" else None),
           "sparsity_target": a.sparsity,
           "sparsity_achieved": achieved, "ppl": ppl, "eval": {"dataset": "wikitext-2-raw-v1/test", "seqlen": a.seqlen,
           "windows": nwin, "tokens_total": ntok, "tokens_scored": nwin * (a.seqlen - 1)},
           "calibration": {"dataset": "wikitext-2-raw-v1/train", "nsamples": a.nsamples, "seqlen": a.seqlen, "seed": a.seed,
                           "activations": "dense model"},
           "pruned_modules": len(targets), "dtype": "fp16", "perms": a.perms,
           "perm_search": ({"budget_s_per_layer": perms[next(iter(targets))]["budget_s"],
                            "mean_excess_frac_identity": sum(perms[k]["excess_frac_identity"] for k in targets) / len(targets),
                            "mean_excess_frac_final": sum(perms[k]["excess_frac_final"] for k in targets) / len(targets)}
                           if a.method == "wanda_le2of4_perm" else None), "gpu": torch.cuda.get_device_name(0),
           "time_s": {"load": round(t_load), "prune": round(t_prune), "eval": round(t_eval)}}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"RESULT {rec['model']} {method_label} s={a.sparsity} achieved={achieved:.4f} ppl={ppl:.3f} "
          f"(load {t_load:.0f}s prune {t_prune:.0f}s eval {t_eval:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
