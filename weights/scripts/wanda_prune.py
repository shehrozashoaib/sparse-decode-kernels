"""Wanda / magnitude pruning masks for selected blocks of an HF causal LM, exported in the harness format.

Two phases so the GPU lock is held only for calibration:
  calib  (GPU, run through ./gpu_run.sh): load the fp16 model, run 128 x 2048-token wikitext-2 sequences,
         accumulate per-input-channel sum of squares at every target Linear (forward hooks on the dense
         model, i.e. Wanda's metric computed with unpruned upstream activations), save norms + target
         weights to <work>/calib.pt.
  export (CPU): compute masks and statistics, write dense/mask binaries and manifest.json.

Wanda metric: S_ij = |W_ij| * ||X_j||_2, pruned per output row (Sun et al., ICLR'24).
Magnitude: per-layer (global threshold) and per-row, for two layers of the middle block.
2:4: keep the 2 largest of every 4 consecutive k, by |W| (magnitude_2of4) and by the Wanda metric (wanda_2of4).

usage: python wanda_prune.py calib  <hf_repo> <work_dir> [--layers 0,16,31] [--nsamples 128] [--seqlen 2048]
       python wanda_prune.py export <work_dir> <model_tag> <out_root>
"""
import argparse, json, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # everything is pre-downloaded; never touch the (2 MB/s) network under the GPU lock
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maskstats import (write_dense, write_mask, mask_record, make_entry, save_manifest,
                       topk_rows_mask, global_mask, n_m_mask, build_mask, displaced_frac)

SPARSITIES = [50, 60, 70, 80, 90]


def USE_ST(repo):
    """OPT repos ship only pytorch_model*.bin; transformers would otherwise fetch a safetensors conversion from a PR branch."""
    return not repo.startswith("facebook/opt")


def find_blocks(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 8 and name.endswith("layers"):
            return name, mod
    raise RuntimeError("decoder layer list not found")


def get_calib_data(tokenizer, nsamples, seqlen, seed=0):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(ds["text"])
    enc = tokenizer(text, return_tensors="pt").input_ids
    g = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(nsamples):
        i = torch.randint(0, enc.shape[1] - seqlen - 1, (1,), generator=g).item()
        samples.append(enc[:, i:i + seqlen])
    return torch.cat(samples, 0), enc.shape[1]


def calib(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.repo, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.repo, torch_dtype=torch.float16, device_map="cuda", use_safetensors=USE_ST(args.repo),
                                                 low_cpu_mem_usage=True)
    model.eval()
    model.config.use_cache = False
    print(f"model loaded in {time.time()-t0:.0f}s; mem {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
    lname, blocks = find_blocks(model)
    nL = len(blocks)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else [0, nL // 2, nL - 1]
    layers = [min(l, nL - 1) for l in layers]
    targets = {}
    for L in layers:
        for n, m in blocks[L].named_modules():
            if isinstance(m, torch.nn.Linear):
                targets[f"{lname}.{L}.{n}"] = m
    print("targets:", list(targets), flush=True)
    sq = {k: torch.zeros(m.in_features, dtype=torch.float64, device="cuda") for k, m in targets.items()}
    ntok = {k: 0 for k in targets}
    hooks = []
    for k, m in targets.items():
        def hook(mod, inp, out, k=k):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            sq[k] += (x * x).sum(0).double()
            ntok[k] += x.shape[0]
        hooks.append(m.register_forward_hook(hook))
    data, total_tokens = get_calib_data(tok, args.nsamples, args.seqlen, args.seed)
    print(f"calibration: {data.shape[0]} x {data.shape[1]} tokens from wikitext-2 train ({total_tokens} tokens total)", flush=True)
    t1 = time.time()
    with torch.no_grad():
        for i in range(data.shape[0]):
            model(data[i:i + 1].cuda())
    torch.cuda.synchronize()
    print(f"calibration forward passes: {time.time()-t1:.0f}s", flush=True)
    for h in hooks:
        h.remove()
    out = {"repo": args.repo, "layers": layers, "num_hidden_layers": nL, "nsamples": args.nsamples, "seqlen": args.seqlen,
           "seed": args.seed, "dataset": "wikitext-2-raw-v1/train", "arch": model.config.model_type,
           "targets": {}}
    for k, m in targets.items():
        out["targets"][k] = {"weight": m.weight.detach().to("cpu", torch.float16).contiguous(),
                             "xnorm": sq[k].sqrt().float().cpu(),   # ||X_j||_2 over all calibration tokens
                             "ntokens": ntok[k]}
    os.makedirs(args.work, exist_ok=True)
    torch.save(out, os.path.join(args.work, "calib.pt"))
    print(f"saved {os.path.join(args.work,'calib.pt')}; total {time.time()-t0:.0f}s", flush=True)


def short_name(hf_name):
    parts = hf_name.split(".")
    L = int([p for p in parts if p.isdigit()][0])
    return f"layer{L:02d}_{parts[-1]}"


def export(args):
    c = torch.load(os.path.join(args.work, "calib.pt"), weights_only=False)
    tag, out_root = args.tag, args.out_root
    outdir = os.path.join(out_root, tag)
    os.makedirs(outdir, exist_ok=True)
    names = list(c["targets"])
    mid = c["layers"][len(c["layers"]) // 2]
    # two layers for the magnitude variants: an attention projection and the first MLP matrix of the middle block
    mag_layers = [n for n in names if f".{mid}." in n and n.endswith("q_proj")] + \
                 [n for n in names if f".{mid}." in n and (n.endswith("fc1") or n.endswith("gate_proj"))]
    print("magnitude variants on:", mag_layers, flush=True)
    entries = []
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    for n in names:
        t0 = time.time()
        T = c["targets"][n]
        W = T["weight"]
        M, K = W.shape
        lname = short_name(n)
        dense_rel = f"{tag}/{lname}.dense.bin"
        write_dense(W, os.path.join(out_root, dense_rel))
        absW = W.float().abs()
        wanda = absW * T["xnorm"].view(1, K)
        masks = []

        def emit(method, pct, mask, ref=None, note=None):
            rel = f"{tag}/{lname}.{method}.s{pct}.mask.bin"
            write_mask(mask, os.path.join(out_root, rel))
            rec = mask_record(method, pct, mask, rel)
            if ref is not None:
                rec["displaced_frac_vs_wanda"] = displaced_frac(mask, ref)
            if note:
                rec["note"] = note
            masks.append(rec)

        if args.nonzero_method:   # checkpoint is already sparse (e.g. NeuralMagic SparseGPT+retrain): export its real mask
            emit(args.nonzero_method, args.nonzero_pct, (W != 0).to(torch.uint8), note="mask = (weight != 0) of the released checkpoint")
        ref = {}
        for s in SPARSITIES:
            ref[s] = topk_rows_mask(wanda, s / 100)
            emit("wanda", str(s), ref[s], note="unconstrained Wanda; per-row top-k => row-balanced (== wanda_rowbal)")
        for s in SPARSITIES:
            emit("wanda_le2of4", str(s), build_mask("wanda_le2of4", wanda, absW, s / 100), ref[s],
                 "<=2 nonzeros per aligned group of 4 along k, equal nnz per row")
            emit("wanda_tilebal", str(s), build_mask("wanda_tilebal", wanda, absW, s / 100), ref[s],
                 "equal nnz per 64x64 tile = round(4096(1-s)), top by Wanda score within tile")
            emit("wanda_le2of4_tilebal", str(s), build_mask("wanda_le2of4_tilebal", wanda, absW, s / 100), ref[s],
                 "both: <=2 per 4 along k and equal nnz per 64x64 tile")
        emit("wanda_2of4", "24", n_m_mask(wanda), ref[50])
        emit("magnitude_2of4", "24", n_m_mask(absW), ref[50])
        if n in mag_layers:
            for s in SPARSITIES:
                emit("magnitude_layer", str(s), global_mask(absW, s / 100))
                emit("magnitude_row", str(s), topk_rows_mask(absW, s / 100))
        extra = {"hf_repo": c["repo"], "num_hidden_layers": c["num_hidden_layers"],
                 "calibration": {"dataset": c["dataset"], "nsamples": c["nsamples"], "seqlen": c["seqlen"], "seed": c["seed"],
                                 "tokens_seen": T["ntokens"], "metric": "wanda |W_ij|*||X_j||_2, per-output-row, dense upstream activations"}}
        entries.append(make_entry(tag, lname, n, M, K, dense_rel, masks, extra))
        save_manifest(entries, os.path.join(outdir, "manifest.json"))
        w50 = [m for m in masks if m["method"] == "wanda" and m["sparsity_target"] == 0.5][0]
        print(f"{lname} {M}x{K}: {len(masks)} masks; wanda50 g4>2={w50['group4_gt2_frac']:.3f} "
              f"tile64 std={w50['tile64_nnz']['std']:.1f}  ({time.time()-t0:.0f}s)", flush=True)
    print("DONE", tag, len(entries), "layers")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("calib"); a.add_argument("repo"); a.add_argument("work")
    a.add_argument("--layers", default=""); a.add_argument("--nsamples", type=int, default=128)
    a.add_argument("--seqlen", type=int, default=2048); a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("export"); b.add_argument("work"); b.add_argument("tag"); b.add_argument("out_root")
    b.add_argument("--nonzero-method", default=None, help="also export (W != 0) under this method name (already-sparse checkpoints)")
    b.add_argument("--nonzero-pct", default="50")
    args = p.parse_args()
    calib(args) if args.cmd == "calib" else export(args)
