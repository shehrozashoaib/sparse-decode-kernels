"""End-to-end decode latency of a pruned LLM with the sparse kernels inside every decoder Linear.

For each configuration (kernel : mask pattern : sparsity) the script
  1. builds the Wanda mask of every Linear in every decoder block from the calibrated input norms
     (calib/<tag>_xnorm.pt, 128 x 2048 wikitext-2 tokens) and |W|, exactly as the per-layer study did,
  2. checks the sparse-kernel model against the masked dense model (logits of the prompt),
  3. times greedy decode at batch N with a static KV cache, both in eager mode (HF overhead included)
     and as one CUDA graph per token (the whole forward step, argmax included, replayed),
and writes one CSV row per (config, N). Embeddings and lm_head stay dense in every configuration.

usage: ../gpu_run.sh python decode_bench.py --repo neuralmagic/Llama-2-7b-pruned50-retrained --tag llama2-7b-nm50 \
         --configs dense,k2_comp24:le2of4:0.7,... --N 1,8,32 --csv ../results/E2E_decode.csv
"""
import argparse, csv, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "weights", "scripts"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
from maskstats import le2of4_rows_mask, n_m_mask, topk_rows_mask
from wanda_prune import find_blocks, USE_ST
import sparse_lib as sl

PROMPT = ("The history of the GPU begins with fixed-function graphics pipelines in the 1990s. Over the following "
          "decades, programmable shaders turned these chips into general-purpose parallel processors, and today "
          "they run most of the world's machine learning. This essay describes how that happened, starting with the "
          "first consumer cards, the arrival of unified shader architectures, and the research groups that first noticed "
          "that a graphics card could multiply matrices faster than any processor they could buy. It then turns to ")


def parse_cfg(s):
    if s == "dense":
        return {"name": "dense", "kernel": None, "pattern": None, "sparsity": 0.0}
    k, pat, sp = s.split(":")
    return {"name": s, "kernel": k, "pattern": pat, "sparsity": float(sp)}


def make_mask(W, xnorm, pattern, s):
    score = W.abs().float() * xnorm.to(W.device)
    if pattern == "le2of4":
        return le2of4_rows_mask(score, s)
    if pattern == "unstructured":
        return topk_rows_mask(score, s)
    if pattern == "2of4":
        return n_m_mask(score)
    raise ValueError(pattern)


def set_module(model, name, mod):
    parent = model.get_submodule(name.rsplit(".", 1)[0])
    setattr(parent, name.rsplit(".", 1)[1], mod)


def extra_kwargs(model, B, ctx):
    """OPT builds attention_mask = ones(B, past_seen + 1) when none is given, and past_seen comes from a device
    reduction over the static cache, which needs a host sync and cannot be captured. An explicit all-ones mask of
    the cache length takes that path out; the causal part still comes from cache_position. LLaMA needs nothing."""
    if model.config.model_type == "opt":
        return {"attention_mask": torch.ones(B, ctx, device="cuda", dtype=torch.long)}
    return {}


@torch.no_grad()
def prefill(model, cache, ids, ctx):
    B, P = ids.shape
    pos = torch.arange(P, device="cuda")
    out = model(input_ids=ids, position_ids=pos.unsqueeze(0).expand(B, -1), cache_position=pos, past_key_values=cache, use_cache=True,
                **extra_kwargs(model, B, ctx))
    return out.logits


@torch.no_grad()
def decode_eager(model, cache, first, P, steps, ctx):
    B = first.shape[0]
    kw = extra_kwargs(model, B, ctx)
    ids = first.clone()
    pos = torch.full((B, 1), P, device="cuda", dtype=torch.long)
    cpos = torch.tensor([P], device="cuda", dtype=torch.long)
    toks = torch.empty(steps, B, dtype=torch.long, device="cuda")
    first_logits = None
    torch.cuda.synchronize(); t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for i in range(steps):
        out = model(input_ids=ids, position_ids=pos, cache_position=cpos, past_key_values=cache, use_cache=True, **kw)
        lg = out.logits[:, -1].float()
        if i == 0: first_logits = lg.clone()
        ids = lg.argmax(-1, keepdim=True)
        toks[i] = ids[:, 0]
        pos += 1; cpos += 1
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / steps, toks, first_logits


@torch.no_grad()
def decode_graph(model, cache, first, P, steps, ctx):
    """One CUDA graph = forward step + argmax + advance; replayed `steps` times."""
    B = first.shape[0]
    kw = extra_kwargs(model, B, ctx)
    g_ids = first.clone()
    g_pos = torch.full((B, 1), P, device="cuda", dtype=torch.long)
    g_cpos = torch.tensor([P], device="cuda", dtype=torch.long)
    g_logits = torch.empty(B, model.config.vocab_size, device="cuda", dtype=torch.float32)

    def step():
        out = model(input_ids=g_ids, position_ids=g_pos, cache_position=g_cpos, past_key_values=cache, use_cache=True, **kw)
        g_logits.copy_(out.logits[:, -1].float())
        g_ids.copy_(g_logits.argmax(-1, keepdim=True))
        g_pos.add_(1); g_cpos.add_(1)

    # warm-up on a side stream at positions >= P (they are overwritten / masked later), then capture
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    # reset the state to "just after prefill": the graph reads g_ids / g_pos / g_cpos, so set them back.
    # The warm-up and capture wrote cache entries at positions P..P+3; the causal mask hides positions > cpos,
    # and the real decode overwrites them in order, so no reset of the cache is needed.
    g_ids.copy_(first); g_pos.fill_(P); g_cpos.fill_(P)
    toks = torch.empty(steps, B, dtype=torch.long, device="cuda")
    first_logits = None
    torch.cuda.synchronize(); t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for i in range(steps):
        g.replay()
        if i == 0: first_logits = g_logits.clone()
        toks[i].copy_(g_ids[:, 0])
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / steps, toks, first_logits, g


# order matters: the SDPA kernels are "fmha_cutlassF_..." and must not be counted as cuBLAS/CUTLASS GEMMs
CATS = [("sparse_linear", ("k2_comp24", "k1_rowgather", "k0_sp24", "xmma_sparse", "spmma", "cusparseLt", "sparse_gemm")),
        ("attention", ("fmha", "flash", "attention", "sdp", "mem_eff", "softmax")),
        ("cublas", ("gemm", "gemv", "cutlass", "xmma", "splitk", "cublas")),
        ("memset", ("memset", "Memset", "fill"))]


def profile_graph(g, reps=10):
    """CUDA-kernel time per token of a replayed graph, by category (CUPTI sees the kernels inside the graph)."""
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps): g.replay()
        torch.cuda.synchronize()
    by = {c: 0.0 for c, _ in CATS}; by["other"] = 0.0
    top = {}
    for e in prof.key_averages():
        if e.device_type != torch.autograd.DeviceType.CUDA: continue
        t = e.self_device_time_total / 1e3 / reps  # us -> ms per token
        if t <= 0: continue
        nm = e.key
        cat = next((c for c, subs in CATS if any(x.lower() in nm.lower() for x in subs)), "other")
        by[cat] += t
        top[nm[:60]] = top.get(nm[:60], 0.0) + t
    by["total_kernel_ms"] = sum(by.values())
    by["top"] = "; ".join(f"{k}={v:.3f}" for k, v in sorted(top.items(), key=lambda kv: -kv[1])[:6])
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--configs", required=True); ap.add_argument("--N", default="1,8,32")
    ap.add_argument("--ctx", type=int, default=256, help="static KV cache length")
    ap.add_argument("--prompt", type=int, default=64); ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--csv", default=os.path.join(HERE, "..", "results", "E2E_decode.csv"))
    ap.add_argument("--profile", action="store_true", help="also profile the replayed graph and write a per-category kernel-time breakdown")
    ap.add_argument("--breakdown-csv", default=os.path.join(HERE, "..", "results", "E2E_breakdown.csv"))
    a = ap.parse_args()
    Ns = [int(x) for x in a.N.split(",")]
    assert a.prompt + a.steps + 4 <= a.ctx

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.repo, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(a.repo, torch_dtype=torch.float16, device_map="cuda", use_safetensors=USE_ST(a.repo), low_cpu_mem_usage=True)
    model.eval(); model.config.use_cache = True
    lname, blocks = find_blocks(model)
    targets = [f"{lname}.{L}.{n}" for L in range(len(blocks)) for n, m in blocks[L].named_modules() if isinstance(m, torch.nn.Linear)]
    dense_cpu = {n: model.get_submodule(n).weight.detach().to("cpu", torch.float16).contiguous() for n in targets}
    bias_cpu = {n: (None if model.get_submodule(n).bias is None else model.get_submodule(n).bias.detach().cpu()) for n in targets}
    xnorm = torch.load(os.path.join(HERE, "calib", f"{a.tag}_xnorm.pt"), weights_only=False)["xnorm"]
    print(f"{a.tag}: {len(targets)} decoder Linears; loaded in {time.time()-t0:.0f}s; GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
    other_bytes = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if not any(n.startswith(t) for t in targets))
    print(f"non-decoder-Linear parameters (embeddings, lm_head, norms): {other_bytes/2**20:.0f} MiB", flush=True)

    ids1 = tok(PROMPT, return_tensors="pt").input_ids[:, :a.prompt].cuda()
    assert ids1.shape[1] == a.prompt, ids1.shape

    def restore_dense():
        for n in targets:
            m = model.get_submodule(n)
            if isinstance(m, sl.SparseLinear):
                m.p.release()
            lin = torch.nn.Linear(dense_cpu[n].shape[1], dense_cpu[n].shape[0], bias=bias_cpu[n] is not None, device="cuda", dtype=torch.float16)
            lin.weight.data.copy_(dense_cpu[n])
            if bias_cpu[n] is not None: lin.bias.data.copy_(bias_cpu[n])
            set_module(model, n, lin)
        torch.cuda.empty_cache()

    rows = []
    fieldnames = ["model", "config", "kernel", "pattern", "sparsity", "N", "ctx", "prompt", "steps", "linear_bytes", "bits_per_weight",
                  "total_weight_bytes", "ms_per_token_graph", "ms_per_token_eager", "tok_per_s_graph", "tok_per_s_eager",
                  "roofline_ms_957GBps", "logit_maxabs_vs_masked_dense", "top1_agree_vs_masked_dense", "graph_vs_eager_token_agree",
                  "graph_vs_eager_logit_maxabs", "sample"]
    for cfg in [parse_cfg(c) for c in a.configs.split(",")]:
        print(f"\n=== {cfg['name']} ===", flush=True)
        restore_dense()
        tcfg = time.time()
        linear_bytes = sum(w.numel() * 2 for w in dense_cpu.values())
        bpw = 16.0
        ref_logits = None
        if cfg["kernel"]:
            masks = {}
            with torch.no_grad():
                for n in targets:
                    m = model.get_submodule(n)
                    mk = make_mask(m.weight.data, xnorm[n], cfg["pattern"], cfg["sparsity"])
                    m.weight.data.mul_(mk.to(torch.float16))
                    masks[n] = mk.cpu()
                # reference: masked dense model on the prompt
                cache = StaticCache(config=model.config, max_cache_len=a.ctx)
                ref_logits = prefill(model, cache, ids1, a.ctx)[0, -1].float().clone()
                del cache
                linear_bytes = 0
                for i, n in enumerate(targets):
                    m = model.get_submodule(n)
                    Wm = m.weight.data.to("cpu", torch.float16).contiguous()
                    # replace this module first so its dense weight is dropped, then hand the memory back to the
                    # driver before the plugin's cudaMalloc (torch's caching allocator would otherwise keep it)
                    set_module(model, n, torch.nn.Identity()); del m
                    if i % 8 == 0: torch.cuda.empty_cache()
                    sp = sl.SparseLinear(cfg["kernel"], Wm, masks[n], bias_cpu[n])
                    linear_bytes += sp.p.bytes
                    set_module(model, n, sp)
                torch.cuda.empty_cache()
            bpw = 8.0 * linear_bytes / sum(w.numel() for w in dense_cpu.values())
            act = sum(int(mk.sum()) for mk in masks.values()) / sum(mk.numel() for mk in masks.values())
            print(f"packed {len(targets)} matrices: {linear_bytes/2**30:.2f} GiB, {bpw:.2f} bits/weight, actual sparsity {1-act:.4f}; "
                  f"{time.time()-tcfg:.0f}s; GPU {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
        total_bytes = linear_bytes + other_bytes
        # correctness of the sparse model vs the masked dense model (prompt logits)
        cache = StaticCache(config=model.config, max_cache_len=a.ctx)
        lg = prefill(model, cache, ids1, a.ctx)[0, -1].float()
        del cache
        if ref_logits is None: ref_logits = lg
        maxabs = (lg - ref_logits).abs().max().item()
        top1 = int(lg.argmax() == ref_logits.argmax())
        print(f"prompt logits vs masked dense: max |diff| {maxabs:.3f} (logit scale {ref_logits.abs().max().item():.1f}), top-1 {'same' if top1 else 'DIFFERENT'}", flush=True)

        for N in Ns:
            sup = all((not isinstance(model.get_submodule(n), sl.SparseLinear)) or model.get_submodule(n).p.supports(N) for n in targets)
            if not sup:
                print(f"N={N}: unsupported by {cfg['kernel']}", flush=True); continue
            ids = ids1.expand(N, -1).contiguous()
            cache = StaticCache(config=model.config, max_cache_len=a.ctx)
            first = prefill(model, cache, ids, a.ctx)[:, -1].float().argmax(-1, keepdim=True)
            ms_e, toks_e, lg_e = decode_eager(model, cache, first, a.prompt, a.steps, a.ctx)
            del cache; torch.cuda.empty_cache()
            cache = StaticCache(config=model.config, max_cache_len=a.ctx)
            first = prefill(model, cache, ids, a.ctx)[:, -1].float().argmax(-1, keepdim=True)
            ms_g, toks_g, lg_g, g = decode_graph(model, cache, first, a.prompt, a.steps, a.ctx)
            if a.profile:
                by = profile_graph(g)
                brow = dict(model=a.tag, config=cfg["name"], N=N, ms_per_token_graph=round(ms_g, 3),
                            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in by.items()})
                new = not os.path.exists(a.breakdown_csv)
                with open(a.breakdown_csv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(brow)); 
                    if new: w.writeheader()
                    w.writerow(brow)
                print(f"       kernel time by category (ms/token): " + ", ".join(f"{k} {v:.3f}" for k, v in by.items() if k != "top"), flush=True)
                print(f"       top kernels: {by['top']}", flush=True)
            del g, cache; torch.cuda.empty_cache()
            agree = (toks_e == toks_g).float().mean().item()
            lgdiff = (lg_e - lg_g).abs().max().item()
            sample = tok.decode(toks_g[:24, 0].tolist()).replace("\n", " ")
            roof = total_bytes / 957e9 * 1e3
            row = dict(model=a.tag, config=cfg["name"], kernel=cfg["kernel"] or "cublas", pattern=cfg["pattern"] or "dense", sparsity=cfg["sparsity"],
                       N=N, ctx=a.ctx, prompt=a.prompt, steps=a.steps, linear_bytes=linear_bytes, bits_per_weight=round(bpw, 3),
                       total_weight_bytes=total_bytes, ms_per_token_graph=round(ms_g, 3), ms_per_token_eager=round(ms_e, 3),
                       tok_per_s_graph=round(1000 / ms_g * N, 1), tok_per_s_eager=round(1000 / ms_e * N, 1), roofline_ms_957GBps=round(roof, 3),
                       logit_maxabs_vs_masked_dense=round(maxabs, 4), top1_agree_vs_masked_dense=top1,
                       graph_vs_eager_token_agree=round(agree, 4), graph_vs_eager_logit_maxabs=round(lgdiff, 4), sample=sample)
            rows.append(row)
            print(f"N={N:2d}: graph {ms_g:7.3f} ms/token ({1000/ms_g*N:7.1f} tok/s)   eager {ms_e:7.3f} ms/token   "
                  f"roofline {roof:6.3f} ms   graph/eager tokens agree {agree:.3f}, first-step logit maxdiff {lgdiff:.3f}", flush=True)
            print(f"       sample: {sample!r}", flush=True)
            new = not os.path.exists(a.csv)
            with open(a.csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if new: w.writeheader()
                w.writerow(row)
    print(f"\ndone in {time.time()-t0:.0f}s; {len(rows)} rows appended to {a.csv}")


if __name__ == "__main__":
    main()
