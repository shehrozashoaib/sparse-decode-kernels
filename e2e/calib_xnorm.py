"""Wanda input norms ||X_j||_2 for EVERY Linear of every decoder block (the per-layer study pruned blocks
0, 16, 31 only; end-to-end decode needs all of them). Same calibration as weights/scripts/wanda_prune.py:
128 x 2048 wikitext-2 train tokens, hooks on the dense model. Saves {module_name: xnorm (K,) fp32}.
usage: ../gpu_run.sh python calib_xnorm.py <hf_repo> <tag>   -> calib/<tag>_xnorm.pt"""
import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights", "scripts"))
import torch
from wanda_prune import find_blocks, get_calib_data, USE_ST
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, tag = sys.argv[1], sys.argv[2]
nsamples, seqlen = 128, 2048
t0 = time.time()
tok = AutoTokenizer.from_pretrained(repo, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map="cuda", use_safetensors=USE_ST(repo), low_cpu_mem_usage=True)
model.eval(); model.config.use_cache = False
lname, blocks = find_blocks(model)
targets = {f"{lname}.{L}.{n}": m for L in range(len(blocks)) for n, m in blocks[L].named_modules() if isinstance(m, torch.nn.Linear)}
print(f"{len(targets)} target Linears in {len(blocks)} blocks; model loaded in {time.time()-t0:.0f}s", flush=True)
sq = {k: torch.zeros(m.in_features, dtype=torch.float64, device="cuda") for k, m in targets.items()}
hooks = []
for k, m in targets.items():
    def hook(mod, inp, out, k=k):
        x = inp[0].reshape(-1, inp[0].shape[-1]).float()
        sq[k] += (x * x).sum(0).double()
    hooks.append(m.register_forward_hook(hook))
data, total = get_calib_data(tok, nsamples, seqlen, 0)
t1 = time.time()
with torch.no_grad():
    for i in range(data.shape[0]):
        model(data[i:i + 1].cuda())
torch.cuda.synchronize()
print(f"calibration: {data.shape[0]} x {data.shape[1]} tokens, {time.time()-t1:.0f}s", flush=True)
out = {"repo": repo, "nsamples": nsamples, "seqlen": seqlen, "dataset": "wikitext-2-raw-v1/train", "seed": 0,
       "xnorm": {k: v.sqrt().float().cpu() for k, v in sq.items()}}
os.makedirs("calib", exist_ok=True)
torch.save(out, f"calib/{tag}_xnorm.pt")
print(f"saved calib/{tag}_xnorm.pt; total {time.time()-t0:.0f}s", flush=True)
