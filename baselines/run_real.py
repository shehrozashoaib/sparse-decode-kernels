"""Run the official baselines on REAL pruned weights (weights/manifest_all.json), cold L2, one GPU-lock hold per
(layer, mask, driver). Resumable (results/real_done.txt). Output: results/baselines_real.csv (+ model, layer, method).

    python3 -I run_real.py [--models opt-6.7b,llama2-7b-nm50] [--iters 30]
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W = os.path.join(ROOT, "weights")
GPU = os.path.join(ROOT, "gpu_run.sh")
PY = sys.executable if __import__("importlib.util").util.find_spec("torch") else "/home/shehroz/anaconda3/envs/py312/bin/python"
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="opt-6.7b,llama2-7b-nm50")
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--out", default=os.path.join(HERE, "results", "baselines_real.csv"))
ap.add_argument("--sparsities", default=None, help="comma list (e.g. 0.55,0.65,0.75); when given, ONLY models x --methods x these are run")
ap.add_argument("--methods", default="wanda", help="mask methods for --sparsities mode")
ap.add_argument("--manifest", default=os.path.join(W, "manifest_all.json"), help="harness-format manifest (e.g. weights/manifest_iso.json)")
ap.add_argument("--only", default=None, help="run only this driver (flashllm, spinfer, sputnik, cusparse, cusparselt)")
args = ap.parse_args()
DONE = os.path.join(HERE, "results", "real_done.txt") if args.out == ap.get_default("out") else args.out + ".done"  # another --out (another GPU) has its own list
done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()

# which (model, method, sparsity) to run
want = set()
if args.sparsities:   # iso-perplexity study: exactly models x methods x sparsities, nothing else
    for m in args.models.split(","):
        for meth in args.methods.split(","):
            for sp in args.sparsities.split(","):
                want.add((m, meth, round(float(sp), 4)))
else:
    for m in args.models.split(","):
        for sp in (0.5, 0.6, 0.7, 0.8, 0.9):
            want.add((m, "wanda", sp))
        want.add((m, "wanda_2of4", 0.5))
    want.add(("llama2-7b-nm50", "sparsegpt_retrained", 0.5))
    want.add(("llama2-7b-nm70", "sparsegpt_retrained", 0.7))

jobs = []  # (key, cmd, env)
cublas_done = set()
for e in json.load(open(args.manifest)):
    model = e["model"].split(":")[0]
    for mk in e["masks"]:
        key3 = (model, mk["method"], round(float(mk["sparsity"]), 4))
        if key3 not in want:
            continue
        M, K, layer, method = e["M"], e["K"], e["layer"], mk["method"]
        sp = int(round(mk["sparsity"] * 100))
        dense, mask = os.path.join(W, e["dense"]), os.path.join(W, mk["path"])
        tag = f"{model},{layer},{method}"
        common = [str(M), str(K), str(sp)]
        tail = [args.out, "--iters", str(args.iters), "--dense", dense, "--mask", mask, "--tag", tag]
        if method.endswith("2of4"):
            jobs.append((f"cusparselt|{tag}|{sp}", [PY, "-I", os.path.join(HERE, "cusparselt", "run_24.py"), "--dense", dense,
                         "--mask", mask, "--M", str(M), "--K", str(K), "--tag", tag, "--N", "8,16,32", "--iters", str(args.iters),
                         "--out", args.out], {}))
            continue
        extra = []
        if (model, layer) not in cublas_done:  # cuBLAS dense once per layer (independent of the mask)
            extra = ["--cublas-N", "1,2,4,8,16,32"]
            cublas_done.add((model, layer))
        jobs.append((f"flashllm|{tag}|{sp}", [os.path.join(HERE, "flash_llm", "bench_flashllm")] + common + ["8,16,32"] + tail
                     + ["--splitk", "2,4,6,8,16"] + extra, {}))
        jobs.append((f"spinfer|{tag}|{sp}", [os.path.join(HERE, "spinfer", "bench_spinfer")] + common + ["8,16,32"] + tail
                     + ["--splitk", "2,4,6,8,16", "--no-bundled-flashllm"], {}))
        jobs.append((f"sputnik|{tag}|{sp}", [os.path.join(HERE, "sputnik", "bench_sputnik")] + common + ["1,2,4,8,16,32"] + tail
                     + ["--fp16-only"], {}))
        jobs.append((f"cusparse|{tag}|{sp}", [os.path.join(HERE, "cusparse", "bench_cusparse")] + common + ["1,2,4,8,16,32"] + tail,
                     {"CUSPARSE_ALGS": "cusparse_csr_alg3,cusparse_csr_spmv"}))

if args.only:
    jobs = [j for j in jobs if j[0].split("|")[0] == args.only]
print(f"{len(jobs)} invocations, {len(done)} already done", flush=True)
for i, (key, cmd, env) in enumerate(jobs):
    if key in done:
        continue
    print(f"[{i+1}/{len(jobs)}] {key}", flush=True)
    r = subprocess.run([GPU] + cmd, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in r.stdout.splitlines():
        if not line.startswith("   ") and ("official" in line or "WRONG" in line or "INCORRECT" in line or "rror" in line
                                            or "unsupported" in line or line.startswith("cusparselt") or line.startswith("cublas")):
            print("   " + line[:200], flush=True)
    if r.returncode != 0:
        print(f"   FAILED rc={r.returncode}: {r.stdout[-800:]}", flush=True)
        continue
    with open(DONE, "a") as f:
        f.write(key + "\n")
print("real sweep done", flush=True)
