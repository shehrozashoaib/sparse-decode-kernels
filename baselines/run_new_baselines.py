"""Sweep the CUDA-core baselines found by the K1 novelty review (MACKO-SpMV, DASP, GeneralSparse) over the synthetic grid
and the real masks. Resumable (results/newbase_done.txt). GPU access: every driver goes through gpu_run.sh per invocation.

usage: run_new_baselines.py [--what macko,dasp,gs] [--real] [--gs-N 8,16,32] [--gs-shapes all|4096x4096,4096x11008]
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
ap = argparse.ArgumentParser()
ap.add_argument("--what", default="macko,dasp,gs")
ap.add_argument("--real", action="store_true")
ap.add_argument("--gs-N", default="8,16,32")
ap.add_argument("--gs-shapes", default="all")
ap.add_argument("--models", default="opt-6.7b,llama2-7b-nm50")
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--gs-layer-filter", default="", help="real masks: only layers whose name contains this substring go to GeneralSparse")
ap.add_argument("--gs-sparsities", default="50,60,70,80,90", help="sparsities (percent) GeneralSparse runs")
ap.add_argument("--gs-methods", default="wanda,sparsegpt_retrained")
ap.add_argument("--manifest", default=None, help="mask manifest (default weights/manifest_all.json)")
ap.add_argument("--methods", default="wanda", help="with --sparsities: mask methods to run")
ap.add_argument("--sparsities", default=None, help="comma list (e.g. 0.55,0.65,0.75); when given, ONLY --models x --methods x these are run")
ap.add_argument("--dasp-raw", action="store_true", help="save DASP's raw stdout for one synthetic case (diagnostics)")
ap.add_argument("--out", default=None, help="CSV for --real rows (default results/baselines_real.csv); gets its own .done list")
args = ap.parse_args()
what = args.what.split(",")
DONE = args.out + ".new.done" if args.out else os.path.join(HERE, "results", "newbase_done.txt")
done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
out_syn = os.path.join(HERE, "results", "newbase.csv")
out_real = args.out or os.path.join(HERE, "results", "baselines_real.csv")

jobs = []
def add(key, cmd):
    jobs.append((key, cmd))

SHAPES = [(4096, 4096), (11008, 4096), (4096, 11008), (16384, 4096), (4096, 16384)]
SPS = [50, 60, 70, 80, 90]
if not args.real:
    for M, K in SHAPES:
        for sp in SPS:
            c = [str(M), str(K), str(sp)]
            if "macko" in what:
                add(f"macko|iid|{M}x{K}|{sp}", [GPU, os.path.join(HERE, "macko", "bench_macko")] + c + ["1", out_syn, "--iters", str(args.iters)])
            if "dasp" in what:
                add(f"dasp|iid|{M}x{K}|{sp}", [sys.executable, "-I", os.path.join(HERE, "dasp", "run_dasp.py")] + c + [out_syn])
            if "gs" in what and (args.gs_shapes == "all" or f"{M}x{K}" in args.gs_shapes.split(",")) and str(sp) in args.gs_sparsities.split(","):
                for n in args.gs_N.split(","):
                    add(f"gs|iid|{M}x{K}|{sp}|N{n}", [sys.executable, "-I", os.path.join(HERE, "generalsparse", "run_gs.py")] + c + [n, out_syn, "--iters", str(args.iters)])
else:
    want = set()
    if args.sparsities:
        for m in args.models.split(","):
            for meth in args.methods.split(","):
                for sp in args.sparsities.split(","):
                    want.add((m, meth, round(float(sp), 4)))
    else:
        for m in args.models.split(","):
            for sp in (0.5, 0.6, 0.7, 0.8, 0.9):
                want.add((m, "wanda", sp))
        want.add(("llama2-7b-nm50", "sparsegpt_retrained", 0.5))
        want.add(("llama2-7b-nm70", "sparsegpt_retrained", 0.7))
    manifest = args.manifest or os.path.join(W, "manifest_all.json")
    for e in json.load(open(manifest)):
        model = e["model"].split(":")[0]
        for mk in e["masks"]:
            if (model, mk["method"], round(float(mk["sparsity"]), 4)) not in want:
                continue
            M, K, layer, method = e["M"], e["K"], e["layer"], mk["method"]
            sp = int(round(mk["sparsity"] * 100))
            dense, mask = os.path.join(W, e["dense"]), os.path.join(W, mk["path"])
            tag = f"{model},{layer},{method}"
            c = [str(M), str(K), str(sp)]
            wt = ["--dense", dense, "--mask", mask, "--tag", tag]
            if "macko" in what:
                add(f"macko|{tag}|{sp}", [GPU, os.path.join(HERE, "macko", "bench_macko")] + c + ["1", out_real, "--iters", str(args.iters)] + wt)
            if "dasp" in what:
                add(f"dasp|{tag}|{sp}", [sys.executable, "-I", os.path.join(HERE, "dasp", "run_dasp.py")] + c + [out_real] + wt)
            if ("gs" in what and (args.gs_shapes == "all" or f"{M}x{K}" in args.gs_shapes.split(",")) and str(sp) in args.gs_sparsities.split(",")
                    and args.gs_layer_filter in layer and method in args.gs_methods.split(",")):
                for n in args.gs_N.split(","):
                    add(f"gs|{tag}|{sp}|N{n}", [sys.executable, "-I", os.path.join(HERE, "generalsparse", "run_gs.py")] + c + [n, out_real, "--iters", str(args.iters)] + wt)

if args.dasp_raw:
    raw = os.path.join(HERE, "results", "dasp_raw_4096x4096_s70.txt")
    add("dasp|raw|4096x4096|70", ["bash", "-c", f"cd {HERE}/dasp && ./make_mtx 4096 4096 70 mtx/raw.mtx && cd DASP && {GPU} ./spmv_half ../mtx/raw.mtx > {raw} 2>&1; rm -f ../mtx/raw.mtx; tail -5 {raw}"])
print(f"{len(jobs)} invocations, {len(done)} already done", flush=True)
for i, (key, cmd) in enumerate(jobs):
    if key in done:
        continue
    print(f"[{i+1}/{len(jobs)}] {key}", flush=True)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in r.stdout.splitlines():
        if any(t in line for t in ("official", "WRONG", "FAILED", "rror", "unsupported", "generation:", "best candidate", "COLD", "dasp_fp16", "generalsparse M=")):
            print("   " + line[:220], flush=True)
    if r.returncode != 0:
        print(f"   FAILED rc={r.returncode}: {r.stdout[-600:]}", flush=True)
        continue
    with open(DONE, "a") as f:
        f.write(key + "\n")
print("new-baselines sweep done", flush=True)
