#!/usr/bin/env python3
"""Sweep driver for the common harness: runs ./bench over (layer, sparsity) x kernel x N and plots.

    python sweep.py --tag llama7b --manifest ../weights/manifest.json [--models llama2-7b] [--kernels a,b]
    python sweep.py --tag synth --synthetic 4096x11008,4096x4096 --sparsities 0.5,0.7,0.9 [--pattern iid]
    python sweep.py --tag synth --plot-only            # re-plot results/synth.csv

Every bench invocation goes through ../gpu_run.sh (the GPU lock). One invocation per (layer, kernel) so
one crashing kernel loses one row, not the shape. Rows append to results/<tag>.csv (same columns as
bench's stdout); plots go to results/<tag>_*.png:
    <tag>_<layer>_us.png        us vs sparsity per kernel, panels N=1 and N=8
    <tag>_<layer>_speedup.png   speedup vs cuBLAS dense, kernel x sparsity heatmap at N=8

Manifest (weights/manifest.json, written by the weights agent): a list (or {"layers": [...]}) of entries
    {"model": "llama2-7b", "layer": "down_0", "M": 4096, "K": 11008, "dense": "llama2-7b/down_0.dense.bin",
     "masks": {"50": "llama2-7b/down_0.s50.mask.bin", "70": ...}}
Paths are relative to the manifest's directory; "masks" may also be a list of {"sparsity", "path"}.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.environ.get("HARNESS_BENCH") or os.path.join(HERE, "bench")
GPU_RUN = os.path.join(ROOT, "gpu_run.sh")
RESULTS = os.path.join(ROOT, "results")

# Fixed categorical slots (dataviz palette), assigned by kernel name so a kernel keeps its colour across plots.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
KNOWN_ORDER = ["cublas_dense", "flashllm_dense", "flashllm_tiledcsl", "flashllm_tiledcsl_reorder",
               "flashllm_bitmap", "cusparse_csr", "cusparselt_24"]


def registered_kernels():
    return subprocess.run([BENCH, "--list"], capture_output=True, text=True, check=True).stdout.split()


def load_manifest(path, models=None, layers=None, methods=None):
    with open(path) as f:
        man = json.load(f)
    if isinstance(man, dict):
        man = man.get("layers") or [l for m in man.get("models", {}).values() for l in m.get("layers", [])]
    base = os.path.dirname(os.path.abspath(path))
    def resolve(rel):  # paths are relative to the manifest's directory, or to its parent (weights/<m>/manifest.json)
        cand = os.path.join(base, rel)
        return cand if os.path.exists(cand) else os.path.join(os.path.dirname(base), rel)
    jobs = []
    for e in man:
        if models and e.get("model") not in models:
            continue
        M, K = (e["M"], e["K"]) if "M" in e else e["shape"]
        masks = e.get("masks", {})
        # two schemas: {"50": path} dicts, or lists of {"sparsity"|"sparsity_target", "path", ["method"]}
        # (weights/<model>/manifest.json uses the list form with "layer_name" / "dense_path")
        if isinstance(masks, dict):
            items = [(sp, mpath, None) for sp, mpath in masks.items()]
        else:
            items = [(m.get("sparsity", m.get("sparsity_target")), m["path"], m.get("method")) for m in masks]
        layer = e.get("layer", e.get("layer_name", "layer"))
        dense = e.get("dense", e.get("dense_path"))
        if layers and not any(l in layer for l in layers):
            continue
        for sp, mpath, method in items:
            if methods and method not in methods:
                continue
            jobs.append(dict(model=e.get("model", "model"), layer=layer + (f"_{method}" if method else ""), M=M, K=K,
                             dense=resolve(dense), mask=resolve(mpath), sparsity=sp))
    return jobs


def run_bench(job, kernel, Ns, csv_path, flush, extra):
    if "dense" in job:
        cmd = ["--dense", job["dense"], "--mask", job["mask"], "--M", str(job["M"]), "--K", str(job["K"])]
    else:
        cmd = ["--synthetic", str(job["M"]), str(job["K"]), str(job["sparsity"]), "--pattern", job["pattern"]]
    cmd = [GPU_RUN, BENCH, *cmd, "--model", job["model"], "--layer", job["layer"], "--N", ",".join(map(str, Ns)),
           "--kernels", kernel, "--csv", csv_path, *(["--flush"] if flush else []), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = [l for l in r.stderr.splitlines() if l.startswith(f"[{kernel}]") and " N=" in l]
    print(f"{job['model']}/{job['layer']} s={job['sparsity']} {kernel}: " +
          ("; ".join(l.split("]", 1)[1].split("GB/s eff")[0].strip() for l in tail) if r.returncode == 0
           else f"FAILED ({r.returncode}): {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}"), flush=True)


def plot(csv_path, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm

    rows = [r for r in csv.DictReader(open(csv_path)) if r["mode"] != "flush"]
    if not rows:
        print("no rows to plot"); return
    kernels = sorted({r["kernel"] for r in rows}, key=lambda k: (KNOWN_ORDER.index(k) if k in KNOWN_ORDER else 99, k))
    color = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(kernels)}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e3", "grid.linewidth": 0.6, "font.size": 9})
    layers = sorted({(r["model"], r["layer"], r["M"], r["K"]) for r in rows})
    for model, layer, M, K in layers:
        sub = [r for r in rows if (r["model"], r["layer"]) == (model, layer)]
        sps = sorted({round(float(r["sparsity_actual"]), 2) for r in sub})
        name = f"{tag}_{model}_{layer}".replace("/", "_")

        # ---- us vs sparsity, panels N=1 and N=8
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        ymax = 0
        for ax, N in zip(axes, ("1", "8")):
            ref = [float(r["us_median"]) for r in sub if r["kernel"] == "cublas_dense" and r["N"] == N and r["pass"] == "1"]
            ymax = max(ymax, 2.5 * max(ref) if ref else 0)  # clip slow baselines to keep the fast kernels legible
            for k in kernels:
                pts = sorted((round(float(r["sparsity_actual"]), 2), float(r["us_median"]))
                             for r in sub if r["kernel"] == k and r["N"] == N and r["pass"] == "1")
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color[k], lw=1.6, ms=4, label=k)
            ax.set_title(f"N = {N}", loc="left")
            ax.set_xlabel("sparsity")
            ax.set_ylim(0, ymax or None)
        axes[0].set_ylabel("us per layer (median; y clipped at 2.5x cuBLAS)")
        axes[1].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle(f"{model} {layer}  W {M} x {K}  (failed checks omitted)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, name + "_us.png"), dpi=150)
        plt.close(fig)

        # ---- speedup vs cuBLAS heatmap at N=8 (diverging around 1x)
        grid = np.full((len(kernels), len(sps)), np.nan)
        for r in sub:
            if r["N"] == "8" and r["pass"] == "1" and r["speedup_vs_cublas"] not in ("nan", ""):
                grid[kernels.index(r["kernel"]), sps.index(round(float(r["sparsity_actual"]), 2))] = float(r["speedup_vs_cublas"])
        keep = [i for i in range(len(kernels)) if np.isfinite(grid[i]).any()]  # drop kernels that never ran here
        grid, knames = grid[keep], [kernels[i] for i in keep]
        fig, ax = plt.subplots(figsize=(3.6 + 1.0 * len(sps), 1.0 + 0.4 * len(knames)))
        vmax = max(1.5, np.nanmax(grid)) if np.isfinite(grid).any() else 2
        im = ax.imshow(grid, cmap="RdBu", norm=TwoSlopeNorm(vcenter=1.0, vmin=0, vmax=vmax), aspect="auto")
        ax.set_xticks(range(len(sps)), [f"{s:.0%}" for s in sps])
        ax.set_yticks(range(len(knames)), knames)
        ax.grid(False)
        for i in range(len(knames)):
            for j in range(len(sps)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}x", ha="center", va="center", fontsize=8,
                            color="#f0efec" if abs(grid[i, j] - 1) > 0.5 * max(1, vmax - 1) else "#0b0b0b")
        ax.set_title(f"speedup vs cuBLAS dense at N = 8\n{model} {layer}", loc="left", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.04, label="x faster than cuBLAS")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, name + "_speedup.png"), dpi=150)
        plt.close(fig)
    print(f"plots: {RESULTS}/{tag}_*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="results/<tag>.csv and plots")
    ap.add_argument("--manifest", help="weights manifest.json")
    ap.add_argument("--models", help="comma list of model names from the manifest")
    ap.add_argument("--layers", help="comma list of substrings; keep manifest layers whose name contains one")
    ap.add_argument("--methods", help="comma list of mask methods to keep (e.g. wanda,sparsegpt_retrained)")
    ap.add_argument("--synthetic", help="comma list of MxK shapes, e.g. 4096x11008,4096x4096")
    ap.add_argument("--sparsities", default="0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--pattern", default="iid", help="synthetic mask: iid | row | 24 | le2of4")
    ap.add_argument("--N", default="1,2,4,8,16,32")
    ap.add_argument("--kernels", help="comma list; default: every registered plugin")
    ap.add_argument("--flush", action="store_true", help="flush-buffer timing instead of replicas")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip (layer, kernel) pairs already present in the CSV")
    ap.add_argument("bench_args", nargs="*", help="extra args passed to bench after --")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    csv_path = os.path.join(RESULTS, f"{args.tag}.csv")
    if not args.plot_only:
        if not os.path.exists(BENCH):
            sys.exit("build first: make -C harness")
        jobs = []
        if args.manifest:
            jobs += load_manifest(args.manifest, args.models.split(",") if args.models else None,
                                  args.layers.split(",") if args.layers else None,
                                  args.methods.split(",") if args.methods else None)
        if args.synthetic:
            for shape in args.synthetic.split(","):
                M, K = map(int, shape.lower().split("x"))
                for s in args.sparsities.split(","):
                    jobs.append(dict(model="synthetic", layer=f"{M}x{K}_{args.pattern}", M=M, K=K, sparsity=float(s),
                                     pattern=args.pattern))
        if not jobs:
            sys.exit("nothing to run: give --manifest or --synthetic")
        kernels = args.kernels.split(",") if args.kernels else registered_kernels()
        Ns = [int(n) for n in args.N.split(",")]
        done = set()
        if args.resume and os.path.exists(csv_path):
            for r in csv.DictReader(open(csv_path)):
                done.add((r["kernel"], r["model"], r["layer"], round(float(r["sparsity_actual"]), 2)))
        for job in jobs:
            for k in kernels:
                if args.resume and (k, job["model"], job["layer"], round(float(job["sparsity"]), 2)) in done:
                    continue
                run_bench(job, k, Ns, csv_path, args.flush, args.bench_args)
    plot(csv_path, args.tag)


if __name__ == "__main__":
    main()
