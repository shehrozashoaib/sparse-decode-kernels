"""Sparsity sweep: run flash_bench on GPT-2 pruned to 5%, 10%, ..., 95% and plot decode speed.

For each sparsity this exports the pruned GPT-2 (export_gpt2.py), runs ./flash_bench on it 3 times, and
keeps the median N=1 latency of each kernel. It also sweeps one LLaMA-7B-sized MLP layer (4096 x 11008,
random zero positions via --synthetic) to show the same curve without GPT-2's small-kernel overheads.

Token rate = 1 / (time for one pass over all 48 weight matrices at batch 1): the matmul part of a decode
step only, no attention, LayerNorm or sampling.

    python sweep.py              # export + benchmark + plot
    python sweep.py --plot-only  # re-plot from results/sweep.csv
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPARSITIES = [s / 100 for s in range(5, 100, 5)]
KERNELS = ["cuBLAS (dense)", "ours: dense", "Tiled-CSL (Flash-LLM)", "Tiled-CSL + reorder", "bitmap"]
RUNS = 3

ap = argparse.ArgumentParser()
ap.add_argument("--plot-only", action="store_true")
args = ap.parse_args()
csv_path = os.path.join(HERE, "results", "sweep.csv")
os.makedirs(os.path.dirname(csv_path), exist_ok=True)


def n1_latencies(cmd):
    """Run flash_bench, return {kernel: N=1 latency in us} from its latency table."""
    out = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, check=True).stdout
    table = out.split("Latency of one pass")[1]
    lat = {}
    for line in table.splitlines():
        for k in KERNELS:
            if line.startswith(k) and line[len(k):len(k) + 2].isspace():
                lat[k] = float(line[24:].split()[0].rstrip("us"))
    assert len(lat) == len(KERNELS), out
    return lat


def bench(cmd):
    runs = [n1_latencies(cmd) for _ in range(RUNS)]
    return {k: statistics.median(r[k] for r in runs) for k in KERNELS}


if not args.plot_only:
    subprocess.run([sys.executable, "export_gpt2.py", "--sparsity", *map(str, SPARSITIES)], cwd=HERE, check=True)
    rows = []
    for s in SPARSITIES:
        tag = f"gpt2_s{round(s * 100):02d}"
        for model, cmd in [("gpt2", ["./flash_bench", f"weights/{tag}"]),
                           ("llama_mlp", ["./flash_bench", "--synthetic", "4096", "11008", str(s)])]:
            lat = bench(cmd)
            rows.append({"model": model, "sparsity": s, **lat})
            print(f"{model:10s} {s:.0%}: " + "  ".join(f"{k} {v:.0f}us" for k, v in lat.items()), flush=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "sparsity", *KERNELS])
        w.writeheader()
        w.writerows(rows)

# ------------------------------------------------------------------------------------------------- plot
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open(csv_path) as f:
    rows = [{k: (v if k == "model" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = {  # kernel -> (label, color, style)
    "ours: dense": ("Dense, zeros included", "#2a78d6", "-"),
    "Tiled-CSL (Flash-LLM)": ("Flash-LLM (Tiled-CSL)", "#eb6834", "-"),
    "bitmap": ("Bitmap", "#1baf7a", "-"),
    "cuBLAS (dense)": ("cuBLAS, zeros included", "#8a8984", "--"),
}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})


def style(ax, ylabel):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(range(0, 100, 10))
    ax.set_xlim(0, 100)
    ax.set_xlabel("sparsity (% of weights that are zero)")
    ax.set_ylabel(ylabel)


def line(ax, x, y, kernel):
    label, color, ls = SERIES[kernel]
    ax.plot(x, y, ls, color=color, linewidth=2, marker="o", markersize=4.5, label=label)


fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
g = [r for r in rows if r["model"] == "gpt2"]
x = [100 * r["sparsity"] for r in g]

ax = axes[0]
for k in ["cuBLAS (dense)", "ours: dense", "Tiled-CSL (Flash-LLM)", "bitmap"]:
    line(ax, x, [1e6 / r[k] for r in g], k)
style(ax, "tokens / s  (48 matmuls, batch 1)")
ax.set_ylim(bottom=0)
ax.set_title("GPT-2 small: decode token rate", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left")

for ax, model, title in [(axes[1], "gpt2", "GPT-2 small: speedup over dense"),
                         (axes[2], "llama_mlp", "One LLaMA-7B MLP layer (4096×11008): speedup")]:
    m = [r for r in rows if r["model"] == model]
    xm = [100 * r["sparsity"] for r in m]
    ax.axhline(1, color=SERIES["ours: dense"][1], linewidth=1.5, label="Dense, zeros included (= 1)")
    ax.plot(xm, [16 / (32 * (1 - r["sparsity"])) for r in m], ":",
            color=SERIES["Tiled-CSL (Flash-LLM)"][1], linewidth=1.2, label="Flash-LLM if speed = bytes")
    ax.plot(xm, [1 / ((16 * (1 - r["sparsity"]) + 1) / 16) for r in m], ":",
            color=SERIES["bitmap"][1], linewidth=1.2, label="Bitmap if speed = bytes")
    for k in ["Tiled-CSL (Flash-LLM)", "bitmap"]:
        line(ax, xm, [r["ours: dense"] / r[k] for r in m], k)
    style(ax, "speedup over dense kernel at same sparsity")
    ax.set_ylim(0, 6)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

fig.tight_layout()
png = os.path.join(HERE, "results", "sweep.png")
fig.savefig(png, dpi=150)
print("wrote", csv_path, "and", png)
