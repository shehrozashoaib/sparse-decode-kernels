"""Accuracy-matched (iso-perplexity) comparison of sparse decode kernels.

Question answered: at EQUAL whole-model perplexity, how much faster is K2 on its <=2-of-4 mask than the best kernel on an
unconstrained mask, and than dense cuBLAS / hardware 2:4 (cuSPARSELt)?  Equal sparsity is the wrong axis because the
<=2-of-4 constraint costs perplexity (PPL.md); this script puts every (kernel, mask family, pruner) on the same axis:
perplexity.

Inputs (all produced by other scripts; nothing is re-measured here)
  weights/ppl_results.jsonl                         ppl(model, method, sparsity): 97_iso_ppl.sh (Wanda grid), 99a_sgpt_ppl.sh (SparseGPT grid)
  results/FULL_wanda.csv FULL_le2of4.csv ISO_*.csv  harness latencies on real masks (method = suffix of the layer name)
  baselines/results/baselines_real.csv              official kernels on the same real masks; rows flagged INCORRECT/WRONG dropped

Pruners: wanda (one-shot, weights/scripts/wanda_prune.py) and sgpt (our SparseGPT, weights/scripts/sparsegpt_prune.py).
Kernel families and the perplexity curve each is charged with:
  dense cuBLAS           dense ppl (pruner-independent)
  cuSPARSELt 2:4         <pruner>_2of4
  best official prior    <pruner> unconstrained  (per layer the fastest correct official kernel at that N)
  bitmap (harness)       <pruner> unconstrained
  K1 (best variant)      <pruner> unconstrained
  K2                     <pruner>_le2of4
  K2 (perm)              wanda_le2of4_perm (latency = K2 on the unpermuted le2of4 mask; the x gather is not timed)
  K2-w4                  <pruner>_le2of4+w4

Per-token time T = num_hidden_layers x sum over a block's layer types of the median latency over the exported blocks
(us/token for all pruned Linear layers, L2 defeated). Between measured sparsities log-ppl and T are interpolated linearly in
sparsity, never extrapolated. For a budget P a family runs at the largest sparsity with ppl <= P; each kernel family may pick
the pruner that gives the lower T at that budget (the pruner is printed). Budgets = ppl of the best unconstrained pruner at
50/60/70%. Speedup of A over B = T_B / T_A.

Outputs: results/ISO_PPL.md, results/tables/iso_ppl_speedups.csv, results/tables/iso_ppl_points.csv, results/fig/iso_ppl_<model>_N<n>.png
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables"); FIG = os.path.join(RES, "fig")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

MODELS = {"llama2-7b-nm50": dict(blocks=32, layers=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
          "opt-6.7b": dict(blocks=32, layers=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])}
N_LIST = [1, 8, 32]
BUDGET_SPARS = [0.5, 0.6, 0.7]
OFFICIAL_PRIORS = {1: ["macko_spmv", "cusparse_csr_spmv", "cusparse_csr_alg3", "sputnik_fp16"],
                   8: ["spinfer", "flashllm", "sputnik_fp16", "cusparse_csr_alg3"],
                   32: ["spinfer", "flashllm", "sputnik_fp16", "cusparse_csr_alg3"]}
OFFICIAL_NAMES = {"macko_spmv": "MACKO-SpMV", "spinfer": "SpInfer", "flashllm": "Flash-LLM", "sputnik_fp16": "Sputnik",
                  "cusparse_csr_alg3": "cuSPARSE", "cusparse_csr_spmv": "cuSPARSE SpMV"}
PRUNERS = {"wanda": dict(unc="wanda", con="wanda_le2of4", perm="wanda_le2of4_perm", w4="wanda_le2of4+w4", m24="wanda_2of4"),
           "sgpt": dict(unc="sgpt", con="sgpt_le2of4", perm=None, w4="sgpt_le2of4+w4", m24="sgpt_2of4")}
KFAMS = ["dense", "cusparselt", "prior", "bitmap", "k1", "k2", "k2perm", "k2w4"]
KLABEL = {"dense": "dense cuBLAS", "cusparselt": "cuSPARSELt 2:4", "prior": "best official prior", "bitmap": "bitmap (harness)",
          "k1": "K1 (best variant)", "k2": "K2 (<=2-of-4)", "k2perm": "K2 (<=2-of-4, permuted)", "k2w4": "K2-w4 (<=2-of-4 + int4)"}
UNCONSTRAINED = ["prior", "bitmap", "k1"]
CONSTRAINED = ["k2", "k2perm"]

out = []
def A(s=""): out.append(s)

# ----------------------------------------------------------------------------- perplexity
tmp = {}
for l in open(os.path.join(ROOT, "weights", "ppl_results.jsonl")):
    r = json.loads(l)
    tmp[(r["model"], r["method"], round(float(r["sparsity_target"]), 4))] = float(r["ppl"])
PPL = {}
for (m, meth, s), v in tmp.items():
    PPL.setdefault((m, meth), []).append((s, v))
for k in PPL:
    PPL[k].sort()

def ppl_curve(model, method):
    return PPL.get((model, method), []) if method else []

def ppl_at(curve, s):
    xs = [c[0] for c in curve]; ys = [np.log(c[1]) for c in curve]
    if not xs or s < xs[0] - 1e-9 or s > xs[-1] + 1e-9:
        return None
    return float(np.exp(np.interp(s, xs, ys)))

def s_for_budget(curve, P):
    """largest s on/between grid points with ppl(s) <= P."""
    if not curve:
        return None
    xs = [c[0] for c in curve]
    grid = np.linspace(xs[0], xs[-1], int(round((xs[-1] - xs[0]) / 0.0025)) + 1) if xs[-1] > xs[0] else np.array(xs)
    ok = [s for s in grid if ppl_at(curve, s) is not None and ppl_at(curve, s) <= P + 1e-9]
    return float(max(ok)) if ok else None

# ----------------------------------------------------------------------------- latency
def rd(p):
    p = os.path.join(ROOT, p)
    return pd.read_csv(p) if os.path.exists(p) else None

parts = [rd(f"results/{t}.csv") for t in ["FULL_wanda", "FULL_le2of4", "ISO_wanda", "ISO_le2of4", "ISO_sgpt", "ISO_sgpt_le2of4", "FULL_2of4", "ISO_sgpt_2of4"]]
H = pd.concat([d for d in parts if d is not None], ignore_index=True)
H = H[H["pass"].astype(int) == 1].copy()
H["model_tag"] = H["model"].str.split(":").str[0]
ex = H["layer"].str.extract(r"^(layer\d\d)_(.+?)_((?:wanda|sgpt).*)$")
H["block"], H["ltype"], H["method"] = ex[0], ex[1], ex[2]
H = H[H["method"].notna()].copy()
H["sp"] = H["sparsity_actual"].round(2)

B = rd("baselines/results/baselines_real.csv")
if B is not None:
    B = B[~B["notes"].astype(str).str.contains("INCORRECT|WRONG", regex=True)].copy()
    B["block"] = B["layer"].str.extract(r"^(layer\d\d)_")[0]
    B["ltype"] = B["layer"].str.extract(r"^layer\d\d_(.+)$")[0]
    B["sp"] = (B["sparsity"].astype(float) / 100).round(2)

def per_token(df, model):
    spec = MODELS[model]
    tot = 0.0
    for lt in spec["layers"]:
        d = df[df["ltype"] == lt]
        if len(d) == 0:
            return None
        tot += float(d.groupby("block")["us_median"].min().median())
    return spec["blocks"] * tot

def T_harness(model, kernels, method, sp, N):
    d = H[(H["model_tag"] == model) & (H["kernel"].isin(kernels)) & (H["method"] == method) & (H["sp"] == round(sp, 2)) & (H["N"].astype(int) == N)]
    return per_token(d, model)

def T_official_best(model, method, sp, N):
    if B is None:
        return None, {}
    d = B[(B["model"] == model) & (B["method"] == method) & (B["sp"] == round(sp, 2)) & (B["N"].astype(int) == N) & (B["kernel"].isin(OFFICIAL_PRIORS[N]))]
    if len(d) == 0:
        return None, {}
    best = d.loc[d.groupby(["block", "ltype"])["us_median"].idxmin()]
    return per_token(best, model), best["kernel"].map(OFFICIAL_NAMES).value_counts().to_dict()

def T_cusparselt(model, method, N):
    T = T_harness(model, ["cusparselt_24"], method, 0.5, N)   # harness plugin first (cuSPARSELt 0.8.0, N padded to a multiple of 8)
    if T is not None:
        return T
    if B is None:
        return None
    for k in ["cusparselt_24_best", "cusparselt_24"]:
        d = B[(B["model"] == model) & (B["method"] == method) & (B["kernel"] == k) & (B["N"].astype(int) == N)]
        if len(d):
            return per_token(d, model)
    return None

def T_cublas(model, N):
    return T_harness(model, ["cublas_dense"], "wanda", 0.5, N)

def T_at(lat_pts, s):
    xs = [p[0] for p in lat_pts]; ys = [p[1] for p in lat_pts]
    if not xs or s < xs[0] - 1e-9 or s > xs[-1] + 1e-9:
        return None
    return float(np.interp(s, xs, ys))

SPS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]

def family(model, kf, pruner, N):
    """-> dict(ppl=[(s,ppl)], lat=[(s,T)], note=str) or None if the pruner has no data for this family."""
    P = PRUNERS[pruner]
    if kf == "dense":
        T = T_cublas(model, N); c = ppl_curve(model, "dense")
        return dict(ppl=[(0.0, c[0][1])] if c else [], lat=[(0.0, T)] if T else [], note="") if pruner == "wanda" else None
    if kf == "cusparselt":
        c = ppl_curve(model, P["m24"]); T = T_cusparselt(model, P["m24"], N)
        return dict(ppl=[(0.5, c[0][1])] if c else [], lat=[(0.5, T)] if T else [], note="") if c else None
    if kf in UNCONSTRAINED:
        c = ppl_curve(model, P["unc"])
        if not c:
            return None
        if kf == "k1":
            lat = [(s, T_harness(model, ["k1_rowgather", "k1_rowgather_xsmem"], P["unc"], s, N)) for s in SPS]; note = ""
        elif kf == "bitmap":
            lat = [(s, T_harness(model, ["flashllm_bitmap"], P["unc"], s, N)) for s in SPS]; note = ""
        else:
            lat, wins = [], {}
            for s in SPS:
                T, w = T_official_best(model, P["unc"], s, N)
                lat.append((s, T))
                for k, v in w.items(): wins[k] = wins.get(k, 0) + v
            note = "official winners (" + pruner + "): " + ", ".join(f"{k} {v}" for k, v in sorted(wins.items(), key=lambda x: -x[1]))
        return dict(ppl=c, lat=[(s, t) for s, t in lat if t], note=note)
    if kf in ("k2", "k2perm"):
        meth = P["con"] if kf == "k2" else P["perm"]
        c = ppl_curve(model, meth)
        if not c:
            return None
        lat = [(s, T_harness(model, ["k2_comp24"], P["con"], s, N)) for s in SPS if s >= 0.5]
        return dict(ppl=c, lat=[(s, t) for s, t in lat if t],
                    note="" if kf == "k2" else "K2 (perm): latency of K2 on the unpermuted le2of4 mask of the same sparsity; the x gather is not timed")
    if kf == "k2w4":
        c = ppl_curve(model, P["w4"])
        if not c:
            return None
        lat = [(s, T_harness(model, ["k2_comp24_w4"], P["con"], s, N)) for s in SPS if s >= 0.5]
        return dict(ppl=c, lat=[(s, t) for s, t in lat if t], note="K2-w4 is charged with the sparse+int4 perplexity; no int4 prior kernel was measured")
    raise ValueError(kf)

def operating_point(f, P_budget):
    if f is None or not f["ppl"] or not f["lat"]:
        return None
    if len(f["ppl"]) == 1:            # dense / cusparselt: a single point
        s = f["ppl"][0][0]
        return (s, f["lat"][0][1]) if f["ppl"][0][1] <= P_budget + 1e-9 and f["lat"][0][0] == s else None
    s = s_for_budget(f["ppl"], P_budget)
    T = T_at(f["lat"], s) if s is not None else None
    return (s, T) if T is not None else None

# ----------------------------------------------------------------------------- report
A("# Accuracy-matched (iso-perplexity) comparison (auto-generated by results/iso_ppl.py)")
A("")
A("Every configuration is placed on the perplexity it actually reaches (weights/ppl_results.jsonl: wikitext-2 test, seqlen 2048, fp16) and on the "
  "per-token time of all pruned Linear layers of the model (num_hidden_layers x the sum over a block's layer types of the median latency over the "
  "exported blocks; us/token, L2 defeated, median of >= 20 runs). K2 is charged with the perplexity of the <= 2-of-4 mask it runs on, the "
  "unconstrained kernels with the perplexity of the unconstrained mask of the same pruner, cuSPARSELt with the 2:4 mask, dense with the dense model. "
  "Two pruners: one-shot Wanda and our SparseGPT (sgpt; weights/scripts/sparsegpt_prune.py) with the matching mask rule. Between measured sparsities "
  "log-perplexity and latency are interpolated linearly in sparsity; nothing is extrapolated. For a perplexity budget P each family runs at the "
  "largest sparsity whose perplexity is <= P, with the pruner that gives the lower time (printed in the cell). Budgets = perplexity of the best "
  "unconstrained pruner at 50/60/70%.")
A("")

speed_rows, point_rows = [], []
for model in MODELS:
    if not ppl_curve(model, "wanda"):
        continue
    dense_ppl = ppl_curve(model, "dense")[0][1] if ppl_curve(model, "dense") else float("nan")
    A(f"## {model} (dense ppl {dense_ppl:.3f})")
    A("")
    A("Perplexity grid (sparsity: ppl; values > 1000 omitted):")
    for pr in PRUNERS:
        for key in ["unc", "con", "perm", "w4", "m24"]:
            meth = PRUNERS[pr][key]
            c = ppl_curve(model, meth)
            if c:
                A(f"- {meth}: " + ", ".join(f"{s*100:g}%: {p:.2f}" for s, p in c if p < 1000))
    A("")
    # budgets: best unconstrained pruner at 50/60/70
    budgets = []
    for bs in BUDGET_SPARS:
        cands = [(ppl_at(ppl_curve(model, PRUNERS[pr]["unc"]), bs), pr) for pr in PRUNERS if ppl_curve(model, PRUNERS[pr]["unc"])]
        cands = [c for c in cands if c[0] is not None]
        if cands:
            P, pr = min(cands)
            budgets.append((bs, P, pr))
    for N in N_LIST:
        fams = {(kf, pr): family(model, kf, pr, N) for kf in KFAMS for pr in PRUNERS}
        fams = {k: v for k, v in fams.items() if v is not None and v["lat"]}
        if not any(k[0] == "k2" for k in fams):
            continue
        T_dense = T_cublas(model, N)
        A(f"### N = {N}")
        A("")
        A("Operating point per kernel family at each perplexity budget: sparsity it runs at / us per token / speedup vs dense cuBLAS / pruner. "
          "'-' = no mask of that family reaches the budget perplexity, or no latency at the required sparsity.")
        A("")
        hdr = ["family"] + [f"P = {pr} {bs*100:g}% (ppl {P:.2f})" for bs, P, pr in budgets]
        A("| " + " | ".join(hdr) + " |"); A("|---|" + "---|" * len(budgets))
        op = {}
        for kf in KFAMS:
            row = [KLABEL[kf]]
            for bs, P, _ in budgets:
                best = None
                for pr in PRUNERS:
                    f = fams.get((kf, pr))
                    o = operating_point(f, P)
                    if o and (best is None or o[1] < best[1]):
                        best = (o[0], o[1], pr)
                    if o:
                        point_rows.append(dict(model=model, N=N, budget_sparsity=bs, budget_ppl=P, family=kf, pruner=pr, sparsity=o[0], us_per_token=o[1]))
                if best:
                    op[(kf, bs)] = best
                    row.append(f"{best[0]*100:.1f}% / {best[1]:.0f} us / {T_dense / best[1]:.2f}x / {best[2]}" if T_dense else f"{best[0]*100:.1f}% / {best[1]:.0f} us / {best[2]}")
                else:
                    row.append("-")
            A("| " + " | ".join(row) + " |")
        A("")
        A("Accuracy-matched speedup = time of the row family / time of the K2 variant, both at their operating point for that budget:")
        A("")
        hdr = ["K2 variant", "vs"] + [f"P = {pr} {bs*100:g}%" for bs, P, pr in budgets]
        A("| " + " | ".join(hdr) + " |"); A("|---|---|" + "---|" * len(budgets))
        for k2f in ["k2", "k2perm", "k2w4"]:
            if not any(k[0] == k2f for k in fams):
                continue
            for other in ["dense", "cusparselt", "prior", "bitmap", "k1"]:
                row = [KLABEL[k2f], KLABEL[other]]
                for bs, P, _ in budgets:
                    a, b = op.get((k2f, bs)), op.get((other, bs))
                    if a and b:
                        row.append(f"{b[1] / a[1]:.2f}x")
                        speed_rows.append(dict(model=model, N=N, budget_sparsity=bs, budget_ppl=P, k2_family=k2f, k2_pruner=a[2], k2_sparsity=a[0],
                                               k2_us_per_token=a[1], other_family=other, other_pruner=b[2], other_sparsity=b[0], other_us_per_token=b[1],
                                               speedup=b[1] / a[1]))
                    else:
                        row.append("-")
                A("| " + " | ".join(row) + " |")
        A("")
        # best constrained vs best unconstrained
        row = []
        for bs, P, _ in budgets:
            con = [op[(k, bs)] for k in CONSTRAINED if (k, bs) in op]
            unc = [op[(k, bs)] for k in UNCONSTRAINED if (k, bs) in op]
            if con and unc:
                c, u = min(con, key=lambda x: x[1]), min(unc, key=lambda x: x[1])
                row.append(f"{u[1] / c[1]:.2f}x ({u[1]:.0f} -> {c[1]:.0f} us)")
            else:
                row.append("-")
        A("Best constrained path (K2 family, any pruner) vs best unconstrained path (K1 / bitmap / official prior, any pruner): " + " | ".join(row))
        A("")
        notes = sorted({f["note"] for f in fams.values() if f["note"]})
        if notes:
            A("Notes: " + "; ".join(notes) + ".")
            A("")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            colors = {kf: c for kf, c in zip(KFAMS, plt.rcParams["axes.prop_cycle"].by_key()["color"])}
            for (kf, pr), f in fams.items():
                pts = []
                for s, T in f["lat"]:
                    p = ppl_at(f["ppl"], s) if len(f["ppl"]) > 1 else (f["ppl"][0][1] if f["ppl"] and f["ppl"][0][0] == s else None)
                    if p is not None and p < 10 * dense_ppl:
                        pts.append((T, p, s))
                if not pts:
                    continue
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ("o-" if pr == "wanda" else "s--") if len(pts) > 1 else ("o" if pr == "wanda" else "s"),
                        color=colors[kf], label=f"{KLABEL[kf]} [{pr}]" if kf not in ("dense",) else KLABEL[kf], ms=4, lw=1.2)
                if kf in ("k1", "k2"):
                    for T, p, s in pts:
                        ax.annotate(f"{s*100:g}", (T, p), fontsize=6, xytext=(2, 2), textcoords="offset points")
            for bs, P, _ in budgets:
                ax.axhline(P, color="gray", lw=0.5, ls=":")
            ax.set_xlabel("us per token, all pruned Linear layers (L2 defeated)"); ax.set_ylabel("wikitext-2 perplexity")
            ax.set_title(f"{model}, N = {N}: perplexity vs decode time (lower-left is better)")
            ax.legend(fontsize=6.5, ncol=2); ax.grid(alpha=0.3)
            fig.tight_layout(); fig.savefig(os.path.join(FIG, f"iso_ppl_{model}_N{N}.png"), dpi=130); plt.close(fig)
            A(f"Figure: results/fig/iso_ppl_{model}_N{N}.png")
            A("")
        except Exception as e:  # noqa
            A(f"(figure skipped: {e})"); A("")

pd.DataFrame(speed_rows).to_csv(os.path.join(TAB, "iso_ppl_speedups.csv"), index=False)
pd.DataFrame(point_rows).to_csv(os.path.join(TAB, "iso_ppl_points.csv"), index=False)
if speed_rows:
    S = pd.DataFrame(speed_rows)
    A("## Headline (N = 8 unless stated)")
    A("")
    for (k2f, other), g in S.groupby(["k2_family", "other_family"], sort=False):
        for N in N_LIST:
            gN = g[g["N"] == N]
            if len(gN):
                A(f"- {KLABEL[k2f]} vs {KLABEL[other]}, N = {N}: " + "; ".join(
                    f"{r.model} @P({r.budget_sparsity*100:g}%): {r.speedup:.2f}x [{r.k2_pruner} {r.k2_sparsity*100:.1f}% vs {r.other_pruner} {r.other_sparsity*100:.1f}%]"
                    for r in gN.itertuples()))
    A("")
A("Data: results/tables/iso_ppl_speedups.csv (model x N x budget x pair), results/tables/iso_ppl_points.csv (every family x pruner operating point).")
open(os.path.join(RES, "ISO_PPL.md"), "w").write("\n".join(out) + "\n")
print("wrote results/ISO_PPL.md;", len(speed_rows), "speedup rows,", len(point_rows), "points")
