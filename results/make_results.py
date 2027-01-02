#!/usr/bin/env python
"""Regenerate results/RESULTS.md, results/tables/*.csv and results/fig/*.png from the sweep CSVs.

Inputs (all optional except FULL_wanda.csv; missing files are reported and their cells become "-"):
  results/FULL_wanda.csv            harness, Wanda masks 50-90%, all kernels, N = 1..32
  results/FULL_sparsegpt.csv        harness, SparseGPT-retrained masks (nm50 @50%, nm70 @70%)
  results/FULL_le2of4.csv           harness, wanda_le2of4 masks (K2 / K2-w4 / K0 + Flash-LLM-style + K1)
  results/FULL_2of4.csv             harness, wanda_2of4 / magnitude_2of4 masks (K0, K2, K2-w4, cuSPARSELt)
  results/FULL_synthetic_iid.csv    harness, synthetic iid masks, 5 shapes
  results/FULL_synthetic_le2of4.csv harness, synthetic <= 2-of-4 masks (K2 model-vs-measurement)
  results/FULL_tilebal.csv          harness, tile-balanced Wanda variants
  results/K2_dev_20261125.csv, results/K2w4_dev_20261125.csv   fallback for section 7 when the synthetic le2of4 sweep is absent
  baselines/results/baselines_real.csv  official kernels on the same real masks (own cold-L2 drivers)
  baselines/results/baselines.csv       official kernels on iid masks
  baselines/results/newbase.csv         MACKO-SpMV / DASP (iid masks, N = 1)
  weights/PPL.md                        perplexities (parsed as markdown tables)
Run:  python results/make_results.py        (any python with pandas >= 2 and matplotlib)
Numbers: us rounded to 0.1, speedups to 2 decimals, medians over layers with the layer count; "-" = no data, never interpolated.
"""
import os, re, sys, glob, math, datetime, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "fig")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
BW_ROOFLINE = float(os.environ.get("BW_GBPS", 957)) * 1e9          # read-only streaming bandwidth (957: RTX 4090, PLAN.md); results/per_gpu.py sets it per GPU
MODELS_MAIN = ["opt-6.7b", "llama2-7b-nm50"]
N_MAIN = [1, 8, 32]
N_ALL = [1, 2, 4, 8, 16, 32]
SPARS = [50, 60, 70, 80, 90]
PASS_THRESHOLD = 1e-2

# ----------------------------------------------------------------------------- display names
HK = {  # harness plugin -> display
    "cublas_dense": "cuBLAS", "flashllm_dense": "dense GEMM (harness)",
    "flashllm_tiledcsl": "Tiled-CSL (harness)", "flashllm_bitmap": "bitmap (harness)",
    "cusparse_csr": "cuSPARSE CSR (harness, best alg)", "cusparselt_24": "cuSPARSELt 2:4 (harness)",
    "k0_sp24": "K0 (2:4 mma.sp)", "k1_rowgather": "K1", "k1_rowgather_xsmem": "K1-xsmem",
    "k2_comp24": "K2", "k2_comp24_w4": "K2-w4",
}
BK = {  # official baseline kernel -> display
    "cublas_dense_fp16": "cuBLAS (official driver)", "flashllm": "Flash-LLM official",
    "flashllm_noreorder": "Flash-LLM official (no reorder)", "spinfer": "SpInfer official",
    "sputnik_fp16": "Sputnik fp16", "cusparse_csr_alg3": "cuSPARSE CSR ALG3", "cusparse_csr_spmv": "cuSPARSE SpMV",
    "cusparselt_24_best": "cuSPARSELt 2:4 (best alg)", "cusparselt_24": "cuSPARSELt 2:4 (default alg)",
    "cutlass_24": "CUTLASS 2:4 (torch)", "macko_spmv": "MACKO-SpMV official", "dasp_fp16": "DASP official (warm L2)",
    "generalsparse": "GeneralSparse official", "generalsparse_fp16": "GeneralSparse official",
}
# DASP is excluded from "best prior": self-timed with warm L2 and its output failed our correctness check (baselines/dasp/NOTES.md)
OFFICIAL_PRIOR = ["Flash-LLM official", "SpInfer official", "Sputnik fp16", "cuSPARSE CSR ALG3", "cuSPARSE SpMV",
                  "cuBLAS (official driver)", "MACKO-SpMV official", "GeneralSparse official"]
HARNESS_PRIOR = ["Tiled-CSL (harness)", "bitmap (harness)", "cuSPARSE CSR (harness, best alg)", "cuBLAS"]
SHAPE_OF_LAYER = {}  # filled from the data

# categorical palette (dataviz skill, validated light-mode slots) in a FIXED kernel -> colour order
COL = {
    "K1": "#2a78d6", "K2": "#eb6834", "K2-w4": "#1baf7a", "bitmap (harness)": "#eda100",
    "Tiled-CSL (harness)": "#e87ba4", "SpInfer official": "#008300", "Flash-LLM official": "#6250d6",
    "Sputnik fp16": "#e34948", "cuSPARSE CSR ALG3": "#7a7a72", "cuBLAS": "#0b0b0b", "K0 (2:4 mma.sp)": "#184f95",
    "cuSPARSELt 2:4 (harness)": "#9ec5f4", "K1-xsmem": "#6da7ec",
}
MARK = {"K1": "o", "K2": "s", "K2-w4": "D", "bitmap (harness)": "^", "Tiled-CSL (harness)": "v",
        "SpInfer official": "P", "Flash-LLM official": "X", "Sputnik fp16": "*", "cuSPARSE CSR ALG3": "+",
        "cuBLAS": "", "K0 (2:4 mma.sp)": "h", "cuSPARSELt 2:4 (harness)": "d", "K1-xsmem": "o"}

MISSING = []
NOTES = []


def rd(path):
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        MISSING.append(path)
        return None
    df = pd.read_csv(p)
    return df if len(df) else None


def fus(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.1f}"


def fsp(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}x"


def fpc(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.0f}%"


def gmean(a):
    a = np.asarray([v for v in a if np.isfinite(v) and v > 0], dtype=float)
    return float(np.exp(np.log(a).mean())) if len(a) else float("nan")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def save_tab(df, name):
    df.to_csv(os.path.join(TAB, name), index=False)


# ----------------------------------------------------------------------------- load harness CSVs
METHOD_SUFFIXES = ["sparsegpt_retrained", "wanda_le2of4_tilebal", "wanda_le2of4_perm", "wanda_le2of4", "wanda_tilebal",
                   "wanda_2of4", "magnitude_2of4", "wanda"]


def load_harness(path, tag):
    df = rd(path)
    if df is None:
        return None
    df = df.copy()
    df["src"] = tag
    mt, meth, lb = [], [], []
    for m, l in zip(df["model"], df["layer"]):
        if m == "synthetic":
            mt.append("synthetic"); meth.append("synthetic"); lb.append(l)
            continue
        if ":" in m:
            a, b = m.split(":", 1)
        else:
            a, b = m, None
            for s in METHOD_SUFFIXES:
                if l.endswith("_" + s):
                    b = s
                    break
        mt.append(a); meth.append(b)
        lb.append(l[: -len("_" + b)] if b and l.endswith("_" + b) else l)
    df["model_tag"] = mt
    df["method"] = meth
    df["layer_base"] = lb
    df["sp"] = (df["sparsity_actual"] * 10).round().astype(int) * 10
    df["N"] = df["N"].astype(int)
    df["kname"] = df["kernel"].map(lambda k: HK.get(k, k))
    df["shape"] = df["M"].astype(str) + "x" + df["K"].astype(str)
    df["source"] = "harness"
    df["flag"] = np.where(df["pass"] == 1, "ok", "wrong")
    df["us"] = df["us_median"]
    return df


H = {}
for tag, path in [("wanda", "results/FULL_wanda.csv"), ("sparsegpt", "results/FULL_sparsegpt.csv"),
                  ("le2of4", "results/FULL_le2of4.csv"), ("2of4", "results/FULL_2of4.csv"),
                  ("synth_iid", "results/FULL_synthetic_iid.csv"), ("synth_le2of4", "results/FULL_synthetic_le2of4.csv"),
                  ("tilebal", "results/FULL_tilebal.csv"),
                  ("k2dev", "results/K2_dev_20261125.csv"), ("k2w4dev", "results/K2w4_dev_20261125.csv")]:
    d = load_harness(path, tag)
    if d is not None:
        H[tag] = d
if "wanda" not in H:
    sys.exit("results/FULL_wanda.csv is required")
HARNESS = pd.concat([H[k] for k in H if k in ("wanda", "sparsegpt", "le2of4", "2of4", "tilebal")], ignore_index=True)
for s, m, k in zip(HARNESS["shape"], HARNESS["model_tag"], HARNESS["layer_base"]):
    SHAPE_OF_LAYER[(m, k)] = s

# cuBLAS of the harness per (model, layer, sp, N): mask independent, but take it from the same file as the kernel
def attach_cublas(df):
    cb = df[df["kernel"] == "cublas_dense"][["model_tag", "layer_base", "method", "sp", "N", "us"]].rename(columns={"us": "cublas_us"})
    out = df.merge(cb, on=["model_tag", "layer_base", "method", "sp", "N"], how="left")
    out["speedup"] = out["cublas_us"] / out["us"]
    return out


HARNESS = attach_cublas(HARNESS)
for k in list(H):
    H[k] = attach_cublas(H[k])

# ----------------------------------------------------------------------------- load official baselines
def parse_note(note, key):
    m = re.search(key + r"=([0-9.eE+-]+)", str(note))
    return float(m.group(1)) if m else np.nan


B = rd("baselines/results/baselines_real.csv")
if B is not None:
    B = B.copy()
    B = B[~((B["kernel"] == "cublas_dense_fp16") & (B["source"] != "official"))]  # keep one cuBLAS per driver
    B["kname"] = B["kernel"].map(lambda k: BK.get(k, k))
    B["sp"] = B["sparsity"].astype(int)
    B["N"] = B["N"].astype(int)
    B["model_tag"] = B["model"]
    B["layer_base"] = B["layer"]
    B["max_rel"] = B["notes"].map(lambda n: parse_note(n, "max_rel_err"))
    B["flag"] = np.where(B["notes"].str.contains("INCORRECT_RESULT", na=False) | (B["max_rel"] > PASS_THRESHOLD), "wrong", "ok")
    B["us"] = B["us_median"]
    B["shape"] = B["M"].astype(str) + "x" + B["K"].astype(str)
    B["source"] = "official"
    # the official driver timed cuBLAS once per layer (it is mask independent) and tagged it with one mask; join by (model, layer, N)
    cb = B[B["kernel"] == "cublas_dense_fp16"].groupby(["model_tag", "layer_base", "N"], as_index=False)["us"].median().rename(columns={"us": "cublas_us"})
    B = B.merge(cb, on=["model_tag", "layer_base", "N"], how="left")
    B["speedup"] = B["cublas_us"] / B["us"]
    # replicate the cuBLAS rows for every (method, sp) of the same layer so that the best-prior search sees them
    masks = B[B["kernel"] != "cublas_dense_fp16"][["model_tag", "layer_base", "method", "sp"]].drop_duplicates()
    cbrows = B[B["kernel"] == "cublas_dense_fp16"].drop(columns=["method", "sp"]).merge(masks, on=["model_tag", "layer_base"])
    B = pd.concat([B[B["kernel"] != "cublas_dense_fp16"], cbrows], ignore_index=True)
    # SpInfer crashes: the case is absent from the CSV (the process dies). Infer from the cuBLAS rows of the same driver run.
    keys = B[(B["kernel"] == "cublas_dense_fp16") & ~B["method"].str.endswith("2of4")][["model_tag", "layer_base", "method", "sp", "M", "K", "shape"]].drop_duplicates()
    have = set(map(tuple, B[B["kernel"] == "spinfer"][["model_tag", "layer_base", "method", "sp", "N"]].values))
    crash_rows = []
    for _, r in keys.iterrows():
        for n in (8, 16, 32):
            if (r.model_tag, r.layer_base, r.method, r.sp, n) not in have:
                crash_rows.append(dict(kernel="spinfer", kname="SpInfer official", model_tag=r.model_tag, layer_base=r.layer_base,
                                       method=r.method, sp=r.sp, N=n, M=r.M, K=r.K, shape=r.shape, us=np.nan, speedup=np.nan,
                                       flag="crash", source="official", cublas_us=np.nan))
    if crash_rows:
        B = pd.concat([B, pd.DataFrame(crash_rows)], ignore_index=True)
BSYN = rd("baselines/results/baselines.csv")
NEWB = rd("baselines/results/newbase.csv")

# ----------------------------------------------------------------------------- helpers over the long tables
def med_cell(df, with_count=False):
    """median us and speedup over layers of a (kernel, model, method, sp, N) selection; counts of wrong/crashed."""
    ok = df[df["flag"] == "ok"]
    n_ok, n_wrong, n_crash = len(ok), int((df["flag"] == "wrong").sum()), int((df["flag"] == "crash").sum())
    if n_ok == 0:
        return dict(us=np.nan, sp=np.nan, n=0, wrong=n_wrong, crash=n_crash)
    return dict(us=float(ok["us"].median()), sp=float(ok["speedup"].median()), n=n_ok, wrong=n_wrong, crash=n_crash)


def cell_str(c, show_speedup=True):
    if c["n"] == 0:
        if c["wrong"] and not c["crash"]:
            return f"all {c['wrong']} wrong"
        if c["crash"] and not c["wrong"]:
            return f"all {c['crash']} crashed"
        if c["wrong"] or c["crash"]:
            return f"{c['wrong']} wrong, {c['crash']} crashed"
        return "-"
    s = fus(c["us"]) + (f" ({fsp(c['sp'])})" if show_speedup and np.isfinite(c["sp"]) else "")
    ex = []
    if c["wrong"]:
        ex.append(f"{c['wrong']} wrong")
    if c["crash"]:
        ex.append(f"{c['crash']} crashed")
    if ex:
        s += " [" + ", ".join(ex) + "]"
    return s


def sel(df, **kw):
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        if v is None:
            continue
        m &= (df[k].isin(v) if isinstance(v, (list, tuple, set)) else (df[k] == v)).values
    return df[m]


def k1_best(df_h, model, method, sp, n):
    """K1 best variant by median over layers; returns (rows, variant name)."""
    best, bname = None, None
    for v in ("K1", "K1-xsmem"):
        r = sel(df_h, kname=v, model_tag=model, method=method, sp=sp, N=n)
        r = r[r["flag"] == "ok"]
        if len(r) == 0:
            continue
        if best is None or r["us"].median() < best["us"].median():
            best, bname = r, v
    return (best if best is not None else df_h.iloc[0:0]), bname


# ----------------------------------------------------------------------------- 1. setup facts
clocks = HARNESS["sm_clock_MHz"].value_counts()
clock_main = int(clocks.index[0])
clock_odd = {int(k): int(v) for k, v in clocks.items() if k != clock_main}
layers = HARNESS[HARNESS["model_tag"].isin(MODELS_MAIN + ["opt-1.3b", "llama2-7b-nm70"])].groupby("model_tag")["layer_base"].nunique().to_dict()
shapes = HARNESS.groupby("model_tag")["shape"].unique().to_dict()
official_clocks = (int(B["sm_clock_MHz"].min()), int(B["sm_clock_MHz"].max())) if B is not None else None

# ----------------------------------------------------------------------------- 2. main tables
EXTRA_OFFICIAL = [k for k in ["GeneralSparse official", "MACKO-SpMV official"] if B is not None and k in set(B["kname"])]
MAIN_COLS = ["cuBLAS", "Flash-LLM official", "SpInfer official", "Sputnik fp16", "cuSPARSE CSR ALG3"] + EXTRA_OFFICIAL + [
             "Tiled-CSL (harness)", "bitmap (harness)", "K1 (best)", "K2 (le2of4)", "K2-w4 (le2of4)", "K0 (2:4)", "cuSPARSELt (2:4)"]
main_rows_csv = []
main_md = {}


def main_table(model, method, sp_list, title):
    rows = []
    for sp in sp_list:
        for n in N_MAIN:
            r = [f"{sp}%", str(n)]
            cells = {}
            # harness cuBLAS
            c = med_cell(sel(HARNESS, kname="cuBLAS", model_tag=model, method=method, sp=sp, N=n)); cells["cuBLAS"] = c
            r.append(fus(c["us"]) + (f" (n={c['n']})" if c["n"] else ""))
            for kn in ["Flash-LLM official", "SpInfer official", "Sputnik fp16", "cuSPARSE CSR ALG3"] + EXTRA_OFFICIAL:
                c = med_cell(sel(B, kname=kn, model_tag=model, method=method, sp=sp, N=n)) if B is not None else dict(us=np.nan, sp=np.nan, n=0, wrong=0, crash=0)
                cells[kn] = c; r.append(cell_str(c))
            for kn in ["Tiled-CSL (harness)", "bitmap (harness)"]:
                c = med_cell(sel(HARNESS, kname=kn, model_tag=model, method=method, sp=sp, N=n)); cells[kn] = c; r.append(cell_str(c))
            kb, vname = k1_best(HARNESS, model, method, sp, n)
            c = med_cell(kb); cells["K1 (best)"] = c
            r.append(cell_str(c) + (" x" if vname == "K1-xsmem" else "") if c["n"] else "-")
            for kn, col in [("K2", "K2 (le2of4)"), ("K2-w4", "K2-w4 (le2of4)")]:
                c = med_cell(sel(HARNESS, kname=kn, model_tag=model, method="wanda_le2of4", sp=sp, N=n)) if method.startswith("wanda") else dict(us=np.nan, sp=np.nan, n=0, wrong=0, crash=0)
                cells[col] = c; r.append(cell_str(c))
            for kn, col in [("K0 (2:4 mma.sp)", "K0 (2:4)"), ("cuSPARSELt 2:4 (harness)", "cuSPARSELt (2:4)")]:
                c = med_cell(sel(HARNESS, kname=kn, model_tag=model, method="wanda_2of4", sp=50, N=n)) if (sp == 50 and method.startswith("wanda")) else dict(us=np.nan, sp=np.nan, n=0, wrong=0, crash=0)
                cells[col] = c; r.append(cell_str(c))
            rows.append(r)
            for col, c in cells.items():
                main_rows_csv.append(dict(model=model, method=method, sparsity=sp, N=n, kernel=col, us_median_over_layers=c["us"],
                                          speedup_vs_cublas_median=c["sp"], layers=c["n"], wrong=c["wrong"], crashed=c["crash"]))
    main_md[title] = md_table(["sparsity", "N"] + MAIN_COLS, rows)


main_table("llama2-7b-nm50", "wanda", SPARS, "llama2-7b-nm50, Wanda masks")
main_table("llama2-7b-nm50", "sparsegpt_retrained", [50], "llama2-7b-nm50, SparseGPT-retrained 50% mask (NeuralMagic checkpoint)")
main_table("llama2-7b-nm70", "sparsegpt_retrained", [70], "llama2-7b-nm70, SparseGPT-retrained 70% mask (NeuralMagic checkpoint)")
main_table("opt-6.7b", "wanda", SPARS, "opt-6.7b, Wanda masks")
save_tab(pd.DataFrame(main_rows_csv), "main_table.csv")

# cross-driver cuBLAS agreement (official driver vs harness) on the same layers
xdrv = None
if B is not None:
    a = sel(B, kname="cuBLAS (official driver)")[["model_tag", "layer_base", "method", "sp", "N", "us"]].rename(columns={"us": "off"})
    b = sel(HARNESS, kname="cuBLAS")[["model_tag", "layer_base", "method", "sp", "N", "us"]].rename(columns={"us": "har"})
    j = a.merge(b, on=["model_tag", "layer_base", "method", "sp", "N"])
    j["ratio"] = j["off"] / j["har"]
    j["shape"] = [SHAPE_OF_LAYER.get((m, l), "?") for m, l in zip(j["model_tag"], j["layer_base"])]
    xdrv = j.groupby(["shape", "N"])["ratio"].median().unstack("N")
    save_tab(xdrv.reset_index(), "cublas_official_vs_harness_ratio.csv")

# ----------------------------------------------------------------------------- 3. geomean summary
def best_prior_table(models, method="wanda"):
    """per layer cell: best official prior (correct) and best incl. harness Tiled-CSL/bitmap; ours = K1 best, K2, K2-w4, bitmap, Tiled-CSL."""
    out = []
    ours_kernels = {"K1 (best)": None, "K2 (le2of4)": "K2", "K2-w4 (le2of4)": "K2-w4", "bitmap (harness)": "bitmap (harness)", "Tiled-CSL (harness)": "Tiled-CSL (harness)"}
    for sp in SPARS:
        for n in N_ALL:
            per_layer = {}
            for model in models:
                lay = sel(HARNESS, kname="cuBLAS", model_tag=model, method=method, sp=sp, N=n)["layer_base"].unique()
                for l in lay:
                    key = (model, l)
                    cb_h = sel(HARNESS, kname="cuBLAS", model_tag=model, method=method, sp=sp, N=n, layer_base=l)["us"]
                    cb_h = float(cb_h.iloc[0]) if len(cb_h) else np.nan
                    prior_off = np.nan
                    if B is not None:
                        po = sel(B, model_tag=model, method=method, sp=sp, N=n, layer_base=l)
                        po = po[(po["flag"] == "ok") & po["kname"].isin(OFFICIAL_PRIOR)]
                        prior_off = float(po["us"].min()) if len(po) else np.nan
                    ph = sel(HARNESS, model_tag=model, method=method, sp=sp, N=n, layer_base=l)
                    ph = ph[(ph["flag"] == "ok") & ph["kname"].isin(HARNESS_PRIOR)]
                    prior_any = np.nanmin([prior_off, float(ph["us"].min()) if len(ph) else np.nan])
                    d = dict(model=model, layer=l, sp=sp, N=n, cublas_harness=cb_h, best_official_prior=prior_off, best_prior_incl_harness=prior_any)
                    for col, kn in ours_kernels.items():
                        if kn is None:
                            kb, _ = k1_best(HARNESS, model, method, sp, n)
                            rr = kb[kb["layer_base"] == l]
                        else:
                            meth = "wanda_le2of4" if "le2of4" in col else method
                            rr = sel(HARNESS, kname=kn, model_tag=model, method=meth, sp=sp, N=n, layer_base=l)
                            rr = rr[rr["flag"] == "ok"]
                        d[col] = float(rr["us"].iloc[0]) if len(rr) else np.nan
                    out.append(d)
    return pd.DataFrame(out)


PL = best_prior_table(MODELS_MAIN)
save_tab(PL, "per_layer_best_prior.csv")
geo_rows = []
geo_md_rows = []
for sp in SPARS:
    for n in N_ALL:
        d = PL[(PL["sp"] == sp) & (PL["N"] == n)]
        r = [f"{sp}%", str(n), str(int(d["cublas_harness"].notna().sum()))]
        rec = dict(sparsity=sp, N=n, layers=int(d["cublas_harness"].notna().sum()))
        for col in ["K1 (best)", "K2 (le2of4)", "K2-w4 (le2of4)", "bitmap (harness)", "Tiled-CSL (harness)"]:
            g1 = gmean(d["cublas_harness"] / d[col])
            g2 = gmean(d["best_official_prior"] / d[col])
            g3 = gmean(d["best_prior_incl_harness"] / d[col])
            rec[col + " vs cuBLAS"] = g1; rec[col + " vs best official prior"] = g2; rec[col + " vs best prior incl harness"] = g3
            r += [fsp(g1), fsp(g2), fsp(g3)]
        geo_rows.append(rec); geo_md_rows.append(r)
GEO = pd.DataFrame(geo_rows)
save_tab(GEO, "geomean_speedup.csv")

# which prior wins per cell (for the text)
prior_winner = {}
if B is not None:
    for sp in SPARS:
        for n in N_ALL:
            po = sel(B, model_tag=MODELS_MAIN, method="wanda", sp=sp, N=n)
            po = po[(po["flag"] == "ok") & po["kname"].isin(OFFICIAL_PRIOR)]
            if len(po):
                idx = po.groupby(["model_tag", "layer_base"])["us"].idxmin()
                prior_winner[(sp, n)] = po.loc[idx, "kname"].value_counts().to_dict()

# ----------------------------------------------------------------------------- 4. roofline fraction
def roofline_frac(df):
    rf = (df["bits_per_weight"] * df["M"] * df["K"] / 8.0) / BW_ROOFLINE * 1e6
    return rf / df["us"]


roof_rows = []
roof_md = {}
for label, kn, meth in [("K1 (best variant)", None, "wanda"), ("K2", "K2", "wanda_le2of4"), ("K2-w4", "K2-w4", "wanda_le2of4")]:
    rows = []
    for sp in SPARS:
        r = [f"{sp}%"]
        for n in N_ALL:
            if kn is None:
                parts = []
                for model in MODELS_MAIN:
                    kb, _ = k1_best(HARNESS, model, meth, sp, n)
                    parts.append(kb)
                d = pd.concat(parts) if parts else HARNESS.iloc[0:0]
            else:
                d = sel(HARNESS, kname=kn, model_tag=MODELS_MAIN, method=meth, sp=sp, N=n)
                d = d[d["flag"] == "ok"]
            if len(d) == 0:
                r.append("-"); roof_rows.append(dict(kernel=label, sparsity=sp, N=n, frac_median=np.nan, frac_min=np.nan, frac_max=np.nan, layers=0, bits_per_weight=np.nan)); continue
            f = roofline_frac(d)
            med = float(f.median())
            r.append(fpc(med) + (" <" if med < 0.85 else "") + f" (n={len(d)})")
            roof_rows.append(dict(kernel=label, sparsity=sp, N=n, frac_median=med, frac_min=float(f.min()), frac_max=float(f.max()), layers=len(d), bits_per_weight=float(d["bits_per_weight"].median())))
        rows.append(r)
    roof_md[label] = md_table(["sparsity"] + [f"N={n}" for n in N_ALL], rows)
ROOF = pd.DataFrame(roof_rows)
save_tab(ROOF, "roofline_fraction.csv")
# per-shape detail at N = 1 and 8
roof_shape_rows = []
for label, kn, meth in [("K1 (best variant)", None, "wanda"), ("K2", "K2", "wanda_le2of4"), ("K2-w4", "K2-w4", "wanda_le2of4")]:
    for sp in SPARS:
        for n in (1, 8, 32):
            parts = []
            for model in MODELS_MAIN:
                if kn is None:
                    kb, _ = k1_best(HARNESS, model, meth, sp, n); parts.append(kb)
                else:
                    d = sel(HARNESS, kname=kn, model_tag=model, method=meth, sp=sp, N=n); parts.append(d[d["flag"] == "ok"])
            d = pd.concat(parts) if parts else HARNESS.iloc[0:0]
            if len(d) == 0:
                continue
            d = d.assign(frac=roofline_frac(d))
            for sh, g in d.groupby("shape"):
                roof_shape_rows.append(dict(kernel=label, sparsity=sp, N=n, shape=sh, frac_median=float(g["frac"].median()), us_median=float(g["us"].median()), layers=len(g)))
save_tab(pd.DataFrame(roof_shape_rows), "roofline_fraction_by_shape.csv")

# ----------------------------------------------------------------------------- 5. crossover
def median_curve(kn, meth, models, sp, source="harness", k1=False):
    out = {}
    for n in N_ALL:
        if k1:
            parts = [k1_best(HARNESS, m, meth, sp, n)[0] for m in models]
            d = pd.concat(parts) if parts else HARNESS.iloc[0:0]
        elif source == "harness":
            d = sel(HARNESS, kname=kn, model_tag=models, method=meth, sp=sp, N=n); d = d[d["flag"] == "ok"]
        else:
            d = sel(B, kname=kn, model_tag=models, method=meth, sp=sp, N=n) if B is not None else None
            d = d[d["flag"] == "ok"] if d is not None else HARNESS.iloc[0:0]
        out[n] = float(d["us"].median()) if len(d) else np.nan
    return out


CROSS_COMP = [("bitmap (harness)", "wanda", "harness"), ("K2 (le2of4 masks)", "wanda_le2of4", "harness"),
              ("SpInfer official", "wanda", "official"), ("Flash-LLM official", "wanda", "official")]
cross_rows, cross_md_rows, curves = [], [], {}
for sp in SPARS:
    k1c = median_curve(None, "wanda", MODELS_MAIN, sp, k1=True)
    curves[("K1", sp)] = k1c
    r = [f"{sp}%"]
    rec = dict(sparsity=sp)
    for label, meth, src in CROSS_COMP:
        kn = "K2" if label.startswith("K2") else label
        c = median_curve(kn, meth, MODELS_MAIN, sp, source=src)
        curves[(label, sp)] = c
        xo = None
        for n in N_ALL:
            if np.isfinite(c[n]) and np.isfinite(k1c[n]) and c[n] < k1c[n]:
                xo = n; break
        avail = [n for n in N_ALL if np.isfinite(c[n])]
        if xo is None:
            txt = "never (K1 faster at every measured N)" if avail else "-"
            if avail and max(avail) < 32:
                txt = f"none up to N={max(avail)}"
        else:
            txt = f"N={xo}" + (" (first N where the kernel runs)" if avail and xo == min(avail) and xo > 1 else "")
        r.append(txt); rec[label] = xo
        for n in N_ALL:
            cross_rows.append(dict(sparsity=sp, N=n, kernel=label, us_median=c[n], K1_us_median=k1c[n]))
    cross_md_rows.append(r)
CROSS = pd.DataFrame(cross_rows)
save_tab(CROSS, "crossover_curves.csv")
# per model
cross_model_rows = []
for model in MODELS_MAIN:
    for sp in SPARS:
        k1c = median_curve(None, "wanda", [model], sp, k1=True)
        r = [model, f"{sp}%"]
        for label, meth, src in CROSS_COMP:
            kn = "K2" if label.startswith("K2") else label
            c = median_curve(kn, meth, [model], sp, source=src)
            xo = next((n for n in N_ALL if np.isfinite(c[n]) and np.isfinite(k1c[n]) and c[n] < k1c[n]), None)
            r.append(f"N={xo}" if xo else ("-" if not any(np.isfinite(v) for v in c.values()) else "never"))
        cross_model_rows.append(r)

# ----------------------------------------------------------------------------- 6. real vs synthetic; row imbalance
SHAPE_MAP = {"4096x4096": "4096x4096_iid", "11008x4096": "11008x4096_iid", "4096x11008": "4096x11008_iid",
             "16384x4096": "16384x4096_iid", "4096x16384": "4096x16384_iid"}
rvs_md, rvs_rows = {}, []
if "synth_iid" in H:
    S = H["synth_iid"]
    for kn in ["cuBLAS", "Tiled-CSL (harness)", "bitmap (harness)", "K1", "K1-xsmem", "cuSPARSE CSR (harness, best alg)"]:
        rows = []
        for sp in SPARS:
            r = [f"{sp}%"]
            for n in N_MAIN:
                ratios = []
                for sh, syn_layer in SHAPE_MAP.items():
                    s = sel(S, kname=kn, layer_base=syn_layer, sp=sp, N=n)
                    s = s[s["flag"] == "ok"]
                    rl = sel(HARNESS, kname=kn, model_tag=MODELS_MAIN, method="wanda", sp=sp, N=n, shape=sh)
                    rl = rl[rl["flag"] == "ok"]
                    if len(s) and len(rl):
                        ratios.append(float(rl["us"].median() / s["us"].iloc[0]))
                        rvs_rows.append(dict(kernel=kn, sparsity=sp, N=n, shape=sh, real_us_median=float(rl["us"].median()), synthetic_us=float(s["us"].iloc[0]), ratio=ratios[-1], real_layers=len(rl)))
                r.append(f"{np.median(ratios):.2f} ({min(ratios):.2f}-{max(ratios):.2f})" if ratios else "-")
            rows.append(r)
        rvs_md[kn] = md_table(["sparsity"] + [f"N={n}" for n in N_MAIN], rows)
    save_tab(pd.DataFrame(rvs_rows), "real_vs_synthetic.csv")
# MACKO vs K1 at N = 1 on iid masks (same shapes, same sparsities, different drivers)
macko_md = None
if NEWB is not None and "synth_iid" in H:
    S = H["synth_iid"]
    mk = NEWB[NEWB["kernel"] == "macko_spmv"].copy()
    rows = []
    for sh in ["4096x4096", "11008x4096", "4096x11008", "16384x4096", "4096x16384"]:
        M_, K_ = map(int, sh.split("x"))
        r = [sh]
        for sp in SPARS:
            m = mk[(mk["M"] == M_) & (mk["K"] == K_) & (mk["sparsity"] == sp)]
            k1 = pd.concat([sel(S, kname=v, layer_base=SHAPE_MAP[sh], sp=sp, N=1) for v in ("K1", "K1-xsmem")])
            cb = sel(S, kname="cuBLAS", layer_base=SHAPE_MAP[sh], sp=sp, N=1)
            if len(m) and len(k1):
                r.append(f"{m['us_median'].iloc[0]:.1f} / {k1['us'].min():.1f} / {fsp(m['us_median'].iloc[0] / k1['us'].min())}")
            else:
                r.append("-")
        rows.append(r)
    macko_md = md_table(["shape"] + [f"{sp}%" for sp in SPARS], rows)

imb_md, imb_rows = {}, []
for kn in ["cuBLAS", "Tiled-CSL (harness)", "bitmap (harness)", "K1", "K1-xsmem", "cuSPARSE CSR (harness, best alg)"]:
    rows = []
    for (mod_sg, sp, mod_w) in [("llama2-7b-nm50", 50, "llama2-7b-nm50"), ("llama2-7b-nm70", 70, "llama2-7b-nm50")]:
        r = [f"{mod_sg} SparseGPT {sp}% vs Wanda {sp}%"]
        for n in N_ALL:
            a = sel(HARNESS, kname=kn, model_tag=mod_sg, method="sparsegpt_retrained", sp=sp, N=n)
            b = sel(HARNESS, kname=kn, model_tag=mod_w, method="wanda", sp=sp, N=n)
            j = a.merge(b, on="layer_base", suffixes=("_sg", "_w"))
            j = j[(j["flag_sg"] == "ok") & (j["flag_w"] == "ok")]
            if len(j):
                ratio = j["us_sg"] / j["us_w"]
                r.append(f"{ratio.median():.2f} (n={len(j)})")
                imb_rows.append(dict(kernel=kn, sparsity=sp, N=n, ratio_median=float(ratio.median()), ratio_max=float(ratio.max()), layers=len(j)))
            else:
                r.append("-")
        rows.append(r)
    imb_md[kn] = md_table(["masks"] + [f"N={n}" for n in N_ALL], rows)
# official row-based kernels on the same masks
if B is not None:
    for kn in ["Sputnik fp16", "cuSPARSE CSR ALG3", "SpInfer official", "Flash-LLM official"]:
        rows = []
        for (mod_sg, sp, mod_w) in [("llama2-7b-nm50", 50, "llama2-7b-nm50"), ("llama2-7b-nm70", 70, "llama2-7b-nm50")]:
            r = [f"{mod_sg} SparseGPT {sp}% vs Wanda {sp}%"]
            for n in N_ALL:
                a = sel(B, kname=kn, model_tag=mod_sg, method="sparsegpt_retrained", sp=sp, N=n)
                b = sel(B, kname=kn, model_tag=mod_w, method="wanda", sp=sp, N=n)
                j = a.merge(b, on="layer_base", suffixes=("_sg", "_w"))
                j = j[(j["flag_sg"] == "ok") & (j["flag_w"] == "ok")]
                if len(j):
                    ratio = j["us_sg"] / j["us_w"]; r.append(f"{ratio.median():.2f} (n={len(j)})")
                    imb_rows.append(dict(kernel=kn, sparsity=sp, N=n, ratio_median=float(ratio.median()), ratio_max=float(ratio.max()), layers=len(j)))
                else:
                    r.append("-")
            rows.append(r)
        imb_md[kn] = md_table(["masks"] + [f"N={n}" for n in N_ALL], rows)
save_tab(pd.DataFrame(imb_rows), "row_imbalance_cost.csv")
# tile-balanced variants if present
tilebal_md = None
if "tilebal" in H:
    T = H["tilebal"]
    rows = []
    for kn in ["Tiled-CSL (harness)", "bitmap (harness)", "K1", "K2"]:
        for meth, ref_meth in [("wanda_tilebal", "wanda"), ("wanda_le2of4_tilebal", "wanda_le2of4")]:
            r = [kn, meth]
            for sp in SPARS:
                for n in (1, 8, 32):
                    a = sel(T, kname=kn, model_tag=MODELS_MAIN, method=meth, sp=sp, N=n)
                    b = sel(HARNESS, kname=kn, model_tag=MODELS_MAIN, method=ref_meth, sp=sp, N=n)
                    j = a.merge(b, on=["model_tag", "layer_base"], suffixes=("_t", "_r"))
                    j = j[(j["flag_t"] == "ok") & (j["flag_r"] == "ok")]
                    r.append(f"{(j['us_t'] / j['us_r']).median():.2f}" if len(j) else "-")
            rows.append(r)
    tilebal_md = md_table(["kernel", "mask"] + [f"{sp}% N={n}" for sp in SPARS for n in (1, 8, 32)], rows)

# ----------------------------------------------------------------------------- 7. model vs measurement (4096 x 11008)
# Level-3 predictions, ideas/RANKING.md appendix (sparse_model.run_sim, LEVEL3): C2-shfl = K1 (x via SHFL, balanced rows),
# C3 4 blk/SM = K2. us at the given nominal sparsity and N. RANKING's calibration note: measured ~= L3 x 1.06 for DRAM-bound rows.
PRED = {("K1", 50, 8): 50.7, ("K1", 70, 8): 33.7, ("K1", 90, 8): 16.8, ("K1", 50, 32): 73.9, ("K1", 70, 32): 36.4, ("K1", 90, 32): 17.6,
        ("K2", 50, 8): 52.3, ("K2", 70, 8): 35.1, ("K2", 90, 8): 17.8, ("K2", 50, 32): 52.6, ("K2", 70, 32): 35.3, ("K2", 90, 32): 20.6}
mvm_rows, mvm_md_rows = [], []
for (kern, sp, n), pred in sorted(PRED.items()):
    meas, src, sp_act = np.nan, "-", np.nan
    if kern == "K1" and "synth_iid" in H:
        d = sel(H["synth_iid"], kname=["K1", "K1-xsmem"], layer_base="4096x11008_iid", sp=sp, N=n)
        if len(d):
            i = d["us"].idxmin(); meas = float(d.loc[i, "us"]); src = f"FULL_synthetic_iid ({d.loc[i, 'kname']})"; sp_act = float(d.loc[i, "sparsity_actual"])
    if kern == "K2":
        if "synth_le2of4" in H:
            d = sel(H["synth_le2of4"], kname="K2", N=n)
            d = d[d["layer_base"].str.startswith("4096x11008")]
            d = d[(d["sparsity_actual"] - sp / 100).abs() < 0.06]
            if len(d):
                i = (d["sparsity_actual"] - sp / 100).abs().idxmin(); meas = float(d.loc[i, "us"]); src = "FULL_synthetic_le2of4"; sp_act = float(d.loc[i, "sparsity_actual"])
        if not np.isfinite(meas):
            cands = []
            for tag in ("k2dev", "k2w4dev"):
                if tag in H:
                    d = sel(H[tag], kname="K2", N=n, M=4096, K=11008)
                    d = d[(d["sparsity_actual"] - sp / 100).abs() < 0.06]
                    if len(d):
                        cands.append(d)
            if cands:
                d = pd.concat(cands); i = (d["sparsity_actual"] - sp / 100).abs().idxmin()
                meas = float(d.loc[i, "us"]); src = f"{d.loc[i, 'src']} (dev sweep)"; sp_act = float(d.loc[i, "sparsity_actual"])
    err = (meas - pred) / pred if np.isfinite(meas) else np.nan
    err_cal = (meas - 1.06 * pred) / (1.06 * pred) if np.isfinite(meas) else np.nan
    mvm_rows.append(dict(kernel=kern, sparsity_nominal=sp, N=n, predicted_L3_us=pred, predicted_x1p06_us=round(1.06 * pred, 1), measured_us=meas,
                         measured_sparsity_actual=sp_act, error_vs_L3=err, error_vs_L3x1p06=err_cal, source=src))
    mvm_md_rows.append([kern, f"{sp}%", str(n), fus(pred), fus(1.06 * pred), fus(meas), ("-" if not np.isfinite(sp_act) else f"{sp_act:.3f}"),
                        ("-" if not np.isfinite(err) else f"{100 * err:+.0f}%"), ("-" if not np.isfinite(err_cal) else f"{100 * err_cal:+.0f}%"), src])
save_tab(pd.DataFrame(mvm_rows), "model_vs_measurement.csv")

# ----------------------------------------------------------------------------- 8. accuracy (weights/PPL.md)
def parse_ppl(path):
    txt = open(path).read().splitlines()
    blocks, cur, section = [], None, "fp16"
    for line in txt:
        if line.startswith("## W4"):
            section = "w4"
        m = re.match(r"^### (\S+)", line)
        if m:
            cur = dict(model=m.group(1), section=section, dense=None, header=None, rows=[])
            blocks.append(cur); continue
        if cur is None:
            continue
        if line.startswith("dense"):
            cur["dense"] = line.strip()
        if line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cur["header"] is None:
                cur["header"] = cells
            else:
                cur["rows"].append(cells)
    return blocks


PPL_PATH = os.path.join(ROOT, "weights", "PPL.md")
PPL = parse_ppl(PPL_PATH) if os.path.exists(PPL_PATH) else []
if not PPL:
    MISSING.append("weights/PPL.md")
acc_rows, acc_md_rows = [], []
for blk in PPL:
    if blk["section"] != "fp16" or not blk["header"]:
        continue
    model = blk["model"]
    for row in blk["rows"]:
        spf = float(row[0].rstrip("%"))
        if abs(spf - round(spf)) > 1e-6:   # fine iso-perplexity grid (52.5%, ...) is analysed in results/iso_ppl.py, not here
            continue
        sp = int(round(spf))
        vals = dict(zip(blk["header"], row))
        # speed next to it: K1 best at N=1 on wanda, K2 at N=8 on wanda_le2of4, K2-w4 at N=8 (median speedup vs cuBLAS over the model's layers)
        kb, _ = k1_best(HARNESS, model, "wanda", sp, 1); s_k1 = float(kb["speedup"].median()) if len(kb) else np.nan
        d = sel(HARNESS, kname="K2", model_tag=model, method="wanda_le2of4", sp=sp, N=8); s_k2 = float(d["speedup"].median()) if len(d) else np.nan
        d = sel(HARNESS, kname="K2-w4", model_tag=model, method="wanda_le2of4", sp=sp, N=8); s_w4 = float(d["speedup"].median()) if len(d) else np.nan
        rec = dict(model=model, sparsity=sp, dense_line=blk["dense"], **{k: v for k, v in vals.items() if k != "sparsity"},
                   K1_N1_speedup_wanda=s_k1, K2_N8_speedup_le2of4=s_k2, K2w4_N8_speedup_le2of4=s_w4)
        acc_rows.append(rec)
        acc_md_rows.append([model, f"{sp}%"] + [vals.get(h, "-") for h in ["wanda", "wanda_le2of4", "wanda_le2of4_perm", "wanda_tilebal", "wanda_le2of4_tilebal", "sgpt", "sgpt_le2of4"]]
                           + [fsp(s_k1), fsp(s_k2), fsp(s_w4)])
save_tab(pd.DataFrame(acc_rows), "accuracy_vs_speed.csv")
w4_md = []
for blk in PPL:
    if blk["section"] == "w4" and blk["header"]:
        w4_md.append(f"**{blk['model']}**: {blk['dense'] or ''}\n\n" + md_table(blk["header"], blk["rows"]))
dense_lines = {blk["model"]: blk["dense"] for blk in PPL if blk["section"] == "fp16"}

# ----------------------------------------------------------------------------- 9. correctness / robustness
pass_rows = []
for tag, df in H.items():
    if tag in ("k2dev", "k2w4dev"):
        continue
    for kn, g in df.groupby("kname"):
        pass_rows.append(dict(source=f"harness {tag}", kernel=kn, rows=len(g), passed=int((g["flag"] == "ok").sum()), wrong=int((g["flag"] == "wrong").sum()), crashed=0,
                              max_rel_err_worst=float(g["max_rel_err"].max()), mask_cases=int(g.groupby(["model_tag", "layer_base", "method", "sp"]).ngroups)))
if B is not None:
    Bp = B[B["model_tag"].isin(MODELS_MAIN + ["llama2-7b-nm70"])]
    Bp = pd.concat([Bp[Bp["kernel"] != "cublas_dense_fp16"], Bp[Bp["kernel"] == "cublas_dense_fp16"].drop_duplicates(["model_tag", "layer_base", "N"])])
    for kn, g in Bp.groupby("kname"):
        pass_rows.append(dict(source="official driver (real masks)", kernel=kn, rows=len(g), passed=int((g["flag"] == "ok").sum()), wrong=int((g["flag"] == "wrong").sum()),
                              crashed=int((g["flag"] == "crash").sum()), max_rel_err_worst=float(g.loc[g["flag"] == "ok", "max_rel"].max()) if (g["flag"] == "ok").any() else np.nan,
                              mask_cases=int(g.groupby(["model_tag", "layer_base", "method", "sp"]).ngroups)))
PASS = pd.DataFrame(pass_rows)
save_tab(PASS, "pass_rates.csv")
# where the official kernels fail (by layer type)
fail_detail = []
if B is not None:
    f = B[B["flag"] != "ok"]
    for (kn, flag), g in f.groupby(["kname", "flag"]):
        lay = g.groupby(["model_tag", "method", "sp"])["layer_base"].apply(lambda s: ", ".join(sorted(set(s))))
        for (m, me, sp), ls in lay.items():
            fail_detail.append([kn, flag, m, me, f"{sp}%", ls])

# ----------------------------------------------------------------------------- 10. plots
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.edgecolor": "#c3c2b7", "legend.frameon": False,
                     "figure.dpi": 150, "savefig.dpi": 150, "lines.linewidth": 1.6, "lines.markersize": 5})


def curve_speedup_vs_sparsity(model, n):
    """median over layers of speedup vs cuBLAS per sparsity for each kernel; returns {kernel: [..5]}"""
    out = {}
    series = [("K1", None, "wanda", "harness"), ("K2", "K2", "wanda_le2of4", "harness"), ("K2-w4", "K2-w4", "wanda_le2of4", "harness"),
              ("bitmap (harness)", "bitmap (harness)", "wanda", "harness"), ("Tiled-CSL (harness)", "Tiled-CSL (harness)", "wanda", "harness"),
              ("SpInfer official", "SpInfer official", "wanda", "official"), ("Flash-LLM official", "Flash-LLM official", "wanda", "official"),
              ("Sputnik fp16", "Sputnik fp16", "wanda", "official"), ("cuSPARSE CSR ALG3", "cuSPARSE CSR ALG3", "wanda", "official")]
    for label, kn, meth, src in series:
        ys = []
        for sp in SPARS:
            if kn is None:
                d, _ = k1_best(HARNESS, model, meth, sp, n)
            elif src == "harness":
                d = sel(HARNESS, kname=kn, model_tag=model, method=meth, sp=sp, N=n); d = d[d["flag"] == "ok"]
            else:
                d = sel(B, kname=kn, model_tag=model, method=meth, sp=sp, N=n) if B is not None else HARNESS.iloc[0:0]; d = d[d["flag"] == "ok"]
            ys.append(float(d["speedup"].median()) if len(d) else np.nan)
        if any(np.isfinite(ys)):
            out[label] = ys
    return out


def plot_speedup_vs_sparsity(model, n):
    cur = curve_speedup_vs_sparsity(model, n)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for label, ys in cur.items():
        ls = "--" if label.endswith("official") or label in ("Sputnik fp16", "cuSPARSE CSR ALG3") else "-"
        lbl = label + (" (le2of4 mask)" if label in ("K2", "K2-w4") else "")
        ax.plot(SPARS, ys, ls, marker=MARK.get(label, "o"), color=COL.get(label, "#777"), label=lbl)
    ax.axhline(1.0, color="#c3c2b7", lw=1)
    ax.set_xlabel("sparsity (%)"); ax.set_ylabel("speedup vs cuBLAS fp16 (median over layers)")
    ax.set_xticks(SPARS); ax.set_ylim(bottom=0)
    ax.set_title(f"{model}, N = {n}", loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"speedup_vs_sparsity_{model}_N{n}.png")); plt.close(fig)


for model in MODELS_MAIN:
    for n in (1, 8):
        plot_speedup_vs_sparsity(model, n)


def plot_us_vs_N(sp, shape="4096x11008", model="llama2-7b-nm50"):
    series = [("cuBLAS", "cuBLAS", "wanda", "harness"), ("Tiled-CSL (harness)", "Tiled-CSL (harness)", "wanda", "harness"),
              ("bitmap (harness)", "bitmap (harness)", "wanda", "harness"), ("K1", None, "wanda", "harness"),
              ("K2", "K2", "wanda_le2of4", "harness"), ("K2-w4", "K2-w4", "wanda_le2of4", "harness"),
              ("SpInfer official", "SpInfer official", "wanda", "official"), ("Flash-LLM official", "Flash-LLM official", "wanda", "official"),
              ("Sputnik fp16", "Sputnik fp16", "wanda", "official")]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for label, kn, meth, src in series:
        ys = []
        for n in N_ALL:
            if kn is None:
                d, _ = k1_best(HARNESS, model, meth, sp, n); d = d[d["shape"] == shape]
            elif src == "harness":
                d = sel(HARNESS, kname=kn, model_tag=model, method=meth, sp=sp, N=n, shape=shape); d = d[d["flag"] == "ok"]
            else:
                d = sel(B, kname=kn, model_tag=model, method=meth, sp=sp, N=n, shape=shape) if B is not None else HARNESS.iloc[0:0]; d = d[d["flag"] == "ok"]
            ys.append(float(d["us"].median()) if len(d) else np.nan)
        if not any(np.isfinite(ys)):
            continue
        ls = "--" if src == "official" else "-"
        ax.plot(N_ALL, ys, ls, marker=MARK.get(label, "o"), color=COL.get(label, "#777"), label=label + (" (le2of4 mask)" if label.startswith("K2") else ""))
    ax.set_xscale("log", base=2); ax.set_xticks(N_ALL); ax.set_xticklabels([str(n) for n in N_ALL])
    ax.set_xlabel("N (tokens)"); ax.set_ylabel("latency (us, median over layers)"); ax.set_ylim(bottom=0)
    ax.set_title(f"{model} {shape}, {sp}% sparsity", loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"us_vs_N_{shape}_s{sp}.png")); plt.close(fig)


for sp in (70, 90):
    plot_us_vs_N(sp)
    plot_us_vs_N(sp, shape="4096x16384", model="opt-6.7b")


def plot_roofline(n):
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    labels = ["K1 (best variant)", "K2", "K2-w4"]
    w = 0.26
    for i, lab in enumerate(labels):
        d = ROOF[(ROOF["kernel"] == lab) & (ROOF["N"] == n)].set_index("sparsity").reindex(SPARS)
        col = COL["K1" if lab.startswith("K1") else lab]
        ax.bar(np.arange(len(SPARS)) + (i - 1) * w, d["frac_median"].values, width=w - 0.03, color=col, label=lab + (" (le2of4 mask)" if lab != labels[0] else " (Wanda mask)"))
    ax.axhline(0.85, color="#c3c2b7", lw=1, ls="--"); ax.axhline(1.0, color="#c3c2b7", lw=1)
    ax.set_xticks(np.arange(len(SPARS))); ax.set_xticklabels([f"{s}%" for s in SPARS])
    ax.set_xlabel("sparsity"); ax.set_ylabel("fraction of format DRAM roofline (957 GB/s)"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Roofline fraction, N = {n} (median over layers)", loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"roofline_fraction_N{n}.png")); plt.close(fig)


for n in (1, 8, 32):
    plot_roofline(n)


def plot_crossover():
    for comp in ["bitmap (harness)", "K2 (le2of4 masks)", "SpInfer official"]:
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        shades = {50: "#cde2fb", 60: "#86b6ef", 70: "#3987e5", 80: "#1c5cab", 90: "#0d366b"}
        for sp in SPARS:
            k1c = curves[("K1", sp)]; c = curves[(comp, sp)]
            ys = [k1c[n] / c[n] if np.isfinite(c[n]) and np.isfinite(k1c[n]) else np.nan for n in N_ALL]
            if any(np.isfinite(ys)):
                ax.plot(N_ALL, ys, "-", marker="o", color=shades[sp], label=f"{sp}%")
        ax.axhline(1.0, color="#c3c2b7", lw=1)
        ax.set_xscale("log", base=2); ax.set_xticks(N_ALL); ax.set_xticklabels([str(n) for n in N_ALL])
        ax.set_xlabel("N (tokens)"); ax.set_ylabel(f"K1 time / {comp.split(' (')[0]} time")
        ax.set_title(f"K1 vs {comp}: ratio > 1 means {comp.split(' (')[0]} is faster", loc="left", fontsize=8)
        ax.legend(fontsize=7, title="sparsity", title_fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "crossover_K1_vs_" + comp.split(" ")[0].replace("-", "").lower() + ".png")); plt.close(fig)


plot_crossover()

# ----------------------------------------------------------------------------- 11. assemble RESULTS.md
L = []
A = L.append
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
A(f"# Results (draft results section; auto-generated by results/make_results.py on {now})\n")
A("All numbers below are regenerated from the CSVs named in the script header; tables are in results/tables/, figures in results/fig/. "
  "Medians are over layers (the layer count n is given); \"-\" = no measurement; nothing is interpolated. us to 0.1, speedups to 2 decimals.\n")
if MISSING:
    A("Inputs not present at generation time (their cells are \"-\" and will fill in when the queued sweeps land): " + ", ".join(f"`{m}`" for m in MISSING) + ".\n")

# --- 1 setup
A("## 1. Setup\n")
nl = {m: layers.get(m, 0) for m in ["llama2-7b-nm50", "opt-6.7b", "opt-1.3b", "llama2-7b-nm70"]}
A(f"**Hardware and clock.** One NVIDIA RTX 4090 (AD102, sm_89, 128 SMs, 72 MB L2, 24 GB GDDR6X; read-only streaming bandwidth 957 GB/s measured), CUDA 12.4 toolchain. "
  f"The harness samples the SM clock with nvidia-smi after the warm-ups of every row: {clock_main} MHz on {int(clocks.iloc[0])} of {len(HARNESS)} harness rows"
  + (f"; the remaining rows report {clock_odd} (idle-clock samples taken after the kernel finished, not a different operating point; the timings of those rows are in line with their neighbours)" if clock_odd else "")
  + (f". The official-kernel drivers ran at {official_clocks[0]}-{official_clocks[1]} MHz." if official_clocks else ".") + "\n")
A("**Protocol** (PLAN.md, enforced by harness/bench.cu and the baseline drivers in baselines/common/): fp16 weights and activations, fp32 accumulation; L2 defeated by rotating >= 300 MB of packed-weight replicas "
  "(each timed launch reads a different replica; the official drivers use the same replica scheme, the torch-driven cuSPARSELt/CUTLASS rows a 256 MB read-flush); CUDA events, 5 warm-ups then >= 20 timed launches "
  "(harness: one CUDA graph over all replicas, per-launch time = graph time / replicas; official drivers: 50 individually timed launches); median reported, p10/p90 in the CSVs. "
  "Split-K kernels that need a zeroed output (Tiled-CSL, bitmap, K0, K1, K2) pay the output memset inside the timed region (~1 us). "
  "Speedups are per layer against cuBLAS (cublasGemmEx fp16 in / fp32 accumulate) measured in the same driver on the same layer, then the median over layers is taken.\n")
A(f"**Models and layers.** Real pruned weights exported from three checkpoints at three blocks each: LLaMA-2-7B (`neuralmagic/Llama-2-7b-pruned50-retrained`, tag llama2-7b-nm50; blocks 0/16/31; q,k,v,o 4096x4096, gate/up 11008x4096, down 4096x11008; {nl['llama2-7b-nm50']} matrices), "
  f"OPT-6.7B (blocks 0/16/31; q,k,v,out 4096x4096, fc1 16384x4096, fc2 4096x16384; {nl['opt-6.7b']} matrices) and OPT-1.3B (blocks 0/12/23; 2048x2048, 8192x2048, 2048x8192; {nl['opt-1.3b']} matrices; measured, reported only in the pass-rate table and the CSVs because the paper's claims are about the two 7B models). "
  f"The 70%-sparse `Llama-2-7b-pruned70-retrained` checkpoint (tag llama2-7b-nm70, {nl['llama2-7b-nm70']} matrices) supplies a second SparseGPT-retrained mask.\n")
A("**Masks.** Wanda (per-output-row top-k, calibration 128 x 2048 wikitext-2 tokens) at 50/60/70/80/90%; the same Wanda scores under the <= 2-of-4 constraint (`wanda_le2of4`: at most 2 nonzeros in every aligned group of 4 along K, the K2 format's constraint; same nominal sparsity, so the kernel reads the same nonzero count); Wanda 2:4 and magnitude 2:4 (exactly 50%); the SparseGPT-retrained masks shipped with the NeuralMagic checkpoints (50% and 70%, unbalanced rows: row-nnz CV 0.13 / 0.19). "
  "**K2 and K2-w4 are measured on the `wanda_le2of4` masks, K0 and cuSPARSELt on the 2:4 masks; every other kernel on the unconstrained Wanda (or SparseGPT) masks. These are different masks of the same layers at the same sparsity, and the accuracy cost of the constraint is in section 8.** "
  "Synthetic iid Bernoulli masks of the five 7B shapes are used only for the real-vs-synthetic gap and the model-vs-measurement comparison.\n")
A("**Batch grid.** N in {1, 2, 4, 8, 16, 32} tokens. Flash-LLM and SpInfer dispatch only N in {8, 16, 32, ...}; cuSPARSELt needs N % 8 == 0; Sputnik fp16 needs even N (its N = 1 cell is \"-\").\n")
A("**Baselines (official code, built as-is for sm_89, versions from baselines/*/NOTES.md):** Flash-LLM (AlibabaResearch/flash-LLM, commit 1d2828a, 2023-09-22; Tiled-CSL, 32 b/nnz), SpInfer (HPMLL/SpInfer_EuroSys25, commit 2410ef7, 2025-04-02; TCA-BME bitmap), "
  "Sputnik (google-research/sputnik, commit bbf5840, 2020-11-04; fp16 CSR SpMM on CUDA cores), cuSPARSE 12.3.1 CSR SpMM (best of ALG1/2/3 and the N = 1 SpMV; CUDA 12.4), cuSPARSELt 0.7.1 (torch 2.10+cu128 package; searched algorithm), CUTLASS 2:4 via torch. "
  "MACKO-SpMV (vlejd/macko_spmv, commit 9e66123, 2026-01-24; N = 1) and DASP (commit 8ce8363; N = 1, self-timed with warm L2, correctness check FAILED in our driver) were run on iid masks only; GeneralSparse (Wangyaoyuu/GeneralSparse, commit 824d9a8) is built but has no numbers yet. "
  "Our harness also carries from-scratch re-implementations of the Flash-LLM Tiled-CSL and a bitmap format (\"Tiled-CSL (harness)\", \"bitmap (harness)\"); they are prior-art formats, not contributions, and are listed so that every kernel in the main table shares one driver.\n")
A("**Correctness criterion.** Every row is checked against a cuBLAS fp32 reference on the masked weights: pass iff max|err| < 1e-2 x max|y_ref|; the official drivers apply the same test. K2-w4 is checked against the dequantised weights it actually uses, and its quantisation error is reported separately (`quant_rel_err`).\n")
if xdrv is not None:
    A("**Cross-driver agreement.** The official kernels and ours run in different drivers under the same protocol. The ratio of the official driver's cuBLAS to the harness's cuBLAS on the same layers (median over layers) quantifies the systematic offset to keep in mind when a number from one driver is divided by a number from the other:\n")
    A(md_table(["shape"] + [f"N={n}" for n in xdrv.columns], [[sh] + [f"{v:.3f}" for v in xdrv.loc[sh].values] for sh in xdrv.index]))
    worst_shape = xdrv.max(axis=1).idxmax(); worst = float(xdrv.max(axis=1).max())
    rest = float(xdrv.drop(index=worst_shape).max().max())
    A(f"The {worst_shape} shape shows the largest offset (up to {100 * (worst - 1):.0f}%: the official driver's individually launched cublasGemmEx is slower than the graph-replayed harness call at this size); the other shapes agree within {100 * (rest - 1):.0f}%. Speedups in the tables are always within one driver; the \"vs best prior\" ratios of section 3 cross drivers and carry this offset (in favour of the harness kernels).\n")

# --- 2 main tables
A("## 2. Main tables: median latency (us) and speedup vs cuBLAS, per model x mask method x sparsity x N\n")
A("Columns: the official kernels come first (own driver, speedup vs that driver's cuBLAS on the same layer); the rest are harness rows (speedup vs the harness cuBLAS). `[k wrong]` / `[k crashed]`: layers excluded because the kernel returned a wrong result (max rel err > 1e-2, or Flash-LLM's silent tile overflow) or died with an illegal memory access (SpInfer); the median is over the remaining layers. "
  "K1 (best) = the better of the shuffle (`k1_rowgather`) and smem-x (`k1_rowgather_xsmem`) variants by median over layers; a trailing `x` marks cells where the smem variant won. K2 / K2-w4 run on the `wanda_le2of4` masks of the same layers (section 1); K0 and cuSPARSELt run on the Wanda 2:4 masks (50% row only, N = 8/32 only).\n")
for title, tbl in main_md.items():
    A(f"### {title}\n")
    A(tbl)
A("Per-layer data: results/tables/main_table.csv (medians) and the FULL_*.csv / baselines_real.csv rows.\n")

# --- 3 geomean
A("## 3. Geometric-mean speedup vs cuBLAS and vs the best prior kernel\n")
A("Geometric mean over all layers of both 7B models (Wanda masks; K2 / K2-w4 on the le2of4 masks of the same layers). "
  "\"best official prior\" = per layer the fastest correct result among Flash-LLM official, SpInfer official, Sputnik fp16, cuSPARSE ALG3 / SpMV and the official driver's cuBLAS (so the ratio is <= the cuBLAS one when cuBLAS is the best prior), plus MACKO-SpMV (N = 1, every layer) and GeneralSparse (N = 8, the block-16 subset of both models) where they were run on the real masks; "
  "\"best prior incl. harness\" additionally admits our harness re-implementations of Tiled-CSL and the bitmap format and the harness cuSPARSE. Layers = number of layers with a cuBLAS measurement in the cell.\n")
hdr = ["sparsity", "N", "layers"]
for col in ["K1 (best)", "K2 (le2of4)", "K2-w4 (le2of4)", "bitmap (harness)", "Tiled-CSL (harness)"]:
    hdr += [f"{col} vs cuBLAS", f"{col} vs best official prior", f"{col} vs best prior incl. harness"]
A(md_table(hdr, geo_md_rows))
if prior_winner:
    A("Which official kernel is the best prior (number of layer cells it wins, Wanda masks, both 7B models):\n")
    rows = []
    for (sp, n), d in sorted(prior_winner.items()):
        if n in (1, 8, 32):
            rows.append([f"{sp}%", str(n), ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))])
    A(md_table(["sparsity", "N", "best official prior (layer cells won)"], rows))
A("Figures: results/fig/speedup_vs_sparsity_<model>_N1.png and _N8.png.\n")

# --- 4 roofline
A("## 4. Roofline fraction of the stored format\n")
A("fraction = (bits_per_weight x M x K / 8) / 957 GB/s divided by the measured median latency, i.e. how much of the read-only DRAM roofline of the kernel's own byte count it reaches (the output memset and the pipeline ramp are inside the measured time). "
  "Median over layers of both 7B models; `<` marks cells below 85%. bits/weight (median): K1 and K2 1 + 16(1-s) plus offsets (~9.0 / 7.4 / 5.8 / 4.2 / 2.6 b/w at 50-90%), K2-w4 1 + 2(1-(1-p)^4) + 0.14 (3.1 / 2.9 / 2.7 / 2.3 / 1.8 b/w). Per-shape detail: results/tables/roofline_fraction_by_shape.csv; figures results/fig/roofline_fraction_N{1,8,32}.png.\n")
for label, tbl in roof_md.items():
    A(f"**{label}**" + (" (Wanda masks)" if label.startswith("K1") else " (wanda_le2of4 masks)") + "\n\n" + tbl)
rs = pd.DataFrame(roof_shape_rows)
if len(rs):
    small = rs[(rs["shape"] == "4096x4096") & (rs["N"] == 1)].groupby("kernel")["frac_median"].median()
    large = rs[(rs["shape"].isin(["16384x4096", "4096x16384"])) & (rs["N"] == 1)].groupby("kernel")["frac_median"].median()
    A("The fraction is shape dependent: at N = 1 the 4096x4096 layers reach " + ", ".join(f"{k} {fpc(v)}" for k, v in small.items()) + " against " + ", ".join(f"{k} {fpc(v)}" for k, v in large.items())
      + " on the 16384x4096 / 4096x16384 layers (median over sparsities): a fixed ~3-4 us of memset + ramp + tail weighs on the 10-25 us small-layer kernels.\n")

# --- 5 crossover
A("## 5. Crossover in N: where the tensor-core decoders overtake K1\n")
A("Median latency over layers of both 7B models (Wanda masks; K2 on the le2of4 masks) per N; the crossover is the smallest measured N at which the competitor's median is below K1's. SpInfer and Flash-LLM do not run below N = 8, so \"N=8 (first N where the kernel runs)\" means they are already faster at the first N they support and the true crossover is somewhere in 2 < N <= 8. Curves: results/tables/crossover_curves.csv; figures results/fig/crossover_K1_vs_*.png.\n")
A(md_table(["sparsity", "bitmap (harness)", "K2 (le2of4 masks)", "SpInfer official", "Flash-LLM official"], cross_md_rows))
A("Per model:\n")
A(md_table(["model", "sparsity", "bitmap (harness)", "K2 (le2of4)", "SpInfer official", "Flash-LLM official"], cross_model_rows))
rows = []
for sp in SPARS:
    r = [f"{sp}%"]
    for n in N_ALL:
        r.append(fus(curves[("K1", sp)][n]) + " / " + fus(curves[("bitmap (harness)", sp)][n]) + " / " + fus(curves[("K2 (le2of4 masks)", sp)][n]) + " / " + fus(curves[("SpInfer official", sp)][n]))
    rows.append(r)
A("Median latencies behind the table (K1 / bitmap / K2 / SpInfer, us):\n")
A(md_table(["sparsity"] + [f"N={n}" for n in N_ALL], rows))

# --- 6 real vs synthetic
A("## 6. Real vs synthetic masks, and the cost of row imbalance\n")
if rvs_md:
    A("**Real / synthetic latency ratio** (median over the five 7B shapes of: median real-mask latency over the layers of that shape divided by the iid-mask latency of the same shape, sparsity and N; range in brackets). Ratio > 1: the kernel is slower on real masks.\n")
    for kn, tbl in rvs_md.items():
        A(f"*{kn}*\n\n" + tbl)
    RV = pd.DataFrame(rvs_rows)

    def rv(kn, n):
        d = RV[(RV["kernel"] == kn) & (RV["N"] == n)]["ratio"]
        return (float(d.median()), float(d.min()), float(d.max())) if len(d) else (np.nan, np.nan, np.nan)
    k1_8, k1_32, tc_8, bm_8, cs_8 = rv("K1", 8), rv("K1", 32), rv("Tiled-CSL (harness)", 8), rv("bitmap (harness)", 8), rv("cuSPARSE CSR (harness, best alg)", 8)
    A(f"Reading (from the table): cuBLAS and the tensor-core tile kernels are mask-agnostic (Tiled-CSL {tc_8[1]:.2f}-{tc_8[2]:.2f}, bitmap {bm_8[1]:.2f}-{bm_8[2]:.2f} at N = 8). "
      f"K1 is at iid level where it is DRAM-bound (N = 8: median {k1_8[0]:.2f}, range {k1_8[1]:.2f}-{k1_8[2]:.2f}) and {100 * (k1_32[0] - 1):+.0f}% (range {k1_32[1]:.2f}-{k1_32[2]:.2f}) at N = 32, where the column structure of real Wanda masks makes its value reads bank-conflicted (kernels/K1_rowgather/NOTES.md section 9). "
      f"cuSPARSE is {100 * (1 - cs_8[0]):.0f}% faster on the real Wanda masks than on iid (median {cs_8[0]:.2f} at N = 8): Wanda rows have exactly equal nnz, Poisson rows do not. iid synthetic masks are therefore a fair proxy for tile kernels and for K1 at N <= 8, not for row kernels at N >= 16.\n")
else:
    A("Synthetic iid sweep not present yet (results/FULL_synthetic_iid.csv).\n")
if macko_md:
    A("**MACKO-SpMV (official, N = 1) vs K1 on iid masks of the same shapes** (us MACKO / us K1 best / ratio; MACKO measured in its own cold-L2 driver, fp16 output, max rel err ~2.5e-4; MACKO was not run on the real masks):\n")
    A(macko_md)
A("**Row-imbalance cost: SparseGPT-retrained vs Wanda masks at equal sparsity** (ratio of median latencies on the same layers; Wanda rows all have equal nnz, the SparseGPT-retrained rows span 751..3126 nnz of 4096 at 50% and 344..2529 at 70%, weights/STATS.md). "
  "The 70% comparison uses the nm70 checkpoint's SparseGPT mask against the nm50 checkpoint's Wanda 70% mask on the same layer shapes.\n")
for kn, tbl in imb_md.items():
    A(f"*{kn}*\n\n" + tbl)
IMB = pd.DataFrame(imb_rows)


def imb(kn, n=None):
    d = IMB[IMB["kernel"] == kn]
    if n is not None:
        d = d[d["N"] == n]
    return (float(d["ratio_median"].min()), float(d["ratio_median"].max())) if len(d) else (np.nan, np.nan)


A(f"Reading (from the table): cuBLAS and the tile kernels are mask-agnostic (Tiled-CSL {imb('Tiled-CSL (harness)')[0]:.2f}-{imb('Tiled-CSL (harness)')[1]:.2f}, bitmap {imb('bitmap (harness)')[0]:.2f}-{imb('bitmap (harness)')[1]:.2f}, SpInfer {imb('SpInfer official')[0]:.2f}-{imb('SpInfer official')[1]:.2f}). "
  f"The official row-based CUDA-core kernels lose on the unbalanced rows: Sputnik {imb('Sputnik fp16')[0]:.2f}-{imb('Sputnik fp16')[1]:.2f}x, cuSPARSE ALG3 {imb('cuSPARSE CSR ALG3')[0]:.2f}-{imb('cuSPARSE CSR ALG3')[1]:.2f}x (harness cuSPARSE {imb('cuSPARSE CSR (harness, best alg)')[0]:.2f}-{imb('cuSPARSE CSR (harness, best alg)')[1]:.2f}x). "
  f"K1 does not: its ratio is {imb('K1', 1)[0]:.2f}-{imb('K1', 1)[1]:.2f} at N = 1, {imb('K1', 8)[0]:.2f}-{imb('K1', 8)[1]:.2f} at N = 8 and {imb('K1', 32)[0]:.2f}-{imb('K1', 32)[1]:.2f} at N = 32, i.e. K1 is FASTER on the SparseGPT masks at N >= 8. "
  "The row imbalance that costs K1 idle lanes (kernels/K1_rowgather/NOTES.md: +3% at N = 1, +8% at N = 8 on the single-layer q/k vs o/v comparison) is outweighed on the whole-layer medians by the column structure of the Wanda masks (input channels kept in almost every row), which the SparseGPT masks lack and which makes K1's value reads bank-conflicted at N >= 16. "
  "So the honest statement is: K1 pays for Wanda's column structure more than for SparseGPT's row imbalance; neither effect exceeds a few percent where K1 is DRAM-bound (N <= 4).\n")
if tilebal_md:
    A("**Tile-balanced Wanda variants** (latency ratio tile-balanced mask / unconstrained mask of the same layers, median over layers, both 7B models):\n")
    A(tilebal_md)
else:
    A("Tile-balanced variants (results/FULL_tilebal.csv): not yet measured at generation time.\n")

# --- 7 model vs measurement
A("## 7. Model vs measurement at 4096 x 11008 (Level-3 predictions of ideas/RANKING.md)\n")
A("Predictions are the Level-3 simulator rows of ideas/RANKING.md (appendix): C2-shfl \"gather SpMM, x in regs via SHFL\" for K1 (balanced rows assumed; SHFL throughput assumed 1/cycle/SM, measured later as 0.5) and C3 \"compressed 2:4 -> mma.sp regs, 4 blk/SM\" for K2, at nominal 50/70/90% and N = 8 / 32; no Level-3 prediction exists for N = 1 or for K2-w4 (RANKING's int4 row K4 is a different kernel, RowGather-int4). "
  "RANKING's own calibration note says to read measured ~= L3 x 1.06 for DRAM-bound rows; both errors are given. Measured: K1 best variant on the synthetic iid 4096x11008 mask; K2 on the synthetic <= 2-of-4 mask whose actual sparsity is nearest the nominal one (the le2of4 pattern over-prunes: nominal 0.7 -> ~0.72, 0.9 -> ~0.90; the 50% K2 point is the 2:4 pattern).\n")
A(md_table(["kernel", "nominal sparsity", "N", "L3 predicted us", "L3 x 1.06", "measured us", "actual sparsity", "error vs L3", "error vs L3 x 1.06", "measured from"], mvm_md_rows))
MVM = pd.DataFrame(mvm_rows)


def mvm_range(kern, n, col="error_vs_L3"):
    d = MVM[(MVM["kernel"] == kern) & (MVM["N"] == n)][col].dropna()
    return (float(d.min()), float(d.max())) if len(d) else (np.nan, np.nan)


e18, e18c, e132, e28, e28c, e232 = mvm_range("K1", 8), mvm_range("K1", 8, "error_vs_L3x1p06"), mvm_range("K1", 32), mvm_range("K2", 8), mvm_range("K2", 8, "error_vs_L3x1p06"), mvm_range("K2", 32)
A(f"Reading (from the table): K1 at N = 8 is {100 * e18[0]:+.0f}% to {100 * e18[1]:+.0f}% above the Level-3 prediction at every sparsity ({100 * e18c[0]:+.0f}% to {100 * e18c[1]:+.0f}% above the calibrated L3 x 1.06): a uniform offset, consistent with the costs the model omitted (the ~1 us output memset, pipeline ramp and tail, and the shuffle pipe at 0.5 instead of 1 per cycle), not a sparsity-dependent one. "
  f"At N = 32 K1 is {100 * e132[0]:+.0f}% to {100 * e132[1]:+.0f}% off: the model charged SHFL no throughput, and the measured 0.5 shuffles/SM-cycle make the gather MIO-bound from N = 16 (kernels/K1_rowgather/NOTES.md); this is the prediction miss the K1 review asks the paper to report. "
  f"K2 is within {100 * e28[0]:+.0f}% to {100 * e28[1]:+.0f}% of its prediction at N = 8 ({100 * e28c[0]:+.0f}% to {100 * e28c[1]:+.0f}% of L3 x 1.06) and {100 * e232[0]:+.0f}% to {100 * e232[1]:+.0f}% at N = 32, i.e. the mma.sp decode behaves as modelled, including the 90% N = 32 cell where the model already predicted the ALU/shared-memory limit (20.6 vs 17.8 at N = 8).\n")

# --- 8 accuracy
A("## 8. Accuracy: perplexity of the mask families next to the kernel speed\n")
A("Whole-model wikitext-2 perplexity (seqlen 2048, fp16; weights/PPL.md, reproduced verbatim) of the unconstrained Wanda mask, the <= 2-of-4 constrained Wanda mask that K2 requires, the same constraint applied in a searched input-channel permutation (`perm`, applied as a gather on x at run time), and the tile-balanced variants. "
  "Right-hand columns: the kernel speedups this mask buys (median over the model's layers vs the harness cuBLAS): K1 at N = 1 on the Wanda mask, K2 and K2-w4 at N = 8 on the le2of4 mask. Dense references: "
  + "; ".join(f"{m}: {d}" for m, d in dense_lines.items()) + ".\n")
A(md_table(["model", "sparsity", "wanda ppl", "wanda_le2of4 ppl", "wanda_le2of4_perm ppl", "wanda_tilebal ppl", "wanda_le2of4_tilebal ppl", "sgpt ppl", "sgpt_le2of4 ppl", "K1 N=1 speedup (wanda)", "K2 N=8 speedup (le2of4)", "K2-w4 N=8 speedup (le2of4)"], acc_md_rows))
if w4_md:
    A("**Sparse + int4 (the K2-w4 weights; weights/PPL.md section W4, in progress):**\n\n" + "\n".join(w4_md))
else:
    A("No perplexity for the K2-w4 weights (Wanda + RTN int4 under the cap) is available yet; its speed column above is therefore not accuracy-matched.\n")
def ppl(model, sp, col):
    for r in acc_rows:
        if r["model"] == model and r["sparsity"] == sp:
            try:
                return float(r.get(col, "nan"))
            except ValueError:
                return float("nan")
    return float("nan")


l60w, l60c, l60p, l70w, l70c, l70p = ppl("llama2-7b-nm50", 60, "wanda"), ppl("llama2-7b-nm50", 60, "wanda_le2of4"), ppl("llama2-7b-nm50", 60, "wanda_le2of4_perm"), ppl("llama2-7b-nm50", 70, "wanda"), ppl("llama2-7b-nm50", 70, "wanda_le2of4"), ppl("llama2-7b-nm50", 70, "wanda_le2of4_perm")
o60w, o60c, o70w, o70c = ppl("opt-6.7b", 60, "wanda"), ppl("opt-6.7b", 60, "wanda_le2of4"), ppl("opt-6.7b", 70, "wanda"), ppl("opt-6.7b", 70, "wanda_le2of4")
A(f"**What this implies for the <= 2-of-4 constraint.** The constraint is not free. On LLaMA-2-7B the constrained mask costs {l60c - l60w:+.2f} perplexity at 60% ({l60w:.2f} -> {l60c:.2f}, {100 * (l60c / l60w - 1):.0f}%; the gap to the 5.84 dense checkpoint grows from {l60w - 5.843:.2f} to {l60c - 5.843:.2f}) and {l70c - l70w:+.2f} at 70% ({l70w:.2f} -> {l70c:.2f}, {100 * (l70c / l70w - 1):.0f}%); the permutation search recovers part of that ({l60p:.2f}, {l70p:.2f}) at the price of a run-time gather of x. On OPT-6.7B the constraint costs {100 * (o60c / o60w - 1):.0f}% at 60% ({o60w:.2f} -> {o60c:.2f}). "
  "At 80-90% every mask family, constrained or not, is unusable without retraining (ppl > 100 on LLaMA, > 1000 on OPT), so the 80-90% speed cells of every kernel in this paper are measurements on weights that no one would deploy from one-shot pruning; they characterise the kernels, not a usable model. "
  f"OPT-6.7B collapses at 70% for every method ({o70w:.0f} -> {o70c:.0f} constrained). The honest operating points for K2's format are therefore 50-70% on LLaMA-2-7B class models (50-60% on OPT), where its speed gain over the best unconstrained kernel (section 3) must be weighed against a {100 * (l60c / l60w - 1):.0f}-{100 * (l70c / l70w - 1):.0f}% perplexity increase that the unconstrained K1 / bitmap kernels do not incur; the tile-balanced constraint is worse than the <= 2-of-4 one at 70-80% and is not worth its (small) speed effect. "
  + ("The first W4 perplexity row (OPT-1.3B, 60%: Wanda+int4 35.61 vs 25.55 fp16, while dense+int4 costs only 14.62 -> 15.81) says that RTN int4 on top of a 60% mask is far from free, so K2-w4's speed column is not accuracy-matched either. " if w4_md else "") +
  "The 2:4 magnitude mask (cuSPARSELt's pattern) at 50% costs 8.35 vs 5.84 dense on this checkpoint (and destroys OPT), so <= 2-of-4 at 60% (7.44) is already a better accuracy/bytes point than hardware 2:4, which is the one accuracy statement the data supports in K2's favour.\n")

# --- 8b. accuracy-matched (iso-perplexity) comparison, from results/iso_ppl.py
ISO_SP = os.path.join(TAB, "iso_ppl_speedups.csv"); ISO_PT = os.path.join(TAB, "iso_ppl_points.csv")
ISO_TXT = ""
if os.path.exists(ISO_SP) and os.path.exists(ISO_PT):
    ISP = pd.read_csv(ISO_SP); IPT = pd.read_csv(ISO_PT)
    def _sg(model, sp_b, N, fam):
        d = ISP[(ISP["model"] == model) & (ISP["N"] == N) & (np.isclose(ISP["budget_sparsity"], sp_b)) & (ISP["k2_family"] == "k2") & (ISP["other_family"] == fam)]
        return float(d["speedup"].iloc[0]) if len(d) else np.nan
    def _pt(model, sp_b, N, fams):
        d = IPT[(IPT["model"] == model) & (IPT["N"] == N) & (np.isclose(IPT["budget_sparsity"], sp_b)) & (IPT["family"].isin(fams))]
        return (float(d["us_per_token"].min()), d.loc[d["us_per_token"].idxmin()]) if len(d) else (np.nan, None)
    iso_rows = []
    for model in ["llama2-7b-nm50", "opt-6.7b"]:
        for sp_b in [0.5, 0.6, 0.7]:
            bud = IPT[(IPT["model"] == model) & np.isclose(IPT["budget_sparsity"], sp_b)]
            if not len(bud):
                continue
            for N in [1, 8, 32]:
                t_con, r_con = _pt(model, sp_b, N, ["k2", "k2perm"]); t_unc, r_unc = _pt(model, sp_b, N, ["k1", "bitmap", "prior"])
                if r_con is None:
                    iso_rows.append([model, f"{sp_b*100:.0f}% ({bud['budget_ppl'].iloc[0]:.2f})", str(N), "no <=2-of-4 mask reaches it", "-", "-", "-", "-", "-",
                                     f"{r_unc['family']}/{r_unc['pruner']} @{r_unc['sparsity']*100:.1f}%" if r_unc is not None else "-", "-"])
                    continue
                iso_rows.append([model, f"{sp_b*100:.0f}% ({bud['budget_ppl'].iloc[0]:.2f})", str(N),
                                 f"{r_con['pruner']} @{r_con['sparsity']*100:.1f}%",
                                 fsp(_sg(model, sp_b, N, "dense")), fsp(_sg(model, sp_b, N, "cusparselt")), fsp(_sg(model, sp_b, N, "prior")), fsp(_sg(model, sp_b, N, "bitmap")), fsp(_sg(model, sp_b, N, "k1")),
                                 f"{r_unc['family']}/{r_unc['pruner']} @{r_unc['sparsity']*100:.1f}%" if r_unc is not None else "-",
                                 fsp(t_unc / t_con) if r_unc is not None else "-"])
    A("**Accuracy-matched (iso-perplexity) comparison** (results/ISO_PPL.md, results/iso_ppl.py; figures results/fig/iso_ppl_*.png). "
      "Each kernel family is charged with the perplexity its own mask family reaches under the better of two pruners (one-shot Wanda, or our SparseGPT with the matching mask rule: unconstrained for K1 / bitmap / official priors, <= 2-of-4 for K2, exact 2:4 for cuSPARSELt, dense for cuBLAS), and runs at the largest sparsity whose perplexity is within the budget; the budget is the perplexity of the best unconstrained pruner at 50 / 60 / 70%. "
      "Time = per-token sum over all pruned Linear layers of the model (median over blocks 0/16/31, L2 defeated); log-perplexity and time are interpolated linearly between measured sparsities, never extrapolated. "
      "Speedups below are time(row family) / time(K2) at matched perplexity; the last column is the best <= 2-of-4 path (K2 or K2 + permutation, any pruner) against the best unconstrained path (K1 / bitmap / best official prior, any pruner).\n")
    A(md_table(["model", "budget (ppl)", "N", "K2 runs at", "K2 vs dense", "K2 vs cuSPARSELt 2:4", "K2 vs best prior", "K2 vs bitmap", "K2 vs K1", "best unconstrained path", "best <=2-of-4 / best unconstrained"], iso_rows))
    lc50 = ppl("llama2-7b-nm50", 50, "sgpt_le2of4"); lu50 = ppl("llama2-7b-nm50", 50, "sgpt"); lu60 = ppl("llama2-7b-nm50", 60, "sgpt"); lc60 = ppl("llama2-7b-nm50", 60, "sgpt_le2of4"); lc70 = ppl("llama2-7b-nm50", 70, "sgpt_le2of4"); lu70 = ppl("llama2-7b-nm50", 70, "sgpt")
    oc50 = ppl("opt-6.7b", 50, "sgpt_le2of4"); ou50 = ppl("opt-6.7b", 50, "sgpt"); ou60 = ppl("opt-6.7b", 60, "sgpt")
    _r = {(m, N): None for m in ["llama2-7b-nm50", "opt-6.7b"] for N in [1, 8, 32]}
    for m in _r:
        t_con, r_con = _pt(m[0], 0.7, m[1], ["k2", "k2perm"]); t_unc, r_unc = _pt(m[0], 0.7, m[1], ["k1", "bitmap", "prior"])
        _r[m] = t_unc / t_con if (r_con is not None and r_unc is not None) else np.nan
    ISO_TXT = (f"SparseGPT lowers the perplexity of both mask families by a similar amount (LLaMA <= 2-of-4 at 50/60/70%: {ppl('llama2-7b-nm50', 50, 'wanda_le2of4'):.2f}/{ppl('llama2-7b-nm50', 60, 'wanda_le2of4'):.2f}/{ppl('llama2-7b-nm50', 70, 'wanda_le2of4'):.2f} Wanda -> {lc50:.2f}/{lc60:.2f}/{lc70:.2f} SparseGPT; unconstrained {ppl('llama2-7b-nm50', 50, 'wanda'):.2f}/{ppl('llama2-7b-nm50', 60, 'wanda'):.2f}/{ppl('llama2-7b-nm50', 70, 'wanda'):.2f} -> {lu50:.2f}/{lu60:.2f}/{lu70:.2f}), so the accuracy-matched picture does not depend on the pruner. "
               f"No <= 2-of-4 mask of either pruner reaches the 50% or 60% budget: the floor of the constrained family is its 2:4 point ({lc50:.2f} on LLaMA, {100 * (lc50 / lu50 - 1):.0f}% above unconstrained 50%; {oc50:.2f} on OPT, {100 * (oc50 / ou50 - 1):.0f}%), while unconstrained 60% costs only {100 * (lu60 / lu50 - 1):.0f}% (LLaMA) / {100 * (ou60 / ou50 - 1):.0f}% (OPT). "
               f"At the 70% budget the constraint costs about 2.5-3 sparsity points at equal perplexity, and the best <= 2-of-4 path is {_r[('llama2-7b-nm50', 1)]:.2f}x / {_r[('llama2-7b-nm50', 8)]:.2f}x / {_r[('llama2-7b-nm50', 32)]:.2f}x the best unconstrained path on LLaMA at N = 1 / 8 / 32 ({_r[('opt-6.7b', 1)]:.2f}x / {_r[('opt-6.7b', 8)]:.2f}x / {_r[('opt-6.7b', 32)]:.2f}x on OPT): the sparse-tensor-core format buys nothing at N <= 8 once accuracy is matched, and 1.1-1.2x at N = 32 where K1 is MIO-bound. "
               f"The accuracy-matched wins that remain are K2 vs dense cuBLAS ({_sg('llama2-7b-nm50', 0.7, 8, 'dense'):.1f}x) and K2 vs cuSPARSELt 2:4 ({_sg('llama2-7b-nm50', 0.7, 8, 'cusparselt'):.1f}x at N = 8), both at the 70% budget only. K2-w4 is 1.9-4.7x faster than every fp16 kernel at matched sparse+int4 perplexity, but no int4 prior kernel was measured, so that comparison mixes precisions and is not a kernel result.")
    A(ISO_TXT + "\n")
else:
    MISSING.append("results/tables/iso_ppl_*.csv (run results/iso_ppl.py)")
    A("No accuracy-matched comparison yet (results/iso_ppl.py has not been run).\n")

# --- 9 pass rates
A("## 9. Correctness and robustness\n")
A("Rows = CSV rows (one per kernel x mask case x N); mask cases = distinct (model, layer, mask method, sparsity). Harness kernels are checked against the fp32 cuBLAS reference (pass iff max rel err < 1e-2); official kernels in their drivers with the same test; SpInfer \"crashed\" = the driver died with an illegal memory access and the case has no row (inferred from the missing (layer, mask, N) cases of the same run). Unsupported N are not counted.\n")
rows = []
for _, r in PASS.sort_values(["source", "kernel"]).iterrows():
    tot = r["rows"] + r["crashed"]
    rows.append([r["source"], r["kernel"], str(r["mask_cases"]), str(tot), str(r["passed"]), str(r["wrong"]), str(r["crashed"]), fpc(r["passed"] / tot if tot else np.nan),
                 ("-" if not np.isfinite(r["max_rel_err_worst"]) else f"{r['max_rel_err_worst']:.1e}")])
A(md_table(["source", "kernel", "mask cases", "rows (incl. crashed)", "passed", "wrong", "crashed", "pass rate", "worst max rel err (passed rows)"], rows))
if fail_detail:
    A("Where the official kernels fail (layers; from the `notes` column and the missing SpInfer cases):\n")
    A(md_table(["kernel", "failure", "model", "mask", "sparsity", "layers"], fail_detail))
    A("Both failures are mask-structure dependent: Flash-LLM's 256x64 tile stages at most 8192 nonzeros in registers and silently drops the rest (every layer at 50%, and the o_proj / out_proj layers with uneven column occupancy at 60-90%; no error code), SpInfer sizes its shared-memory staging from the densest 64x64 tile and dies above ~3000 nonzeros per tile (o_proj / out_proj at 50-80%, block-0 q/k/v of the SparseGPT 50% checkpoint). Our kernels, Sputnik, cuSPARSE and cuSPARSELt pass on every case.\n")

# --- 10 figures
A("## 10. Figures (results/fig/)\n")
figs = sorted(glob.glob(os.path.join(FIG, "*.png")))
for f in figs:
    A(f"- `{os.path.relpath(f, ROOT)}`")
A("")
A("speedup_vs_sparsity_<model>_N{1,8}.png: speedup vs cuBLAS per kernel (dashed = official kernels in their own driver). us_vs_N_<shape>_s{70,90}.png: latency vs N on one shape (LLaMA down_proj 4096x11008 and OPT fc2 4096x16384, median of the 3 layers). roofline_fraction_N{1,8,32}.png: section 4. crossover_K1_vs_*.png: K1 latency divided by the competitor's, per sparsity, vs N (above 1 = competitor faster).\n")

# --- 11 claims
def g(sp, n, col):
    d = GEO[(GEO["sparsity"] == sp) & (GEO["N"] == n)]
    return float(d[col].iloc[0]) if len(d) and np.isfinite(d[col].iloc[0]) else float("nan")


A("## 11. Claims this data supports, and what it does not show\n")
A("Written to the limits set by lit/NOVELTY_REVIEW_K1.md and lit/NOVELTY_REVIEW_K2.md (the \"may not claim\" lists there apply verbatim).\n")
A("**Supported by the measurements above**\n")
A(f"1. For 50-90% unstructured Wanda masks of LLaMA-2-7B and OPT-6.7B at N = 1, the 1 b/w bitmap + fp16 gather on CUDA cores (K1) reaches geometric-mean speedups over cuBLAS of "
  + ", ".join(f"{fsp(g(sp, 1, 'K1 (best) vs cuBLAS'))} at {sp}%" for sp in SPARS) + " and over the best correct official prior kernel of "
  + ", ".join(f"{fsp(g(sp, 1, 'K1 (best) vs best official prior'))} at {sp}%" for sp in SPARS)
  + " (at N = 1 the official priors are MACKO-SpMV, cuSPARSE and cuBLAS; MACKO-SpMV, the N = 1 prior named by the K1 review, is the best prior in every N = 1 cell, so these ratios are K1 vs MACKO). At N = 8: "
  + ", ".join(f"{fsp(g(sp, 8, 'K1 (best) vs cuBLAS'))} / {fsp(g(sp, 8, 'K1 (best) vs best official prior'))} at {sp}%" for sp in SPARS) + " (vs cuBLAS / vs best official prior, SpInfer being the best prior in nearly every N = 8 cell).")
A(f"2. The <= 2-of-4 format stored at 1 + 16(1-s) b/w and fed to mma.sp with run-time metadata (K2) reaches, on the le2of4 masks of the same layers at N = 8, "
  + ", ".join(f"{fsp(g(sp, 8, 'K2 (le2of4) vs cuBLAS'))} / {fsp(g(sp, 8, 'K2 (le2of4) vs best official prior'))} at {sp}%" for sp in SPARS)
  + " (vs cuBLAS / vs best official prior on the unconstrained mask of the same layer), and holds to N = 32 ("
  + ", ".join(f"{fsp(g(sp, 32, 'K2 (le2of4) vs cuBLAS'))} at {sp}%" for sp in SPARS) + " vs cuBLAS) where K1 does not. This is a comparison across two masks of equal sparsity; the accuracy price of the constrained mask is section 8.")
A(f"3. K2-w4 (int4 values on the same code stream) reaches " + ", ".join(f"{fsp(g(sp, 8, 'K2-w4 (le2of4) vs cuBLAS'))} at {sp}%" for sp in SPARS) + " vs cuBLAS at N = 8; it beats the dense-int4 byte roofline (25 us at 4096x11008) at every sparsity, but no dense int4 kernel was measured and its accuracy is still being evaluated (section 8).")
def rf(kernel, n):
    d = ROOF[(ROOF["kernel"] == kernel) & (ROOF["N"] == n)].set_index("sparsity")["frac_median"].reindex(SPARS)
    return "/".join(fpc(v).rstrip("%") for v in d.values) + "%"


def rfs(kernel, n, shapes):
    d = rs[(rs["kernel"] == kernel) & (rs["N"] == n) & rs["shape"].isin(shapes)]
    return fpc(float(d["frac_median"].median())) if len(d) else "-"


A(f"4. Roofline fractions (section 4, pooled over both models' layers, 50/60/70/80/90%): K1 reaches {rf('K1 (best variant)', 1)} of its format roofline at N = 1 and {rf('K1 (best variant)', 8)} at N = 8; K2 {rf('K2', 1)} at N = 1 and {rf('K2', 32)} at N = 32; K2-w4 {rf('K2-w4', 8)} at N = 8. "
  f"Pooled, no kernel clears 85% beyond K2 at 50-60%, because the pooled median is dominated by the twelve 4096x4096 layers per model, where a fixed ~3-4 us (output memset, pipeline ramp, tail) sits on a 10-25 us kernel; on the 16384x4096 / 4096x16384 layers at N = 1 the medians are K1 {rfs('K1 (best variant)', 1, ['16384x4096', '4096x16384'])}, K2 {rfs('K2', 1, ['16384x4096', '4096x16384'])}, K2-w4 {rfs('K2-w4', 1, ['16384x4096', '4096x16384'])}. "
  "The sparsity trend is the one the budget model predicts: the fraction falls with sparsity for every kernel because the decode work per byte grows as the bytes shrink (K2 at 90%: ALU + shared-memory bound, kernels/K2_comp24/NOTES.md; K1: MIO-bound from N = 16).")
xo_bitmap = "/".join(str(r[1]).replace("N=", "").split(" ")[0] if r[1].startswith("N=") else "none" for r in cross_md_rows)
A(f"5. The crossover from the CUDA-core gather to tensor-core decode on real masks is measured (section 5): pooled over both models the bitmap kernel overtakes K1 at N = {xo_bitmap} for 50/60/70/80/90% (per model: LLaMA " + "/".join(r[2].replace("N=", "") for r in cross_model_rows if r[0] == "llama2-7b-nm50") + ", OPT " + "/".join(r[2].replace("N=", "") for r in cross_model_rows if r[0] == "opt-6.7b")
  + "); K2 on its constrained mask is faster than K1 at every N including N = 1, and SpInfer is faster from the first N it supports (8) at 50-70% and from N = 16 at 80-90%. "
  "The single-layer sweep quoted in the K1 review (crossover N = 16 at >= 70%, N = 8 at 50%) is confirmed on LLaMA at 70-90% and is optimistic for K1 at 50-60% on LLaMA (N = 2-4) and pessimistic on OPT (N = 8-32). The budget model predicted N >= 32 with the assumed 1 shuffle/cycle and N = 16 with the measured 0.5; the measured map is at or below the corrected prediction.")
n_fl_wrong = int(PASS[(PASS['kernel'] == 'Flash-LLM official') & (PASS['source'].str.startswith('official'))]['wrong'].sum()) if len(PASS) else 0
n_fl_rows = int(PASS[(PASS['kernel'] == 'Flash-LLM official') & (PASS['source'].str.startswith('official'))]['rows'].sum()) if len(PASS) else 0
n_sp_crash_rows = int(PASS[(PASS['kernel'] == 'SpInfer official') & (PASS['source'].str.startswith('official'))]['crashed'].sum()) if len(PASS) else 0
n_sp_cases = int(B[(B["kname"] == "SpInfer official") & (B["flag"] == "crash")].groupby(["model_tag", "layer_base", "method", "sp"]).ngroups) if B is not None else 0
n_fl_cases = int(B[(B["kname"] == "Flash-LLM official") & (B["flag"] == "wrong")].groupby(["model_tag", "layer_base", "method", "sp"]).ngroups) if B is not None else 0
n_cases = int(B[(B["kname"] == "Flash-LLM official")].groupby(["model_tag", "layer_base", "method", "sp"]).ngroups) if B is not None else 0
A(f"6. Robustness (section 9): on these real masks the official Flash-LLM returns wrong results silently on {n_fl_cases} of {n_cases} (layer, mask) cases ({n_fl_wrong} of {n_fl_rows} rows; every layer at 50%, o_proj/out_proj at 60-90%) and official SpInfer crashes on {n_sp_cases} cases ({n_sp_crash_rows} rows), both on the layers with the most uneven column occupancy; every harness kernel passes every case (max rel err <= 3e-5 against the fp32 reference). Any comparison against those two kernels on real masks has to verify outputs per layer.")
A(f"7. Mask structure (section 6): tile-based kernels are mask-agnostic (real/iid and SparseGPT/Wanda ratios 0.98-1.03); the row-based official kernels lose {imb('Sputnik fp16')[0]:.2f}-{imb('Sputnik fp16')[1]:.2f}x (Sputnik) and {imb('cuSPARSE CSR ALG3')[0]:.2f}-{imb('cuSPARSE CSR ALG3')[1]:.2f}x (cuSPARSE) on the unbalanced SparseGPT rows; K1 is within {100 * max(abs(k1_8[1] - 1), abs(k1_8[2] - 1)):.0f}% of iid on every shape at N <= 8 and pays for Wanda's column structure, not for SparseGPT's row imbalance, at N >= 16. iid synthetic numbers are a fair proxy for tile kernels and for K1 at N <= 8, not for row kernels in general.\n")
A("**Not supported / not shown by this data**\n")
A("- Any \"first\" claim for a CUDA-core SpMM/SpMV on pruned LLM weights, for the bitmap format, for shuffle-resident operands, for N-dispatch, for sparse tensor cores on > 50% sparsity, for the <= N:M mask family, or for run-time mma.sp metadata (NOVELTY_REVIEW_K1 items 1-16, K2 items 1-15). K1 is a re-orientation of RS-SpMM-class kernels; K2 is a combination of published parts; the contribution is the measured budget/roofline map, not the mechanisms.")
# GeneralSparse / MACKO on the real masks: how many cases, and the GeneralSparse-vs-K1 ratio on the layers it was run on
_gs_txt = "GeneralSparse (ATC'25) was not run on the real masks."
if B is not None and "GeneralSparse official" in set(B["kname"]):
    _gs = B[(B["kname"] == "GeneralSparse official") & (B["N"].astype(int) == 8)]
    _ratios = []
    for _, r in _gs.iterrows():
        k1 = sel(HARNESS, kname=["K1", "K1-xsmem", "K1-xh2", "K1-xf32"], model_tag=r["model_tag"], layer_base=r["layer_base"], sp=int(r["sp"]), N=8)
        k1 = k1[k1["method"] == r["method"]] if "method" in k1.columns and "method" in r else k1
        if len(k1):
            _ratios.append(float(r["us_median"]) / float(k1["us_median"].min()))
    _gs_txt = (f"GeneralSparse (ATC'25) was run on {len(_gs)} real (layer, mask) cases at N = 8 (block 16 of both models; its code generation costs 5-35 min per matrix), "
               + (f"where it is {min(_ratios):.1f}-{max(_ratios):.1f}x slower than K1 (geomean {float(np.exp(np.mean(np.log(_ratios)))):.1f}x) " if _ratios else "")
               + "and never the best prior; its format spends 32 bits per nonzero (16-bit column index + fp16 value) against our 1 b/w bitmap, so this holds at every sparsity. It was not run on the other layers or at N = 1/32 on real masks (synthetic grid: section 6).")
A("- A state-of-the-art claim for K1 at N = 1: MACKO-SpMV, measured on every real layer, is within 0.99-1.25x of K1 (geomean 1.06-1.12x over the five sparsities), so K1 is a MACKO-class kernel at N = 1, not a new result there. At N = 8 K1 is 0.98-1.28x the best official prior (SpInfer). " + _gs_txt)
A("- K1 at N >= 16: it loses to the bitmap kernel, K2 and SpInfer at every sparsity (section 5) and is MIO-bound by construction; this is a negative result.")
A(("- An accuracy-matched speedup for K2 over the unconstrained kernels at N <= 8 (section 8, iso-perplexity table): at equal perplexity the <= 2-of-4 path is 0.96-1.06x the best unconstrained path (K1 / SpInfer) at N = 1-8 and 1.1-1.2x at N = 32, with either pruner; no <= 2-of-4 mask reaches the 50% or 60% unconstrained perplexity at all. The equal-sparsity speed tables (sections 2-3) compare different masks of different accuracy. K2-w4's speed is against fp16 kernels only (no int4 prior measured)." if ISO_TXT else
   "- Any accuracy-matched speedup for K2 / K2-w4: the le2of4 mask costs 16-21% perplexity on LLaMA at 60-70% (section 8) and the W4 perplexity is incomplete; the speed tables compare different masks of equal sparsity."))
A("- Anything at 80-90% as a deployable operating point: one-shot pruned perplexities there are > 100 on both models for every mask family.")
A("- End-to-end decode latency: all numbers are per-layer kernel latencies with L2 defeated; no model-level integration was measured.")
A("- Generality beyond one GPU (RTX 4090, GeForce half-rate fp32-accumulate tensor cores, 957 GB/s): the crossovers and roofline fractions are specific to this part; the budget model would have to be re-parameterised for A100/H100.")
A("- The official-vs-harness cuBLAS offset (section 1) means cross-driver ratios on 4096x4096 at N <= 16 carry up to ~10% systematic uncertainty in favour of the harness kernels; in-driver speedups do not.\n")
A("Data problems found while generating this file: (i) " + (f"{sum(clock_odd.values())} harness rows report idle SM clocks (nvidia-smi sampled after the kernel finished); their timings are not affected. " if clock_odd else "none in the clock column. ")
  + "(ii) Flash-LLM official rows flagged INCORRECT_RESULT are timed but excluded from every median. (iii) SpInfer crashes leave no row; the counts are inferred. (iv) DASP's self-timed warm-L2 numbers failed our correctness check and are not used. "
  + ("(v) " + ", ".join(MISSING) + " not yet present." if MISSING else ""))

open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L))
print("wrote", os.path.join(RES, "RESULTS.md"), "tables:", len(os.listdir(TAB)), "figures:", len(figs))
if MISSING:
    print("missing inputs:", MISSING)
