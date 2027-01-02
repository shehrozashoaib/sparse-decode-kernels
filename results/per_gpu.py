"""Run the analysis scripts of this study (results/make_results.py, results/iso_ppl.py, e2e/make_e2e_results.py) on one GPU's data.

usage: python results/per_gpu.py RTX4090 A6000 PRO6000        (WORKSTATION = the original files, used to check this script)

The scripts read fixed paths below the repository root, so each GPU gets a temporary copy of that layout with its own CSVs.
Output: results/<GPU>/report/ (RESULTS.md, ISO_PPL.md, E2E_DECODE.md and tables/*.csv). Sweeps that do not exist yet are skipped.
"""
import concurrent.futures, os, re, shutil, subprocess, sys, tempfile
import pandas as pd
R = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(R)
BW = {"WORKSTATION": 957, "RTX4090": 956, "A6000": 711, "PRO6000": 1644}   # GB/s, highest value in microbench/logs_<GPU>/cpasync.txt
SWEEPS = ["FULL_wanda", "FULL_sparsegpt", "FULL_le2of4", "FULL_2of4", "FULL_tilebal", "ISO_wanda", "ISO_le2of4", "ISO_sgpt", "ISO_sgpt_le2of4", "ISO_sgpt_2of4"]
SYN = {"FULL_synthetic_iid": "synthetic_iid", "FULL_synthetic_le2of4": "synthetic_le2of4"}


def merged(files):
    """our sweep + the bitmap / Tiled-CSL sweep of the same masks (its cuBLAS rows are only a drift check)"""
    d = [pd.read_csv(f) for f in files if os.path.exists(f)]
    return pd.concat([d[0]] + [x[x["kernel"] != "cublas_dense"] for x in d[1:]], ignore_index=True) if d else None


def run(g):
    t = tempfile.mkdtemp(prefix=f"report_{g}_"); res = os.path.join(t, "results"); os.makedirs(res); os.makedirs(os.path.join(t, "baselines", "results"))
    os.symlink(os.path.join(ROOT, "weights"), os.path.join(t, "weights")); shutil.copytree(os.path.join(ROOT, "e2e"), os.path.join(t, "e2e"), ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.o"))
    for s in ("make_results.py", "iso_ppl.py"): shutil.copy(os.path.join(R, s), res)
    src = open(os.path.join(ROOT, "e2e", "decode_bench.py")).read()   # the report only needs parse_cfg, not the GPU library decode_bench loads
    open(os.path.join(t, "e2e", "decode_bench.py"), "w").write(re.search(r"^def parse_cfg.*?(?=^\S)", src, re.S | re.M).group(0))
    D = R if g == "WORKSTATION" else os.path.join(R, g); pre = "" if g == "WORKSTATION" else g + "_"
    for s in SWEEPS + list(SYN):
        files = [os.path.join(D, s + ".csv")] + ([] if g == "WORKSTATION" else [os.path.join(D, f"FLASH_{SYN.get(s, s)}.csv")])
        if s in SYN and g != "WORKSTATION": files[0] = os.path.join(R, f"{g}_{SYN[s]}.csv")
        if not os.path.exists(files[0]): continue
        merged(files).to_csv(os.path.join(res, s + ".csv"), index=False)
    for s in ("E2E_decode", "E2E_breakdown"): shutil.copy(os.path.join(R, pre + s + ".csv"), os.path.join(res, s + ".csv"))
    bd = os.path.join(t, "baselines", "results")
    if g == "WORKSTATION":
        for f in ("baselines_real.csv", "baselines.csv", "newbase.csv"): shutil.copy(os.path.join(ROOT, "baselines", "results", f), bd)
    else:
        f = os.path.join(D, "baselines_real.csv")
        if os.path.exists(f):
            b = pd.read_csv(f); b[~b["kernel"].str.startswith("cusparselt")].to_csv(os.path.join(bd, "baselines_real.csv"), index=False)   # those rows use torch's bundled cuSPARSELt; the harness rows use 0.8.0
        f = os.path.join(D, "baselines_synthetic.csv")
        if os.path.exists(f): b = pd.read_csv(f); b.to_csv(os.path.join(bd, "baselines.csv"), index=False); b[b["kernel"] == "macko_spmv"].to_csv(os.path.join(bd, "newbase.csv"), index=False)
    env = dict(os.environ, BW_GBPS=str(BW[g]), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg"); out = os.path.join(D, "report") if g != "WORKSTATION" else os.path.join(t, "report")
    os.makedirs(os.path.join(out, "tables"), exist_ok=True); have = os.path.exists(os.path.join(res, "FULL_wanda.csv"))
    jobs = ([("make_results.py", res), ("iso_ppl.py", res)] if have else []) + ([("make_e2e_results.py", os.path.join(t, "e2e"))] if have else [])
    with concurrent.futures.ThreadPoolExecutor() as ex:
        for (s, _), p in zip(jobs, ex.map(lambda j: subprocess.run([sys.executable, j[0]], cwd=j[1], env=env, capture_output=True, text=True), jobs)):
            if p.returncode: print(p.stdout[-2000:], p.stderr[-4000:]); sys.exit(f"{g}: {s} failed")
    for f in ("RESULTS.md", "ISO_PPL.md", "E2E_DECODE.md"):
        if os.path.exists(os.path.join(res, f)):
            open(os.path.join(out, f), "w").write(f"> **{g}**, memory speed {BW[g]} GB/s. The tables are this GPU's data. Some fixed sentences were written for the original RTX 4090 study "
                                                  "(for example 957 GB/s or explanations of a result): trust the tables, not those sentences.\n\n" + open(os.path.join(res, f)).read())
    if have:
        for f in sorted(os.listdir(os.path.join(res, "tables"))): shutil.copy(os.path.join(res, "tables", f), os.path.join(out, "tables"))
    print(g, "->", out if have else "no real-mask sweep yet, skipped")
    if g != "WORKSTATION": shutil.rmtree(t)


for g in sys.argv[1:] or ["RTX4090", "A6000", "PRO6000"]: run(g)
