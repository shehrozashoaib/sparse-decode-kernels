"""GeneralSparse end-to-end on one matrix: write .mtx -> run the official generator (token_test <mtx> <N>, its default search
= all 13 test_spmm_* configurations in token_test.cc main) -> re-time EVERY generated candidate cold-L2 (gs_coldify.py;
compiles in parallel on the CPU, runs one at a time on the GPU) -> keep the fastest candidate that passes the correctness
check -> append a CSV row. The generator's own ranking is by warm-L2 time (10000 back-to-back launches on a < 72 MB
format), which picks badly for the cold regime: on 2026-11-27 the fastest-warm candidate was up to 2x slower cold than
the fastest-cold one. notes records the warm-best candidate's cold time (warm_best_cold_us) next to the chosen one.
Generation (compile + warm runs) time is recorded in notes.

usage: run_gs.py M K sparsity_pct N out.csv [--dense f --mask f --tag model,layer,method] [--iters 50] [--keep]
"""
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GS = os.path.join(HERE, "GeneralSparse")
DS = os.path.join(GS, "data_source")
MAKE_MTX = os.path.join(HERE, "..", "dasp", "make_mtx")
M, K, sp, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out = sys.argv[5]
args = sys.argv[6:]
dense = mask = tag = None
iters, keep = 50, False
i = 0
while i < len(args):
    if args[i] == "--dense": dense = args[i + 1]; i += 2
    elif args[i] == "--mask": mask = args[i + 1]; i += 2
    elif args[i] == "--tag": tag = args[i + 1]; i += 2
    elif args[i] == "--iters": iters = int(args[i + 1]); i += 2
    elif args[i] == "--keep": keep = True; i += 1
    else: i += 1

name = (tag.replace(",", "_") if tag else f"iid_{M}x{K}") + f"_s{sp}"
mtx_dir = os.path.join(HERE, "mtx")
os.makedirs(mtx_dir, exist_ok=True)
mtx = os.path.join(mtx_dir, name + ".mtx")
if not os.path.exists(mtx):
    cmd = [MAKE_MTX, str(M), str(K), str(sp), mtx, "--values"] + (["--dense", dense, "--mask", mask] if dense else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

# clean previous candidates
for p in glob.glob(os.path.join(DS, "*")):
    if os.path.isdir(p):
        shutil.rmtree(p)
t0 = time.time()
gen = subprocess.run([os.path.join(GS, "token_test"), mtx, str(N)], cwd=GS, capture_output=True, text=True)
gen_s = time.time() - t0
cands = []
for p in glob.glob(os.path.join(DS, "*")):
    pr = os.path.join(p, "perf_result")
    if os.path.isdir(p) and os.path.exists(pr):
        try:
            t_ms, gflops = [float(v) for v in open(pr).read().split()[:2]]
            cands.append((t_ms / 10000 * 1000, gflops, p))  # their loop is 10000 launches -> us per launch
        except Exception:
            pass
ndirs = len([p for p in glob.glob(os.path.join(DS, "*")) if os.path.isdir(p)])
print(f"generation: {gen_s:.0f} s, {ndirs} candidate programs, {len(cands)} ran; rc={gen.returncode}")
if not cands:
    print(gen.stdout[-1500:], gen.stderr[-1500:])
    sys.exit(1)
cands.sort()
# The generator itself discards candidates whose self-reported GFLOPS exceed GFLOPS_UP_BOUND (10000): those are broken
# programs that finish in ~1 us. Apply the same rule, then re-time candidates in order of their warm time until one passes
# the cold-L2 correctness check (max_rel_err < 1e-2).
UP = 10000
legit = [c for c in cands if c[1] <= UP]
print(f"{len(cands) - len(legit)} candidates discarded (gflops > {UP}, generator rule)")
COLDIFY = os.path.join(HERE, "gs_coldify.py")

def coldify(stage, path):
    return subprocess.run([sys.executable, "-I", COLDIFY, path, mtx, "--iters", str(iters), "--stage", stage],
                          capture_output=True, text=True)

# 1. write + compile all cold variants in parallel (CPU only)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=min(12, max(1, os.cpu_count() // 2))) as ex:
    comp = list(ex.map(lambda c: (c, coldify("compile", c[2])), legit))
compiled = [c for c, r in comp if r.returncode == 0]
for c, r in comp:
    if r.returncode != 0:
        print(f"   compile failed: {os.path.basename(c[2])}: {r.stdout.strip()[-300:]} {r.stderr.strip()[-300:]}")
# 2. run them one at a time on the GPU
results = []  # (cold_med, p10, p90, mhz, err, warm_us, gflops, path, stdout)
for best_us, best_gflops, best in compiled:
    r = coldify("run", best)
    cr = os.path.join(best, "cold_result")
    if r.returncode != 0 or not os.path.exists(cr):
        print(f"   run failed: {os.path.basename(best)} (warm {best_us:.2f} us): {r.stdout.strip()[-200:]} {r.stderr.strip()[-200:]}")
        continue
    med, p10, p90, mhz, err = open(cr).read().split()
    med, p10, p90, err = float(med), float(p10), float(p90), float(err)
    results.append((med, p10, p90, mhz, err, best_us, best_gflops, best, r.stdout))
    print(f"   {os.path.basename(best)}: warm {best_us:7.2f} us  cold {med:7.2f} us  max_rel_err {err:.1e}" + ("" if 0 <= err < 1e-2 else "  WRONG"))
passing = [x for x in results if 0 <= x[4] < 1e-2]
print(f"{len(results)} candidates re-timed cold, {len(passing)} pass the correctness check")
if not passing:
    print("no candidate passed the cold-L2 correctness check")
    sys.exit(1)
passing.sort()
med, p10, p90, mhz, err, best_us, best_gflops, best, cold_out = passing[0]
warm_best = min(passing, key=lambda x: x[5])
warm_best_cold = warm_best[0]
chosen = (best_us, best_gflops, best, cold_out, med, p10, p90, mhz, err)
best_us, best_gflops, best, cold_out, med, p10, p90, mhz, err = chosen
r = type("R", (), {"stdout": cold_out})()
fmt_bytes = int([l for l in r.stdout.splitlines() if l.startswith("format_bytes=")][0].split("=")[1])
header = ("kernel,source,M,K,N,sparsity,us_median,us_p10,us_p90,format_bits_per_weight,effective_GBps,dense_equiv_GBps,"
          "sm_clock_MHz,notes" + (",model,layer,method" if tag else "") + "\n")
if not os.path.exists(out) or os.path.getsize(out) == 0:
    open(out, "w").write(header)
notes = (f"candidate={os.path.basename(best)};gen_time_s={gen_s:.0f};candidates={ndirs};discarded={len(cands) - len(legit)};"
         f"cold_timed={len(results)};cold_pass={len(passing)};warm_self_timed_us={best_us:.2f};warm_best_cold_us={warm_best_cold:.2f};"
         f"max_rel_err={err:.1e}" + (";WRONG" if err > 1e-2 or err < 0 else ""))
with open(out, "a") as f:
    f.write(f"generalsparse,official,{M},{K},{N},{sp},{med:.2f},{p10:.2f},{p90:.2f},{8 * fmt_bytes / (M * K):.3f},"
            f"{fmt_bytes / med / 1e3:.1f},{M * K * 2 / med / 1e3:.1f},{mhz},{notes}" + (f",{tag}" if tag else "") + "\n")
print(f"generalsparse M={M} K={K} N={N} sp={sp}: cold {med:.2f} us (its warm self-timed {best_us:.2f}; warm-best candidate cold {warm_best_cold:.2f}), "
      f"{8 * fmt_bytes / (M * K):.2f} b/w, err {err:.1e}, {len(passing)}/{len(results)} candidates pass")
if not keep:
    for _, _, p in cands:
        if p != best:
            shutil.rmtree(p, ignore_errors=True)
    os.remove(mtx)
