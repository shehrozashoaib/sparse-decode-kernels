"""DASP (SC'23) fp16 SpMV on one matrix: write a pattern .mtx -> run the official spmv_half under the GPU lock -> parse its
self-reported timings. DASP's driver is monolithic (preprocessing + 100 warm-ups + 1000 back-to-back launches per variant,
gettimeofday), so these are WARM-L2 numbers; the cuSPARSE SpMV it times the same way is recorded too, so the warm/cold gap
can be read off against our cold cusparse_csr_spmv rows. Values are re-randomised by DASP itself (initVec).

usage: run_dasp.py M K sparsity_pct out.csv [--dense f --mask f --tag model,layer,method] [--keep]
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = "/home/shehroz/sparse_llm/research/gpu_run.sh"
M, K, sp, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
args = sys.argv[5:]
dense = mask = tag = None
keep = False
i = 0
while i < len(args):
    if args[i] == "--dense": dense = args[i + 1]; i += 2
    elif args[i] == "--mask": mask = args[i + 1]; i += 2
    elif args[i] == "--tag": tag = args[i + 1]; i += 2
    elif args[i] == "--keep": keep = True; i += 1
    else: i += 1
name = (tag.replace(",", "_") if tag else f"iid_{M}x{K}") + f"_s{sp}"
os.makedirs(os.path.join(HERE, "mtx"), exist_ok=True)
mtx = os.path.join(HERE, "mtx", name + ".mtx")
subprocess.run([os.path.join(HERE, "make_mtx"), str(M), str(K), str(sp), mtx] + (["--dense", dense, "--mask", mask] if dense else []),
               check=True, stdout=subprocess.DEVNULL)
r = subprocess.run([GPU, "./spmv_half", mtx], cwd=os.path.join(HERE, "DASP"), capture_output=True, text=True)
txt = r.stdout
dasp = [float(v) for v in re.findall(r"SpMV_X2?:\s+([\d.]+) ms", txt)]
cus = re.findall(r"cusparse:\s*([\d.]+) ms", txt)
ok = "compute succeed" in txt
if r.returncode != 0 or not dasp:
    print("DASP failed:", txt[-800:], r.stderr[-500:])
    sys.exit(1)
best_us = min(dasp) * 1000
cus_us = float(cus[0]) * 1000 if cus else 0
header = ("kernel,source,M,K,N,sparsity,us_median,us_p10,us_p90,format_bits_per_weight,effective_GBps,dense_equiv_GBps,"
          "sm_clock_MHz,notes" + (",model,layer,method" if tag else "") + "\n")
if not os.path.exists(out) or os.path.getsize(out) == 0:
    open(out, "w").write(header)
notes = (f"WARM-L2 self-timed (mean of 1000 back-to-back launches; min over {len(dasp)} variants);"
         f"its warm cusparse_spmv={cus_us:.1f}us;verify={'ok' if ok else 'FAILED'}")
with open(out, "a") as f:
    f.write(f"dasp_fp16,official,{M},{K},1,{sp},{best_us:.2f},,,0,0,{M * K * 2 / best_us / 1e3:.1f},0,{notes}" + (f",{tag}" if tag else "") + "\n")
print(f"dasp_fp16 M={M} K={K} sp={sp}: {best_us:.2f} us warm (its cusparse {cus_us:.1f} us)  verify={'ok' if ok else 'FAILED'}")
if not keep:
    os.remove(mtx)
