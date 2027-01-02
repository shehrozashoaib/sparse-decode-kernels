#!/bin/bash
# cuSPARSELt 0.8.0 (harness plugin) on the SparseGPT 2:4 masks, and the CUTLASS 2:4 rows of run_24.py that are still missing.
# usage: slurm/lt_baselines.sh <GPU tag>   (resumable)
G=$1; ROOT=$SLURM_SUBMIT_DIR; W=$HOME/sparse-weights/weights; O=$ROOT/results/$G; mkdir -p $O; rc=0
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH; hostname; date
ldd $ROOT/harness/bench | grep -i cusparselt; cd $ROOT/harness
python -c "import sys, sweep; sweep.plot = lambda *a: None; sweep.main()" --resume --tag $G/ISO_sgpt_2of4 --manifest $W/manifest_sgpt.json --models opt-6.7b:sgpt_2of4,llama2-7b-nm50:sgpt_2of4 --methods sgpt_2of4 --kernels cublas_dense,cusparselt_24,k0_sp24,k2_comp24,k2_comp24_w4 --N 1,2,4,8,16,32 || rc=1
python -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); b=sum(x['pass']!='1' for x in r); print('ISO_sgpt_2of4 rows',len(r),'failed',b); sys.exit(len(r)!=1170 or b>0)" $O/ISO_sgpt_2of4.csv || rc=1
# rows measured with 0.8.0 forced under torch's wrapper are not trustworthy: drop them and their resume entries
python - $O/baselines_real.csv <<'P'
import csv, os, sys
p = sys.argv[1]
if os.path.exists(p):
    f = open(p, newline=""); rd = csv.DictReader(f); rows = list(rd); bad = {(r["model"], r["layer"], r["method"]) for r in rows if "lt=0.8.0" in r["notes"]}
    keep = [r for r in rows if "lt=0.8.0" not in r["notes"] and not ((r["model"], r["layer"], r["method"]) in bad and r["method"].endswith("2of4"))]
    w = csv.DictWriter(open(p + ".tmp", "w", newline=""), rd.fieldnames, lineterminator="\n"); w.writeheader(); w.writerows(keep); os.replace(p + ".tmp", p)
    keys = [k for k in open(p + ".done").read().splitlines() if not (k.startswith("cusparselt|") and tuple(k.split("|")[1].split(",")) in bad)]
    open(p + ".done", "w").write("\n".join(keys) + "\n"); print("purged", len(rows) - len(keep), "rows,", len(bad), "cases")
P
cd $ROOT/baselines; X="--only cusparselt --out $O/baselines_real.csv"
python -I run_real.py $X --manifest $W/manifest_all.json; python -I run_real.py $X --manifest $W/manifest_sgpt.json --methods sgpt_2of4 --sparsities 0.5
n=$(grep -c '^cusparselt|' $O/baselines_real.csv.done); echo "run_24 cases done: $n of 78"; [ "$n" = 78 ] || rc=1
S=$O/synthetic_cusparselt.csv; lines() { wc -l < $S 2>/dev/null || echo 0; }; grep -q 'lt=0.8.0' $S 2>/dev/null && rm $S
[ "$(lines)" -gt 1 ] || { rm -f $S; python -I cusparselt/run_24.py --out $S || rc=1; }; echo "synthetic run_24 lines: $(lines)"; [ "$(lines)" -gt 1 ] || rc=1
date; echo "rc=$rc"; exit $rc
