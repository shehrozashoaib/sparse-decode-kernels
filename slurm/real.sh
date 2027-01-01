#!/bin/bash
# Real-weight latency study on one GPU. usage: slurm/real.sh <GPU tag> <parts: w s bw bs>     (resumable; run from the repository root)
# w: Wanda / retrained / 2:4 masks, s: SparseGPT masks, bw / bs: the published kernels on them. Output: results/<GPU tag>/*.csv, same names as the
# workstation study. The flashllm_* plugins (our re-implementations) are left out: flash_llm/kernels.cuh is not in the repository.
G=$1; shift; ROOT=${ROOT:-$SLURM_SUBMIT_DIR}; W=$HOME/sparse-weights/weights; O=$ROOT/results/$G; mkdir -p $O
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH
[ -d $ROOT/cudalib ] && BL=$ROOT/cudalib
hostname; date; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader
wait_for(){ for i in $(seq 360); do [ -e $W/$1 ] && return; sleep 60; done; echo "masks $1 not ready"; exit 1; }
sw(){ t=$1 m=$2 mo=$3 me=$4 k=$5 n=${6:-1,2,4,8,16,32}; (cd $ROOT/harness && python -c "import sys, sweep; sweep.plot = lambda *a: None; sweep.main()" --resume --tag $G/$t --manifest $W/$m ${mo:+--models $mo} --methods $me --kernels $k --N $n); echo "$t rows $(wc -l < $O/$t.csv) $(date)"; }
U=cublas_dense,k1_rowgather,k1_rowgather_xsmem,cusparse_csr C=cublas_dense,k0_sp24,k1_rowgather,k2_comp24,k2_comp24_w4
two(){ echo "opt-6.7b:$1,llama2-7b-nm50:$1"; }
rr(){ (cd $ROOT/baselines && LD_LIBRARY_PATH=$BL python -I run_real.py --out $O/baselines_real.csv "$@"); }
rn(){ (cd $ROOT/baselines && LD_LIBRARY_PATH=$BL python -I run_new_baselines.py --real --what macko --out $O/baselines_real.csv "$@"); }
for p in "$@"; do echo "=== part $p"; case $p in
w) wait_for READY_w
 sw FULL_wanda manifest.json opt-6.7b,llama2-7b-nm50 wanda $U
 sw FULL_le2of4 manifest_all.json $(two wanda_le2of4) wanda_le2of4 $C
 sw FULL_2of4 manifest_all.json $(two wanda_2of4) wanda_2of4 cublas_dense,cusparselt_24,k0_sp24,k2_comp24,k2_comp24_w4
 sw FULL_sparsegpt manifest_all.json llama2-7b-nm50:sparsegpt_retrained,llama2-7b-nm70:sparsegpt_retrained sparsegpt_retrained $U
 sw ISO_wanda manifest_iso.json $(two wanda) wanda $U
 sw ISO_le2of4 manifest_iso.json $(two wanda_le2of4) wanda_le2of4 $C ;;
s) wait_for READY_s
 sw ISO_sgpt manifest_sgpt.json $(two sgpt) sgpt $U
 sw ISO_sgpt_le2of4 manifest_sgpt.json $(two sgpt_le2of4) sgpt_le2of4 $C ;;
bw) wait_for READY_w
 rr --manifest $W/manifest_all.json; rn --manifest $W/manifest_all.json
 rr --manifest $W/manifest_iso.json --sparsities 0.55,0.65,0.75; rn --manifest $W/manifest_iso.json --sparsities 0.55,0.65,0.75 ;;
bs) wait_for READY_s
 X="--manifest $W/manifest_sgpt.json --methods sgpt --sparsities 0.5,0.55,0.6,0.65,0.7,0.75"; rr $X; rn $X; rr --manifest $W/manifest_sgpt.json --methods sgpt_2of4 --sparsities 0.5 ;;
esac; done; echo "REAL_DONE $(date)"
