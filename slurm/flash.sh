#!/bin/bash
# Bitmap and Tiled-CSL (harness) kernels: the same masks and batch sizes as the workstation study. usage: slurm/flash.sh <GPU tag>   (resumable)
# Separate binary (harness/bench_flash) and CSVs (results/<GPU>/FLASH_<sweep>.csv, with cuBLAS again as a drift check against FULL_/ISO_<sweep>.csv).
G=$1; ROOT=$SLURM_SUBMIT_DIR; W=$HOME/sparse-weights/weights; O=$ROOT/results/$G; mkdir -p $O; cd $ROOT/harness || exit 1
export GPU_LOCK=/tmp/gpu.$SLURM_JOB_ID.lock PYTHONDONTWRITEBYTECODE=1 PATH=$HOME/venvs/py312/bin:$PATH HARNESS_BENCH=$ROOT/harness/bench_flash
hostname; date; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if [ -d ../cudalib ]; then L=$(cd ../cudalib; pwd)   # older glibc on these nodes: link here
  g++-13 -o bench_flash build_flash/{d,f}.o build/bench.o build/plugins_cublas_dense_plugin.o -L$L -l:libcublas.so.12 -l:libcusparse.so.12 -l:libcudart_static.a -Wl,-rpath,$L -Wl,-rpath-link,$L -lpthread -ldl -lrt || exit 1; fi
sw(){ t=$1; shift; python -c "import sys, sweep; sweep.plot = lambda *a: None; sweep.main()" --resume --tag $G/$t "$@" || { echo "FAILED $t"; rc=1; }
 echo "$t rows $(($(wc -l < $O/$t.csv)-1)) failed $(python -c "import csv,sys; print(sum(r['pass']!='1' for r in csv.DictReader(open(sys.argv[1]))))" $O/$t.csv) $(date +%T)"; }
rc=0; K=cublas_dense,flashllm_tiledcsl,flashllm_bitmap D=$K,flashllm_dense N="--N 1,2,4,8,16,32"; two(){ echo opt-6.7b:$1,llama2-7b-nm50:$1; }
rm -f $O/FLASH_smoke.csv; sw FLASH_smoke --synthetic 4096x4096 --pattern iid --sparsities 0.7 --kernels $D $N
[ $rc = 0 ] && python -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); sys.exit(len(r)!=24 or any(x['pass']!='1' for x in r))" $O/FLASH_smoke.csv || { echo "smoke test FAILED"; exit 1; }
sw FLASH_FULL_wanda --manifest $W/manifest.json --models opt-6.7b,llama2-7b-nm50 --methods wanda --kernels $D $N
sw FLASH_ISO_wanda --manifest $W/manifest_iso.json --models $(two wanda) --methods wanda --kernels $K $N
sw FLASH_ISO_sgpt --manifest $W/manifest_sgpt.json --models $(two sgpt) --methods sgpt --kernels $K $N
S=4096x4096,11008x4096,4096x11008,16384x4096,4096x16384
sw FLASH_synthetic_iid --synthetic $S --pattern iid --kernels $D $N
sw FLASH_synthetic_le2of4 --synthetic $S --pattern le2of4 --kernels $K $N
sw FLASH_FULL_sparsegpt --manifest $W/manifest_all.json --models llama2-7b-nm50:sparsegpt_retrained,llama2-7b-nm70:sparsegpt_retrained --methods sparsegpt_retrained --kernels $D $N
sw FLASH_FULL_le2of4 --manifest $W/manifest_all.json --models $(two wanda_le2of4) --methods wanda_le2of4 --kernels $K $N
sw FLASH_ISO_le2of4 --manifest $W/manifest_iso.json --models $(two wanda_le2of4) --methods wanda_le2of4 --kernels $K $N
sw FLASH_ISO_sgpt_le2of4 --manifest $W/manifest_sgpt.json --models $(two sgpt_le2of4) --methods sgpt_le2of4 --kernels $K $N
T="--manifest $W/manifest_all.json --models $(two wanda_tilebal),$(two wanda_le2of4_tilebal) --methods wanda_tilebal,wanda_le2of4_tilebal --N 1,8,32"
sw FLASH_FULL_tilebal $T --kernels $K
HARNESS_BENCH= ; export HARNESS_BENCH; sw FULL_tilebal $T --kernels cublas_dense,k1_rowgather,k2_comp24
echo "FLASH_DONE rc=$rc $(date)"; exit $rc
