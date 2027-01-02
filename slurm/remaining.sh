#!/bin/bash
# All remaining runs for one GPU in a single job (use where the queue is long). usage: slurm/remaining.sh <GPU tag>   (every step is resumable)
G=$1; cd $SLURM_SUBMIT_DIR; all=0
step(){ n=$1; shift; echo "##### $n start $(date)"; "$@"; r=$?; [ $r = 0 ] || all=1; echo "##### $n rc=$r $(date)"; }
step e2e_cusparselt env SUFFIX=_lt080 CONFIGS_ONLY=dense,cusparselt_24:2of4:0.5,k0_sp24:2of4:0.5 bash slurm/e2e.sh $G neuralmagic/Llama-2-7b-pruned50-retrained llama2-7b-nm50
step real_own bash slurm/real.sh $G w s
step sweep bash slurm/sweep_baselines.sh $G
step flash bash slurm/flash.sh $G
step cusparselt bash slurm/lt_baselines.sh $G
step real_published bash slurm/real.sh $G bw bs
echo "ALL_DONE rc=$all"; exit $all
