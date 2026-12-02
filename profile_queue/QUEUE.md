# ncu commands for the owner to run (sudo needed). Append; the owner runs them and pastes paths.

## K2-comp24 agent (2026-11-25): pipe utilisation of K2 at 90% (ALU vs MIO vs XU) and K0
# Question: at 90% / N = 8 the kernel reaches 795 GB/s while the SASS count says ALU-issue and the
# shared-memory path are both near 100% of the tile period; which one binds, and what is the L1 wavefront
# count per LDS.U16 gather (assumed 2-3)?
cd /home/shehroz/sparse_llm/research/harness && sudo ncu --set full --kernel-name regex:k2_comp24 --launch-skip 2 --launch-count 1 \
  -o ../profile_queue/k2_comp24_s90_n8 ./bench --synthetic 4096 11008 0.9 --pattern le2of4 --kernels k2_comp24 --N 8 --iters 3 --warmup 1 --replica-mb 60
cd /home/shehroz/sparse_llm/research/harness && sudo ncu --set full --kernel-name regex:k2_comp24 --launch-skip 2 --launch-count 1 \
  -o ../profile_queue/k2_comp24_s90_n32 ./bench --synthetic 4096 11008 0.9 --pattern le2of4 --kernels k2_comp24 --N 32 --iters 3 --warmup 1 --replica-mb 60
cd /home/shehroz/sparse_llm/research/harness && sudo ncu --set full --kernel-name regex:k0_sp24 --launch-skip 2 --launch-count 1 \
  -o ../profile_queue/k0_sp24_n8 ./bench --synthetic 4096 11008 0.5 --pattern 24 --kernels k0_sp24 --N 8 --iters 3 --warmup 1 --replica-mb 60
# Metrics of interest: sm__inst_executed_pipe_alu / _fma / _xu / _lsu (pct of peak), l1tex__data_pipe_lsu_wavefronts_mem_shared
# per LDS instruction, smsp__warp_issue_stalled_* (mio_throttle vs math_pipe_throttle), dram__throughput.

## K1-rowgather (kernels/K1_rowgather), 2026-11-25
Questions: (1) is the MIO pipe (lsu/shared + shuffle) the limiter at N = 8 and 16 as the budget model says
(expect `smsp__inst_executed_pipe_lsu` / `l1tex__data_pipe_lsu_wavefronts_mem_shared` near 100% at N = 16);
(2) DRAM throughput and the ramp/tail at N = 1, 90% (expect ~750 GB/s average but ~900 in steady state);
(3) XU utilisation from FLO/POPC (expect < 25%).
    cd harness && sudo ncu --set full --kernel-name regex:k1_rowgather_kernel --launch-skip 5 --launch-count 1 \
        ./bench --synthetic 4096 11008 0.9 --N 1 --kernels k1_rowgather --replica-mb 20 --iters 1 --warmup 1
    cd harness && sudo ncu --set full --kernel-name regex:k1_rowgather_kernel --launch-skip 5 --launch-count 1 \
        ./bench --synthetic 4096 11008 0.7 --N 16 --kernels k1_rowgather --replica-mb 20 --iters 1 --warmup 1
    cd harness && sudo ncu --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,\
l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
        --kernel-name regex:k1_rowgather_kernel --launch-skip 5 --launch-count 1 \
        ./bench --synthetic 4096 11008 0.9 --N 8 --kernels k1_rowgather,k1_rowgather_xsmem --replica-mb 20 --iters 1 --warmup 1
K1 open question (NOTES.md section 9): real Wanda masks run 25-40% slower than iid masks at N = 16 (not at
N <= 8, not at 90%). Compare the two profiles (shared wavefronts, MIO throttle, warp-state stalls):
    cd harness && sudo ncu --set full --kernel-name regex:k1_rowgather_kernel --launch-skip 5 --launch-count 1 \
        ./bench --dense ../weights/llama2-7b-nm50/layer16_down_proj.dense.bin --mask ../weights/llama2-7b-nm50/layer16_down_proj.wanda.s70.mask.bin \
        --M 4096 --K 11008 --N 16 --kernels k1_rowgather --replica-mb 20 --iters 1 --warmup 1
    cd harness && sudo ncu --set full --kernel-name regex:k1_rowgather_kernel --launch-skip 5 --launch-count 1 \
        ./bench --synthetic 4096 11008 0.7 --N 16 --kernels k1_rowgather --replica-mb 20 --iters 1 --warmup 1
