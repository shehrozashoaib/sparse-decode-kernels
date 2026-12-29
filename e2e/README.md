# End-to-end decode with the sparse kernels inside a whole model

The per-layer study times one weight matrix at a time with the cache defeated. This directory puts the same
kernels into every decoder Linear of LLaMA-2-7B and OPT-6.7B and measures the time per generated token.
Results: [`../results/E2E_DECODE.md`](../results/E2E_DECODE.md) (tables), `../results/E2E_decode.csv` (every row),
`../results/E2E_breakdown.csv` (kernel time by category inside the graph).

| file | what it does |
|---|---|
| `libsparse.cu`, `build.sh` | a C shim around the harness plugin interface (`harness/plugin.h`): `sp_pack / sp_prepare / sp_launch / sp_release`, built with the K0, K1, K2 (+w4) and cuSPARSELt plugins into `libsparse.so` (same toolchain as `harness/Makefile`) |
| `sparse_lib.py` | ctypes wrapper and `SparseLinear`, a drop-in `nn.Linear` that holds the packed weights and launches the plugin on torch's current stream (CUDA-graph capturable; N > 32 rows run in 32-row chunks for prefill) |
| `test_lib.py` | every plugin vs torch on random le2of4 / 2:4 masks at N = 1, 8, 32, eager and captured in a graph, plus two matrices of different shapes live at once |
| `calib_xnorm.py` | Wanda input norms for every Linear of every block (the per-layer study pruned blocks 0, 16, 31 only); 128 x 2048 wikitext-2 train tokens, as in `weights/scripts/wanda_prune.py`. Output `calib/<tag>_xnorm.pt` (committed) |
| `decode_bench.py` | the measurement: masks for all blocks from the norms and \|W\| (`weights/scripts/maskstats.py` rules: `le2of4`, `unstructured`, `2of4`), pack, check the sparse model's prompt logits against the masked dense model, then greedy decode with a static KV cache: eager and as one CUDA graph per token (forward + argmax + position advance, replayed). `--profile` adds a torch.profiler breakdown of the kernels inside the graph |
| `make_e2e_results.py` | `results/E2E_DECODE.md` from the CSVs, joined with the perplexities in `weights/ppl_results.jsonl` |
| `run_opt.sh`, `run_addon.sh`, `run_profile.sh` | the exact command lines of the runs behind the results |

```
./build.sh                                                     # libsparse.so (no GPU lock needed)
../gpu_run.sh python test_lib.py
../gpu_run.sh python calib_xnorm.py neuralmagic/Llama-2-7b-pruned50-retrained llama2-7b-nm50
../gpu_run.sh python decode_bench.py --repo neuralmagic/Llama-2-7b-pruned50-retrained --tag llama2-7b-nm50 \
    --configs dense,k2_comp24:le2of4:0.7,k1_rowgather:unstructured:0.7,k0_sp24:2of4:0.5,cusparselt_24:2of4:0.5 --N 1,8,32
python make_e2e_results.py
```

Protocol: 64-token prompt, 128 greedy tokens, static cache of 256, batch N = 1, 8, 32 (every row of the batch
decodes the same prompt). Embeddings, lm_head and norms stay dense fp16. `ms_per_token_graph` is the number to
quote: the eager column includes HF's Python launch overhead, which floors at about 10.6 ms per token on this
machine and hides everything below it. The change this needed in the plugins: K0, K2, K2-w4 and cuSPARSELt kept
the matrix shape (and K1 its per-N split choice) in the kernel singleton, which was fine with one matrix live at a
time in the harness; it now lives in each packed matrix's state. No device code changed; `harness/bench` was
rebuilt and re-timed.
