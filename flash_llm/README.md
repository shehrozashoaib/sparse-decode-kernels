# Our Flash-LLM re-implementation (Tiled-CSL, bitmap, dense)

Three skinny-GEMM decode kernels that share one thread-block tile (64 rows x up to 32 tokens), the same
double-buffered k-loop and the same tensor-core math (`ldmatrix` + `mma.sync m16n8k16`), and differ only in
how a 64 x 64 weight tile gets from DRAM into shared memory (`kernels.cuh`):

- `dense_gemm`: reads the full fp16 tile, zeros included (`cp.async`)
- `tiledcsl_spmm`: Flash-LLM's Tiled-CSL, (value, location) words scattered into a zeroed tile
- `bitmap_spmm`: a 512 B bitmask plus packed nonzeros, expanded into the tile

`formats.h` holds the packed formats, `main.cu` the standalone benchmark (`flash_bench`). The harness plugin
`harness/plugins/flashllm/plugin.cu` includes `kernels.cuh` from here (`FLASH_LLM` in `harness/Makefile`, default
`../flash_llm`); these are the `flashllm_reimpl`, `flashllm_reimpl_reorder` and `bitmap` rows of the result tables
and the "Tiled-CSL" and "bitmap" lines of the figures. `baselines/ours/run.sh` drives `flash_bench` for the
reference grid.

Build (adjust `-arch`, CUDA_LIB as needed): `make` here, then `make -C ../harness`.

`export_gpt2.py` and `sweep.py` are the October 2026 GPT-2 sweep this started from (`results/sweep.csv`, `sweep.png`);
the 170 MB GPT-2 weight dumps they produce are not in the repository.
