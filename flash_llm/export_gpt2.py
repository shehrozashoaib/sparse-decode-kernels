"""Prune GPT-2's 48 linear layers and export them for the C++/CUDA benchmark.

For each sparsity this writes two files into --out:
  gpt2_s30.bin  raw fp16 weights, every matrix row-major [M = out_features][K = in_features], zeros included
  gpt2_s30.txt  one line per matrix: "<name> <M> <K> <offset in fp16 elements>"

The zeros come from magnitude pruning (exact count per matrix). Kernel speed only depends on how many
zeros there are and where they sit, so a SparseGPT-pruned model can be dropped in later with the same format.
"""
import argparse
import os

import torch
from transformers import GPT2LMHeadModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "..", "gpt2"))
ap.add_argument("--sparsity", type=float, nargs="+", default=[0.3])
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "weights"))
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
model = GPT2LMHeadModel.from_pretrained(args.model, dtype=torch.float32)

for s in args.sparsity:
    tag = f"gpt2_s{round(s * 100):02d}"
    total, zeros, offset = 0, 0, 0
    with open(os.path.join(args.out, tag + ".bin"), "wb") as fb, \
         open(os.path.join(args.out, tag + ".txt"), "w") as fm:
        for i, block in enumerate(model.transformer.h):
            for name, conv in [("attn.c_attn", block.attn.c_attn), ("attn.c_proj", block.attn.c_proj),
                               ("mlp.c_fc", block.mlp.c_fc), ("mlp.c_proj", block.mlp.c_proj)]:
                # HF GPT-2 uses Conv1D, whose weight is stored [in, out]; transpose to the usual [out, in].
                W = conv.weight.detach().T.contiguous().half()
                k = int(W.numel() * s)
                if k:
                    idx = torch.topk(W.float().abs().flatten(), k, largest=False).indices
                    W.view(-1)[idx] = 0
                fb.write(W.numpy().tobytes())
                fm.write(f"h.{i}.{name} {W.shape[0]} {W.shape[1]} {offset}\n")
                offset += W.numel()
                total += W.numel()
                zeros += (W == 0).sum().item()
    print(f"{tag}: 48 matrices, {total / 1e6:.1f}M weights, {zeros / total:.2%} zeros, "
          f"{total * 2 / 1e6:.1f} MB as dense fp16")
