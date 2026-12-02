#!/usr/bin/env bash
# Downloads the full checkpoints needed for Wanda calibration into the default HF cache (all ungated, no token).
# Order matters: the link is ~2 MB/s, so small/most-needed first.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate py312 >/dev/null 2>&1
dl() { python -c "
from huggingface_hub import snapshot_download
import sys
p=snapshot_download(sys.argv[1], allow_patterns=sys.argv[2].split(','))
print('DONE', sys.argv[1], p, flush=True)
" "$1" "$2"; }
dl facebook/opt-1.3b "*.json,pytorch_model*.bin,merges.txt,vocab.json"
dl facebook/opt-6.7b "*.json,pytorch_model*.bin,merges.txt,vocab.json"
dl neuralmagic/Llama-2-7b-pruned50-retrained "*.json,*.safetensors,tokenizer.model"
dl Qwen/Qwen2.5-7B "*.json,*.safetensors,merges.txt,vocab.json"
