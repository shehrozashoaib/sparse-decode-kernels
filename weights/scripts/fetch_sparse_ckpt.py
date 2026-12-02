"""Export the real SparseGPT masks of the NeuralMagic Llama-2-7b pruned{50,70}-retrained checkpoints.

Only the tensors of the selected blocks are fetched (HTTP range requests on the safetensors shards),
so this costs ~1.2 GB per checkpoint instead of 13.5 GB. CPU only, no GPU lock.
The 'dense' file is the checkpoint's (already sparse) weight converted bf16 -> fp16 (exact for these
magnitudes); the mask is (weight != 0) evaluated on the original bf16 values.

usage: python fetch_sparse_ckpt.py <repo> <model_tag> <out_root> [layers=0,16,31]
"""
import json, os, struct, sys, time
import numpy as np
import requests
import torch
from maskstats import write_dense, write_mask, mask_record, make_entry, save_manifest

LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def get(url, rng=None, tries=8):
    h = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    for t in range(tries):
        try:
            r = requests.get(url, headers=h, allow_redirects=True, timeout=120)
            if r.status_code in (200, 206):
                return r.content
            raise RuntimeError(f"status {r.status_code}")
        except Exception as e:  # noqa
            print("retry", t, url[-40:], e, flush=True)
            time.sleep(5 * (t + 1))
    raise RuntimeError("download failed " + url)


def get_range(url, start, end, chunk=64 << 20):
    """Stream a range in chunks (robust to slow links)."""
    buf = bytearray()
    pos = start
    while pos <= end:
        e = min(end, pos + chunk - 1)
        buf += get(url, (pos, e))
        pos = e + 1
    return bytes(buf)


def main():
    repo, tag, out_root = sys.argv[1], sys.argv[2], sys.argv[3]
    layers = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,16,31").split(",")]
    base = f"https://huggingface.co/{repo}/resolve/main/"
    cfg = json.loads(get(base + "config.json"))
    wm = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    headers = {}
    for f in sorted(set(wm.values())):
        n = struct.unpack("<Q", get(base + f, (0, 7))[:8])[0]
        headers[f] = (json.loads(get(base + f, (8, 8 + n - 1))), 8 + n)
    outdir = os.path.join(out_root, tag)
    os.makedirs(outdir, exist_ok=True)
    pct = str(int(round(100 * float(sys.argv[5])))) if len(sys.argv) > 5 else ("50" if "50" in repo else "70")
    method = "sparsegpt_retrained"  # NeuralMagic: SparseGPT one-shot + retraining; mask = (w != 0)
    entries = []
    for L in layers:
        for lin in LINEARS:
            key = f"model.layers.{L}.{lin}.weight"
            f = wm[key]
            hdr, off = headers[f]
            info = hdr[key]
            s, e = info["data_offsets"]
            t0 = time.time()
            raw = get_range(base + f, off + s, off + e - 1)
            W = torch.frombuffer(bytearray(raw), dtype=DT[info["dtype"]]).view(*info["shape"])
            M, K = W.shape
            lname = f"layer{L:02d}_{lin.split('.')[-1]}"
            dense_rel = f"{tag}/{lname}.dense.bin"
            write_dense(W, os.path.join(out_root, dense_rel))
            mask = (W != 0).to(torch.uint8)
            mrel = f"{tag}/{lname}.{method}.s{pct}.mask.bin"
            write_mask(mask, os.path.join(out_root, mrel))
            rec = mask_record(method, pct, mask, mrel)
            rec["source"] = repo
            entries.append(make_entry(tag, lname, key[:-7], M, K, dense_rel, [rec],
                                      {"hf_repo": repo, "src_dtype": info["dtype"], "num_hidden_layers": cfg["num_hidden_layers"]}))
            print(f"{lname} {M}x{K} sparsity={rec['sparsity_actual']:.4f} row_nnz_std={rec['row_nnz']['std']:.1f} "
                  f"tile64_zero={rec.get('tile64_zero_frac',0):.4f} g4>2={rec['group4_gt2_frac']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            save_manifest(entries, os.path.join(outdir, "manifest.json"))
    print("DONE", tag)


if __name__ == "__main__":
    main()
