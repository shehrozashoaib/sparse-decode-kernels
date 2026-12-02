"""Shared helpers: mask statistics, binary export, manifest entries.

Export format (the harness depends on it):
  <tag>/<layer>.dense.bin                 fp16 little-endian row-major, M x K, y = W x (HF Linear weight as stored: (out,in))
  <tag>/<layer>.<method>.s<pct>.mask.bin  uint8 row-major M x K, 1 = kept, 0 = pruned; pct in {50,60,70,80,90} or 24 (2:4)
  <tag>/manifest.json                     JSON list of entries (see make_entry)
"""
import json, os, sys
import numpy as np
import torch

TILE = 64


def nnz_stats(x: torch.Tensor):
    x = x.to(torch.float64)
    return {"min": int(x.min().item()), "max": int(x.max().item()),
            "mean": float(x.mean().item()), "std": float(x.std(unbiased=False).item())}


def mask_stats(mask: torch.Tensor):
    """mask: uint8/bool tensor (M, K) on CPU. Returns dict of kernel-relevant statistics."""
    m = mask.to(torch.int32)
    M, K = m.shape
    nnz = int(m.sum().item())
    out = {"nnz": nnz, "sparsity_actual": 1.0 - nnz / (M * K)}
    out["row_nnz"] = nnz_stats(m.sum(1))
    out["col_nnz"] = nnz_stats(m.sum(0))
    if M % TILE == 0 and K % TILE == 0:
        t = m.view(M // TILE, TILE, K // TILE, TILE).sum((1, 3))
        out["tile64_nnz"] = nnz_stats(t)
        out["tile64_zero_frac"] = float((t == 0).float().mean().item())
    if M % 16 == 0 and K % 16 == 0:
        t = m.view(M // 16, 16, K // 16, 16).sum((1, 3))
        out["tile16_nnz"] = nnz_stats(t)
        out["tile16_zero_frac"] = float((t == 0).float().mean().item())
    if K % 4 == 0:
        g = m.view(M, K // 4, 4).sum(2)
        hist = torch.bincount(g.flatten(), minlength=5)[:5]
        out["group4_hist"] = [int(v) for v in hist]
        out["group4_gt2_frac"] = float((hist[3] + hist[4]).item() / g.numel())
    # 1x32 strips along K (one warp's worth of consecutive k): useful for row-segment formats
    if K % 32 == 0:
        s = m.view(M, K // 32, 32).sum(2)
        out["strip32_nnz"] = nnz_stats(s)
        out["strip32_zero_frac"] = float((s == 0).float().mean().item())
    return out


def write_dense(W: torch.Tensor, path: str):
    """W: (M, K) any float dtype -> fp16 little-endian row-major."""
    a = W.detach().to("cpu", torch.float16).contiguous().numpy()
    if sys.byteorder != "little":
        a = a.byteswap()
    a.tofile(path)


def write_mask(mask: torch.Tensor, path: str):
    mask.detach().to("cpu", torch.uint8).contiguous().numpy().tofile(path)


def mask_record(method, target_pct, mask, path_rel):
    st = mask_stats(mask)
    rec = {"method": method,
           "sparsity_target": 0.5 if target_pct == "24" else int(target_pct) / 100.0,
           "pattern": "2:4" if target_pct == "24" else "unstructured",
           "sparsity_actual": st.pop("sparsity_actual"),
           "path": path_rel}
    rec.update(st)
    return rec


def make_entry(model_tag, layer_name, hf_module, M, K, dense_rel, masks, extra=None):
    e = {"model": model_tag, "layer_name": layer_name, "hf_module": hf_module,
         "M": int(M), "K": int(K), "dense_path": dense_rel, "dense_dtype": "fp16",
         "layout": "row-major W[m][k], y = W x", "masks": masks}
    if extra:
        e.update(extra)
    return e


def save_manifest(entries, path):
    with open(path, "w") as f:
        json.dump(entries, f, indent=1)


# ---- pruning criteria (all operate on a (M, K) float32 tensor of importance scores) ----

def topk_rows_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Keep the top (1-sparsity) fraction of entries in each row (comparison group = output row)."""
    M, K = score.shape
    n_prune = int(round(K * sparsity))
    idx = torch.argsort(score, dim=1)            # ascending
    mask = torch.ones_like(score, dtype=torch.uint8)
    mask.scatter_(1, idx[:, :n_prune], 0)
    return mask


def global_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Keep the top (1-sparsity) fraction of entries across the whole matrix."""
    n_keep = score.numel() - int(round(score.numel() * sparsity))
    thr = torch.topk(score.flatten(), n_keep, largest=True).values.min()
    return (score >= thr).to(torch.uint8)


def n_m_mask(score: torch.Tensor, n=2, m=4) -> torch.Tensor:
    """Keep the n largest of each group of m consecutive k (along the K axis)."""
    M, K = score.shape
    g = score.view(M, K // m, m)
    idx = torch.argsort(g, dim=2, descending=True)[:, :, :n]
    mask = torch.zeros_like(g, dtype=torch.uint8)
    mask.scatter_(2, idx, 1)
    return mask.view(M, K)


# ---- pattern-constrained Wanda variants (orchestrator extension) ----
NEG = -float("inf")


def le2of4_candidates(score: torch.Tensor, m=4, n=2) -> torch.Tensor:
    """Scores with everything but the top-n of each aligned group of m consecutive k set to -inf."""
    M, K = score.shape
    g = score.view(M, K // m, m)
    idx = torch.argsort(g, dim=2, descending=True)[:, :, n:]      # the m-n smallest of each group
    cand = g.clone()
    cand.scatter_(2, idx, NEG)
    return cand.view(M, K)


def le2of4_rows_mask(score: torch.Tensor, sparsity: float) -> torch.Tensor:
    """<= 2 nonzeros per aligned group of 4 along k, equal nnz per row = round(K(1-s)); greedy by score.
    Greedy row top-k under a per-group cap == top-k among the per-group top-2 candidates. Needs s >= 0.5."""
    M, K = score.shape
    assert sparsity >= 0.5 - 1e-9, "<=2-of-4 is infeasible below 50% sparsity"
    return topk_rows_mask(le2of4_candidates(score), sparsity)


def _tiles(x: torch.Tensor, tile: int):
    M, K = x.shape
    return x.view(M // tile, tile, K // tile, tile).permute(0, 2, 1, 3).reshape(M // tile, K // tile, tile * tile)


def _untile(t: torch.Tensor, M: int, K: int, tile: int):
    return t.view(M // tile, K // tile, tile, tile).permute(0, 2, 1, 3).reshape(M, K)


def tile_balanced_mask(score: torch.Tensor, sparsity: float, tile: int = 64, le2of4: bool = False) -> torch.Tensor:
    """Every tile x tile block keeps exactly round(tile*tile*(1-s)) entries, the top ones by score within the tile.
    With le2of4=True the candidates are first restricted to the top-2 of each aligned group of 4 along k
    (groups never straddle a tile boundary since tile % 4 == 0), so the result satisfies both constraints."""
    M, K = score.shape
    assert M % tile == 0 and K % tile == 0
    s = le2of4_candidates(score) if le2of4 else score
    t = _tiles(s, tile)
    n_keep = int(round(tile * tile * (1 - sparsity)))
    if le2of4:
        assert n_keep <= tile * tile // 2
    idx = torch.topk(t, n_keep, dim=2, largest=True).indices
    mask = torch.zeros_like(t, dtype=torch.uint8)
    mask.scatter_(2, idx, 1)
    return _untile(mask, M, K, tile)


def displaced_frac(mask: torch.Tensor, ref: torch.Tensor) -> float:
    """Fraction of ref's kept set that is not kept in mask (how many weights the constraint moved)."""
    kept_ref = ref.bool()
    moved = (kept_ref & ~mask.bool()).sum().item()
    return moved / max(1, kept_ref.sum().item())


def build_mask(method: str, score_wanda: torch.Tensor, absW: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Dispatch used by both the exporter and the whole-model perplexity runner (same code path)."""
    if method == "dense":
        return torch.ones_like(absW, dtype=torch.uint8)
    if method == "wanda":                 # == wanda_rowbal: per-output-row top-k, equal nnz per row
        return topk_rows_mask(score_wanda, sparsity)
    if method == "wanda_le2of4":
        return le2of4_rows_mask(score_wanda, sparsity)
    if method == "wanda_tilebal":
        return tile_balanced_mask(score_wanda, sparsity, 64, False)
    if method == "wanda_le2of4_tilebal":
        return tile_balanced_mask(score_wanda, sparsity, 64, True)
    if method == "wanda_2of4":
        return n_m_mask(score_wanda)
    if method == "magnitude_2of4":
        return n_m_mask(absW)
    if method == "magnitude_layer":
        return global_mask(absW, sparsity)
    if method == "magnitude_row":
        return topk_rows_mask(absW, sparsity)
    raise ValueError(method)
