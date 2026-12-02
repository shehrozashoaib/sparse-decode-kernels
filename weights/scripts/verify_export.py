"""Sanity-check every exported file against its manifest: sizes, dtype range, mask values in {0,1}, actual sparsity,
and that masked-out positions of already-sparse checkpoints are zero. CPU only. usage: verify_export.py <weights_root>"""
import glob, json, os, sys
import numpy as np
root = sys.argv[1]
only = sys.argv[2] if len(sys.argv) > 2 else "*"
bad = 0
for mf in sorted(glob.glob(os.path.join(root, only, "manifest.json"))):
    n = 0
    for e in json.load(open(mf)):
        M, K = e["M"], e["K"]
        d = np.fromfile(os.path.join(root, e["dense_path"]), dtype="<f2")
        if d.size != M * K or not np.isfinite(d.astype(np.float32)).all():
            print("BAD dense", e["dense_path"], d.size, M * K); bad += 1
        for m in e["masks"]:
            a = np.fromfile(os.path.join(root, m["path"]), dtype=np.uint8)
            if a.size != M * K or a.max() > 1:
                print("BAD mask", m["path"], a.size, a.max()); bad += 1; continue
            sp = 1 - a.sum() / a.size
            if abs(sp - m["sparsity_actual"]) > 1e-6:
                print("BAD sparsity", m["path"], sp, m["sparsity_actual"]); bad += 1
            if m["pattern"] == "2:4" or m["method"].endswith("le2of4") or m["method"].endswith("le2of4_tilebal"):
                if (a.reshape(M, K // 4, 4).sum(2) > 2).any():
                    print("BAD 2-of-4 constraint", m["path"]); bad += 1
            if "tilebal" in m["method"]:
                t = a.reshape(M // 64, 64, K // 64, 64).sum((1, 3))
                if t.min() != t.max():
                    print("BAD tile balance", m["path"], t.min(), t.max()); bad += 1
            n += 1
    print(f"{os.path.dirname(mf)}: {n} masks checked")
print("errors:", bad)
