"""Aggregate the per-model manifests into the two top-level manifests the harness reads (harness/sweep.py load_manifest):
  weights/manifest.json      one mask per (layer, sparsity): the primary unstructured method (wanda, or sparsegpt_retrained for
                             the NeuralMagic checkpoints) at 50..90% plus magnitude 2:4 labelled sparsity 0.5 under model
                             "<tag>:2of4" so it does not collide with the 50% unstructured mask.
  weights/manifest_all.json  every mask; the model field is "<tag>:<method>" so CSV rows stay disambiguated.
Entries: {model, layer, M, K, dense, masks:[{sparsity, path, method}]}; paths relative to weights/.
"""
import glob, json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PRIMARY = ("wanda", "sparsegpt_retrained")
primary, every = [], []
for mf in sorted(glob.glob(os.path.join(root, "*", "manifest.json"))):
    tag = os.path.basename(os.path.dirname(mf))
    for e in json.load(open(mf)):
        base = dict(layer=e["layer_name"], M=e["M"], K=e["K"], dense=e["dense_path"])
        bym = {}
        for m in e["masks"]:
            bym.setdefault(m["method"], []).append({"sparsity": m["sparsity_target"], "path": m["path"], "method": m["method"],
                                                     "pattern": m["pattern"], "sparsity_actual": round(m["sparsity_actual"], 5)})
        for method, ms in bym.items():
            every.append(dict(model=f"{tag}:{method}", **base, masks=ms))
        prim = [m for meth in PRIMARY for m in bym.get(meth, [])]
        if prim:
            primary.append(dict(model=tag, **base, masks=prim))
        if "magnitude_2of4" in bym:
            primary.append(dict(model=f"{tag}:2of4", **base, masks=bym["magnitude_2of4"]))
json.dump(primary, open(os.path.join(root, "manifest.json"), "w"), indent=1)
json.dump(every, open(os.path.join(root, "manifest_all.json"), "w"), indent=1)
print(f"manifest.json: {len(primary)} entries, {sum(len(e['masks']) for e in primary)} masks; "
      f"manifest_all.json: {len(every)} entries, {sum(len(e['masks']) for e in every)} masks")
