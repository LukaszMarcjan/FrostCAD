"""Collect the per-group JSONs of paper_numbers.py into mean / sd tables (printed)."""
import collections
import glob
import json
import sys

import numpy as np

RES = sys.argv[1]
SHARED_BACKBONE_MB = 11.15  # ResNet-18 up to layer3, float32, one copy shared by all experts

data = collections.defaultdict(lambda: collections.defaultdict(list))  # (bench, variant) -> pool -> [dict]
for f in sorted(glob.glob(f"{RES}/*.json")):
    d = json.load(open(f))
    for pool, r in d["pools"].items():
        data[(d["benchmark"], d["variant"])][pool].append(r)


def ms(vals, nd=3):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f}±{v.std(ddof=1):.{nd}f}"


def get(rs, key):
    return [r.get(key, np.nan) for r in rs]


KEYS = [
    "img AUROC: task identity", "img AUROC: domain router", "img AUROC: score rule, in-sample z", "img AUROC: score rule, held-out z",
    "route acc normal: domain router", "route acc anomalous: domain router",
    "route acc normal: score rule, in-sample z", "route acc anomalous: score rule, in-sample z",
    "route acc normal: score rule, held-out z", "route acc anomalous: score rule, held-out z",
    "FPR mean: train-quantile", "FPR max: train-quantile", "share of products FPR<=0.08: train-quantile", "recall: train-quantile",
    "FPR mean: conformal", "FPR max: conformal", "share of products FPR<=0.08: conformal", "recall: conformal",
    "products with alpha unattainable", "held-out normals per product (min)",
    "pixel AUROC (own expert)", "BH pixel FDR on anomalous", "BH pixel recall", "BH any-pixel alarm on normals",
    "domain test: spawn correct", "domain test: update correct",
    "MB per expert", "ms per image: router + chosen expert", "ms per image: all experts (score rule)", "fit s per expert",
]
DELTA = [f"delta rule {c} d={d}: {w} correct" for c in ("in-sample", "held-out") for d in ("0", "0.5", "1", "2")
         for w in ("spawn", "update")]

for (bench, variant), pools in sorted(data.items()):
    names = [p for p in ["5-family", "padim", "patchcore", "cfa", "fastflow", "stfpm"] if p in pools]
    print(f"\n## {bench} / {variant}  seeds: " + ", ".join(f"{p}={len(pools[p])}" for p in names))
    for k in KEYS + DELTA:
        cells = []
        for p in names:
            vals = get(pools[p], k)
            if k == "MB per expert":
                vals = [v - SHARED_BACKBONE_MB for v in vals]
            cells.append(ms(vals, 1 if k.startswith(("MB", "ms", "fit", "products", "held-out normals")) else 3))
        print(f"{k:55s} " + " | ".join(f"{p}: {c}" for p, c in zip(names, cells)))
    # per-product alarm table of the five-family pool, averaged over seeds
    if "5-family" in pools and "per_product" in pools["5-family"][0]:
        prods = collections.defaultdict(list)
        for r in pools["5-family"]:
            for row in r["per_product"]:
                prods[row["product"]].append(row)
        print("  per product (5-family): n_cal | route normal/anom | FPR train-q / conformal | recall train-q / conformal")
        for name, rows in prods.items():
            g = lambda key: ms([x[key] for x in rows], 2)
            print(f"  {name:22s} {g('n_cal'):>9s} | {g('route_acc_normal')} / {g('route_acc_anomalous')} | "
                  f"{g('fpr_train_quantile')} / {g('fpr_conformal')} | {g('recall_train_quantile')} / {g('recall_conformal')}")
