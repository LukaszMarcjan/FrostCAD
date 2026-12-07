"""Per-group evaluation of the expert banks for the article, in parallel.

Uses fepools.analysis.bank_policies (evaluate_pool, assemble, load_bank) unchanged and adds
per-product alarm rates of the five-family pool. One JSON per (benchmark, variant, offset).

    python paper/paper_numbers.py runs/bank OUT_DIR [workers]
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from fepools.analysis import bank_policies as bp

ROOT, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 5


def groups():
    g = {}
    for done in glob.glob(os.path.join(ROOT, "*", "*", "*", "offset_*", ".done")):
        path = os.path.dirname(done)
        bench, variant, family, off = path.rstrip("/").split("/")[-4:]
        g.setdefault((bench, variant, off), {})[family] = path
    return g


def per_product(pool, alpha=0.05):
    meta, ex = pool["meta"], pool["experts"]
    T = len(meta["concepts"])
    task, y, cal_task = meta["test_task"], meta["test_label"].astype(int), meta["cal_task"]
    S = np.stack([e["test_scores"] for e in ex])
    own_cal = [ex[k]["cal_scores"][cal_task == k] for k in range(T)]
    _, _, test_d = bp.descriptors(pool)
    fit_d, _, _ = bp.descriptors(pool)
    cent = bp.unit(np.stack([d.mean(axis=0) for d in fit_d]))
    domain = np.argmax(test_d @ cent.T, axis=1)
    idx = np.arange(S.shape[1])
    s_dom = S[domain, idx]
    thr_in = np.array([np.quantile(e["fit_scores"], 0.95) for e in ex])
    alarm_in = s_dom > thr_in[domain]
    p = np.array([bp.conformal_p(own_cal[k], s) for k, s in zip(domain, s_dom)])
    alarm_cf = p <= alpha
    rows = []
    for c in range(T):
        n = (task == c) & (y == 0)
        a = (task == c) & (y == 1)
        rows.append({
            "product": str(meta["concepts"][c]),
            "n_cal": int(len(own_cal[c])),
            "route_acc_normal": float((domain[n] == c).mean()) if n.any() else None,
            "route_acc_anomalous": float((domain[a] == c).mean()) if a.any() else None,
            "fpr_train_quantile": float(alarm_in[n].mean()) if n.any() else None,
            "fpr_conformal": float(alarm_cf[n].mean()) if n.any() else None,
            "recall_train_quantile": float(alarm_in[a].mean()) if a.any() else None,
            "recall_conformal": float(alarm_cf[a].mean()) if a.any() else None,
            "n_test_normal": int(n.sum()),
        })
    return rows


def work(item):
    (bench, variant, off), fams = item
    out_path = os.path.join(OUT, f"{bench}__{variant}__{off}.json")
    if os.path.exists(out_path):
        return out_path
    banks = {f: bp.load_bank(p) for f, p in fams.items()}
    banks = {f: b for f, b in banks.items() if b is not None}
    res = {"benchmark": bench, "variant": variant, "offset": off, "pools": {}}
    for pool_name in bp.POOL_ORDER + ["5-family"]:
        pool = bp.assemble(banks, pool_name)
        if pool is None:
            continue
        r = bp.evaluate_pool(pool, 0.05, 0.05, 16, np.random.default_rng(0))
        if pool_name in ("5-family", "padim", "patchcore"):
            r["per_product"] = per_product(pool)
        res["pools"][pool_name] = r
    tmp = out_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, out_path)
    return out_path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = sorted(groups().items(), key=lambda kv: (kv[0][1] != "resnet18", kv[0][0] != "mpdd", kv[0]))
    with Pool(WORKERS) as pool:
        for path in pool.imap_unordered(work, items):
            print("done", path, flush=True)
