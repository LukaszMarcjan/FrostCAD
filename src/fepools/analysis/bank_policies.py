"""Evaluate routing, calibration, alarm and growth policies offline on expert banks.

Additive module. Reads the banks written by ``scripts/run_expert_bank.py``
(``<root>/<benchmark>/<backbone>/<family>/offset_<k>/``) and assembles pools from
them: one family for every task (homogeneous) and the five families round-robin
in pool order (padim, patchcore, cfa, fastflow, stfpm). Experts are frozen and
trained independently, so a pool is just a choice of which bank supplies the
expert of each task.

For every benchmark, pool and seed it reports:

* image AUROC (per test category, then averaged) and routing accuracy split by
  label for: task-identity routing (reference), the domain router (nearest
  centroid of ImageNet-normalised ResNet-18 descriptors of the fit images), and
  the score rule (argmin z) with in-sample and with held-out calibration;
* alarm thresholds under domain routing: the current train-quantile threshold
  (0.95 quantile of the expert's own fit scores) against a split-conformal
  threshold on held-out normals at alpha; realised false-alarm rate per product
  and recall;
* pixel level under domain routing: pixel AUROC of the expert's own maps, and a
  Benjamini-Hochberg mask from pixel p-values against the held-out normal maps:
  realised pixel FDR on anomalous images, pixel recall, and the share of normal
  images with any flagged pixel;
* growth decisions in a 1xN stream (every new task should spawn) and for a
  returning product (its held-out normals should go to its own expert): the
  delta rule (min over experts of mean z <= delta) with in-sample and
  held-out calibration, against a domain test on descriptor chunks;
* bytes kept per expert and fit time.

Usage::

    python -m fepools.analysis.bank_policies --root runs/bank --out reports/bank_summary.md
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import statistics
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

POOL_ORDER = ["padim", "patchcore", "cfa", "fastflow", "stfpm"]
DELTAS = (0.0, 0.5, 1.0, 2.0)


# ---------------------------------------------------------------- loading

def load_bank(path: str) -> Optional[dict]:
    if not os.path.exists(os.path.join(path, ".done")):
        return None
    meta = dict(np.load(os.path.join(path, "meta.npz")))
    feats = dict(np.load(os.path.join(path, "features.npz")))
    experts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(path, "expert_*.npz")))]
    t = len(meta["concepts"])
    if len(experts) != t:
        return None
    meta["fit_idx"] = [meta[f"fit_idx_{i}"] for i in range(t)]
    meta["cal_idx"] = [meta[f"cal_idx_{i}"] for i in range(t)]
    return {"meta": meta, "feats": feats, "experts": experts}


def discover(root: str) -> Dict[tuple, Dict[str, dict]]:
    """{(benchmark, backbone, offset): {family: bank}}"""
    out: Dict[tuple, Dict[str, dict]] = collections.defaultdict(dict)
    for done in glob.glob(os.path.join(root, "*", "*", "*", "offset_*", ".done")):
        path = os.path.dirname(done)
        parts = path.rstrip("/").split("/")
        bench, backbone, family, off = parts[-4], parts[-3], parts[-2], parts[-1]
        bank = load_bank(path)
        if bank is not None:
            out[(bench, backbone, off)][family] = bank
    return out


def assemble(banks: Dict[str, dict], pool: str) -> Optional[dict]:
    """Expert t comes from the bank of family pool[t] (one family or round-robin)."""
    t_count = len(next(iter(banks.values()))["meta"]["concepts"])
    if pool == "5-family":
        fams = [POOL_ORDER[t % len(POOL_ORDER)] for t in range(t_count)]
    else:
        fams = [pool] * t_count
    if any(f not in banks for f in fams):
        return None
    ref = banks[fams[0]]["meta"]
    for f in set(fams):
        m = banks[f]["meta"]
        if not (np.array_equal(m["test_label"], ref["test_label"]) and np.array_equal(m["cal_task"], ref["cal_task"])):
            raise RuntimeError(f"banks of {fams[0]} and {f} do not share the split; different seeds?")
    ex = [banks[f]["experts"][t] for t, f in enumerate(fams)]
    return {"meta": ref, "feats": banks[fams[0]]["feats"], "experts": ex, "families": fams}


# ---------------------------------------------------------------- pieces

def mean_auroc(task: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    vals = [roc_auc_score(y[task == c], s[task == c]) for c in np.unique(task)
            if len(np.unique(y[task == c])) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def routing_acc(chosen: np.ndarray, task: np.ndarray, y: np.ndarray):
    ok = chosen == task
    return float(ok[y == 0].mean()), float(ok[y == 1].mean()) if (y == 1).any() else float("nan")


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def descriptors(pool: dict):
    """Fit-image descriptors per task (router memory) and held-out ones (growth)."""
    meta, feats = pool["meta"], pool["feats"]
    train, train_task = unit(feats["train"]), feats["train_task"]
    fit_d, cal_d = [], []
    for t in range(len(meta["concepts"])):
        own = train[train_task == t]
        fit_d.append(own[meta["fit_idx"][t]])
        cal_d.append(own[meta["cal_idx"][t]])
    return fit_d, cal_d, unit(feats["test"])


def conformal_p(cal: np.ndarray, s: np.ndarray) -> np.ndarray:
    srt = np.sort(cal)
    return (1 + len(srt) - np.searchsorted(srt, s, side="left")) / (len(srt) + 1)


# ---------------------------------------------------------------- evaluation

def evaluate_pool(pool: dict, alpha: float, fdr_q: float, chunk: int, rng: np.random.Generator) -> dict:
    meta, ex = pool["meta"], pool["experts"]
    T = len(meta["concepts"])
    task, y = meta["test_task"], meta["test_label"].astype(int)
    cal_task = meta["cal_task"]
    S = np.stack([e["test_scores"] for e in ex])                      # T x N
    own_cal = [ex[k]["cal_scores"][cal_task == k] for k in range(T)]
    mu_in = np.array([e["fit_scores"].mean() for e in ex]); sd_in = np.array([e["fit_scores"].std() + 1e-8 for e in ex])
    mu_ho = np.array([c.mean() for c in own_cal]); sd_ho = np.array([c.std() + 1e-8 for c in own_cal])
    Z_in = (S - mu_in[:, None]) / sd_in[:, None]
    Z_ho = (S - mu_ho[:, None]) / sd_ho[:, None]
    idx = np.arange(S.shape[1])

    fit_d, cal_d, test_d = descriptors(pool)
    cent = unit(np.stack([d.mean(axis=0) for d in fit_d]))
    domain = np.argmax(test_d @ cent.T, axis=1)

    r: Dict[str, float] = {}
    for name, chosen, Z in (("task identity", task, Z_ho), ("domain router", domain, Z_ho),
                            ("score rule, in-sample z", Z_in.argmin(0), Z_in),
                            ("score rule, held-out z", Z_ho.argmin(0), Z_ho)):
        r[f"img AUROC: {name}"] = mean_auroc(task, y, Z[chosen, idx])
        n_acc, a_acc = routing_acc(chosen, task, y)
        r[f"route acc normal: {name}"], r[f"route acc anomalous: {name}"] = n_acc, a_acc

    # alarms under domain routing, per product
    thr_in = np.array([np.quantile(e["fit_scores"], 0.95) for e in ex])
    s_dom = S[domain, idx]
    alarm_in = s_dom > thr_in[domain]
    p_dom = np.array([conformal_p(own_cal[k], s) for k, s in zip(domain, s_dom)])
    alarm_cf = p_dom <= alpha
    # The smallest conformal p-value is 1/(n+1): with fewer than 1/alpha - 1 held-out
    # normals the product can never alarm at alpha.
    n_cal = np.array([len(c) for c in own_cal])
    r["products with alpha unattainable"] = float((1.0 / (n_cal + 1) > alpha).sum())
    r["held-out normals per product (min)"] = float(n_cal.min())
    for name, alarm in (("train-quantile", alarm_in), ("conformal", alarm_cf)):
        fpr = np.array([alarm[(task == c) & (y == 0)].mean() for c in range(T) if ((task == c) & (y == 0)).any()])
        rec = np.array([alarm[(task == c) & (y == 1)].mean() for c in range(T) if ((task == c) & (y == 1)).any()])
        r[f"FPR mean: {name}"] = float(fpr.mean())
        r[f"FPR max: {name}"] = float(fpr.max())
        r[f"share of products FPR<=0.08: {name}"] = float((fpr <= 0.08).mean())
        r[f"recall: {name}"] = float(rec.mean()) if len(rec) else float("nan")

    # pixels: own maps of each category (domain routing is near perfect; maps exist only for own category)
    masks, has_mask = meta["test_masks"] > 0, meta["test_has_mask"]
    pix_auc, fdr, rec_px, normal_hit = [], [], [], []
    for c in range(T):
        sel = np.where((task == c) & has_mask)[0]
        own_all = np.where(task == c)[0]
        maps = ex[c]["test_maps_own"].astype(np.float32)          # in order of task == c
        pos = np.searchsorted(own_all, sel)
        m, g, yy = maps[pos], masks[sel], y[sel]
        if g.any() and (~g).any():
            pix_auc.append(roc_auc_score(g.reshape(-1), m.reshape(-1)))
        cal_px = np.sort(ex[c]["cal_maps_own"].astype(np.float32).reshape(-1))
        for mi, gi, yi in zip(m, g, yy):
            p = (1 + len(cal_px) - np.searchsorted(cal_px, mi.reshape(-1), side="left")) / (len(cal_px) + 1)
            order = np.sort(p)
            ok = order <= fdr_q * np.arange(1, len(order) + 1) / len(order)
            cut = order[np.max(np.where(ok)[0])] if ok.any() else -1.0
            flag = p <= cut
            if yi == 0:
                normal_hit.append(bool(flag.any()))
            elif flag.any():
                gt = gi.reshape(-1)
                fdr.append(float((flag & ~gt).sum() / flag.sum()))
                rec_px.append(float((flag & gt).sum() / max(gt.sum(), 1)))
            else:
                fdr.append(0.0); rec_px.append(0.0)
    r["pixel AUROC (own expert)"] = float(np.mean(pix_auc)) if pix_auc else float("nan")
    r["BH pixel FDR on anomalous"] = float(np.mean(fdr)) if fdr else float("nan")
    r["BH pixel recall"] = float(np.mean(rec_px)) if rec_px else float("nan")
    r["BH any-pixel alarm on normals"] = float(np.mean(normal_hit)) if normal_hit else float("nan")

    # growth: new task t (1xN) should spawn; a returning chunk of task t should update expert t
    def delta_stats(chunk_scores_by_expert, upto, mu, sd):
        return np.array([(chunk_scores_by_expert[k].mean() - mu[k]) / sd[k] for k in range(upto)])

    for cal_name, mu, sd in (("in-sample", mu_in, sd_in), ("held-out", mu_ho, sd_ho)):
        for d in DELTAS:
            spawn_ok, upd_ok = [], []
            for t in range(1, T):
                ch = rng.choice(np.where(cal_task == t)[0], size=min(chunk, (cal_task == t).sum()), replace=False)
                st = delta_stats([ex[k]["cal_scores"][ch] for k in range(T)], t, mu, sd)
                spawn_ok.append(bool(st.min() > d))
            for t in range(T):
                ch = rng.choice(np.where(cal_task == t)[0], size=min(chunk, (cal_task == t).sum()), replace=False)
                st = delta_stats([ex[k]["cal_scores"][ch] for k in range(T)], T, mu, sd)
                upd_ok.append(bool(st.min() <= d and st.argmin() == t))
            r[f"delta rule {cal_name} d={d:g}: spawn correct"] = float(np.mean(spawn_ok))
            r[f"delta rule {cal_name} d={d:g}: update correct"] = float(np.mean(upd_ok))

    # domain test: chunk-centroid cosine distance vs a null of the expert's own fit chunks
    def chunk_dist(x, c):
        return float(1.0 - unit(x.mean(axis=0, keepdims=True))[0] @ c)
    # Null: a chunk of the expert's own fit images against the centroid of the rest of
    # them (cross-fitted, so the chunk is not part of its own reference).
    null_thr = []
    for k in range(T):
        dk = fit_d[k]
        size = min(chunk, max(1, len(dk) // 2))
        nulls = []
        for _ in range(200):
            pick = np.zeros(len(dk), dtype=bool)
            pick[rng.choice(len(dk), size=size, replace=False)] = True
            nulls.append(chunk_dist(dk[pick], unit(dk[~pick].mean(axis=0, keepdims=True))[0]))
        null_thr.append(2.0 * np.quantile(nulls, 0.99))
    null_thr = np.array(null_thr)
    spawn_ok, upd_ok = [], []
    for t in range(1, T):
        ch = cal_d[t][rng.choice(len(cal_d[t]), size=min(chunk, len(cal_d[t])), replace=False)]
        dist = np.array([chunk_dist(ch, cent[k]) for k in range(t)])
        spawn_ok.append(bool((dist > null_thr[:t]).all()))
    for t in range(T):
        ch = cal_d[t][rng.choice(len(cal_d[t]), size=min(chunk, len(cal_d[t])), replace=False)]
        dist = np.array([chunk_dist(ch, cent[k]) for k in range(T)])
        accept = dist <= null_thr
        upd_ok.append(bool(accept[t] and np.argmin(dist) == t))
    r["domain test: spawn correct"] = float(np.mean(spawn_ok)) if spawn_ok else float("nan")
    r["domain test: update correct"] = float(np.mean(upd_ok))

    r["MB per expert"] = float(np.mean([e["state_bytes"] for e in ex]) / 1e6)
    r["KB router per task (centroid)"] = float(cent.shape[1] * 4 / 1e3)
    r["fit s per expert"] = float(np.mean([e["fit_seconds"] for e in ex]))
    if all("test_seconds_per_image" in e for e in ex):
        lat = np.array([float(e["test_seconds_per_image"]) for e in ex])
        feat_s = float(pool["feats"]["seconds_per_image"]) if "seconds_per_image" in pool["feats"] else 0.0
        r["ms per image: router + chosen expert"] = 1000 * (feat_s + lat.mean())
        r["ms per image: all experts (score rule)"] = 1000 * lat.sum()
    if all("state_bytes_without_frozen" in e for e in ex):
        r["MB per expert without frozen backbone"] = float(np.mean([e["state_bytes_without_frozen"] for e in ex]) / 1e6)
    return r


# ---------------------------------------------------------------- update vs duplicate

def halves_summary(root: str) -> List[str]:
    """Criterion (c): one expert on both halves (update) vs two experts, one per half
    (duplicate). Own test images only; held-out calibration of each expert."""
    rows = collections.defaultdict(list)
    for done in glob.glob(os.path.join(root, "*", "*", "*", "offset_*", ".done_halves")):
        path = os.path.dirname(done)
        bench, backbone, family = path.rstrip("/").split("/")[-4:-1]
        if not os.path.exists(os.path.join(path, ".done")):
            continue
        meta = np.load(os.path.join(path, "meta.npz"))
        task, y, cal_task = meta["test_task"], meta["test_label"].astype(int), meta["cal_task"]
        for hp in sorted(glob.glob(os.path.join(path, "halves_*.npz"))):
            t = int(os.path.basename(hp)[7:9])
            h = np.load(hp)
            full = np.load(os.path.join(path, f"expert_{t:02d}.npz"))
            yy = y[task == t]
            if len(np.unique(yy)) < 2:
                continue
            upd = full["test_scores"][task == t]
            za = (h["A_test_scores"] - h["A_cal_scores"].mean()) / (h["A_cal_scores"].std() + 1e-8)
            zb = (h["B_test_scores"] - h["B_cal_scores"].mean()) / (h["B_cal_scores"].std() + 1e-8)
            key_full = "state_bytes_without_frozen" if "state_bytes_without_frozen" in full.files else "state_bytes"
            key_half = "_state_bytes_without_frozen" if "A_state_bytes_without_frozen" in h.files else "_state_bytes"
            b_upd = float(full[key_full])
            b_dup = float(h["A" + key_half] + h["B" + key_half])
            a_upd = roc_auc_score(yy, upd)
            a_min = roc_auc_score(yy, np.minimum(za, zb))
            a_rand = 0.5 * (roc_auc_score(yy, za) + roc_auc_score(yy, zb))
            rows[(bench, backbone, family)].append((a_upd, a_min, a_rand, b_upd / max(b_dup, 1.0)))
    if not rows:
        return []
    out = ["## Update vs duplicate (criterion c)", "",
           "Update: one expert fitted on both halves of a product's data. Duplicate: one expert per half; "
           "'min z' takes the lower held-out z of the two, 'one half' is the mean AUROC of the halves alone. "
           "Pass: update AUROC >= duplicate (best of the two) - 0.005 at <= 60% of the duplicate's bytes "
           "(bytes without the frozen backbone where recorded).", "",
           "| benchmark | family | n | AUROC update | AUROC dup (min z) | AUROC one half | bytes update / dup | pass |",
           "|---|---|---|---|---|---|---|---|"]
    for (bench, backbone, family), r in sorted(rows.items()):
        a = np.array(r)
        best_dup = np.maximum(a[:, 1], a[:, 2])
        passed = ((a[:, 0] >= best_dup - 0.005) & (a[:, 3] <= 0.6)).mean()
        out.append(f"| {bench} ({backbone}) | {family} | {len(a)} | {a[:, 0].mean():.3f} | {a[:, 1].mean():.3f} | "
                   f"{a[:, 2].mean():.3f} | {a[:, 3].mean():.2f} | {passed:.0%} |")
    return out + [""]


# ---------------------------------------------------------------- router ablation

def _auroc_of_choice(pool: dict, chosen: np.ndarray) -> float:
    meta, ex = pool["meta"], pool["experts"]
    T, cal_task = len(meta["concepts"]), meta["cal_task"]
    S = np.stack([e["test_scores"] for e in ex])
    if S.shape[1] != len(chosen):
        return float("nan")
    mu = np.array([ex[k]["cal_scores"][cal_task == k].mean() for k in range(T)])
    sd = np.array([ex[k]["cal_scores"][cal_task == k].std() + 1e-8 for k in range(T)])
    Z = (S - mu[:, None]) / sd[:, None]
    return mean_auroc(meta["test_task"], meta["test_label"].astype(int), Z[chosen, np.arange(len(chosen))])


def router_summary(root: str, found: Optional[Dict[tuple, Dict[str, dict]]] = None) -> List[str]:
    files = sorted(glob.glob(os.path.join(root, "*.json")))
    if not files:
        return []
    groups = collections.defaultdict(list)
    for f in files:
        with open(f) as fh:
            d = __import__("json").load(fh)
        # Banks that finished after the ablation job: compute AUROC from the saved decisions now.
        chosen_path = f[:-len(".json")] + ".chosen.npz"
        banks = (found or {}).get((d["benchmarks"][0], "resnet18", f"offset_{d['seed_offset']}"))
        if len(d["benchmarks"]) == 1 and banks and os.path.exists(chosen_path):
            ch = np.load(chosen_path, allow_pickle=True)
            for pool_name in POOL_ORDER + ["5-family"]:
                pool = assemble(banks, pool_name)
                if pool is None:
                    continue
                for n, entry in d["routers"].items():
                    if pool_name not in entry.get("auroc", {}):
                        entry.setdefault("auroc", {})[pool_name] = _auroc_of_choice(pool, ch[f"router::{n}"])
                d.setdefault("task_identity_auroc", {}).setdefault(pool_name, _auroc_of_choice(pool, ch["task"]))
        groups[("+".join(d["benchmarks"]), d["backbone"])].append(d)
    out = ["## Router ablation", "",
           "Routing accuracy on normal / anomalous test images and image AUROC of the 5-family pool "
           "(ResNet-18 expert banks, held-out z of the chosen expert), mean over seeds.", ""]
    for (bench, backbone), ds in sorted(groups.items()):
        out += [f"### {bench}, router features {backbone} (seeds: {len(ds)})", "",
                "| router | acc normal | acc anomalous | AUROC 5-family | AUROC CFA-only | wrong benchmark |",
                "|---|---|---|---|---|---|"]
        names = list(ds[0]["routers"].keys())
        for n in names:
            vals = [d["routers"][n] for d in ds]
            def m(key, sub=None):
                xs = [(v[key] if sub is None else v[key].get(sub)) for v in vals]
                xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
                return f"{np.mean(xs):.3f}" if xs else "-"
            out.append(f"| {n} | {m('acc_normal')} | {m('acc_anomalous')} | {m('auroc', '5-family')} | "
                       f"{m('auroc', 'cfa')} | {m('wrong_benchmark_share')} |")
        tir = [d.get("task_identity_auroc", {}) for d in ds]
        if any(tir):
            out.append(f"| task identity (reference) | 1.000 | 1.000 | "
                       f"{np.mean([t['5-family'] for t in tir if '5-family' in t]) if any('5-family' in t for t in tir) else float('nan'):.3f} | "
                       f"{np.mean([t['cfa'] for t in tir if 'cfa' in t]) if any('cfa' in t for t in tir) else float('nan'):.3f} | - |")
        out.append("")
    return out


# ---------------------------------------------------------------- report

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="runs/bank")
    ap.add_argument("--out", default=None, help="write a Markdown report here")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=16, help="images per growth decision chunk")
    ap.add_argument("--router-root", default="runs/router_ablation", help="JSONs of run_router_ablation.py")
    args = ap.parse_args()

    found = discover(args.root)
    if not found:
        raise SystemExit(f"no complete banks under {args.root}")
    results: Dict[tuple, List[dict]] = collections.defaultdict(list)
    seeds: Dict[tuple, List[str]] = collections.defaultdict(list)
    for (bench, backbone, off), banks in sorted(found.items()):
        for pool_name in POOL_ORDER + ["5-family"]:
            pool = assemble(banks, pool_name)
            if pool is None:
                continue
            rng = np.random.default_rng(0)
            results[(bench, backbone, pool_name)].append(evaluate_pool(pool, args.alpha, args.fdr, args.chunk, rng))
            seeds[(bench, backbone, pool_name)].append(off)

    lines = [f"# Expert-bank policies (alpha={args.alpha}, BH q={args.fdr}, chunk={args.chunk})", ""]
    # one table per benchmark and backbone/variant (e.g. resnet18, wide_resnet50_2, resnet18_contam0.05)
    for bench, backbone in sorted({(k[0], k[1]) for k in results}):
        keys = [k for k in results if k[0] == bench and k[1] == backbone]
        pools = [k[2] for k in sorted(keys, key=lambda k: (POOL_ORDER + ["5-family"]).index(k[2]))]
        metrics = list(results[keys[0]][0].keys())
        lines += [f"## {bench} ({backbone})", "",
                  "| metric | " + " | ".join(f"{p} (n={len(seeds[(bench, backbone, p)])})" for p in pools) + " |",
                  "|---|" + "---|" * len(pools)]
        for m in metrics:
            cells = []
            for p in pools:
                vals = [r[m] for r in results[(bench, backbone, p)] if not np.isnan(r[m])]
                if not vals:
                    cells.append("-")
                elif len(vals) == 1:
                    cells.append(f"{vals[0]:.3f}")
                else:
                    cells.append(f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += halves_summary(args.root)
    lines += router_summary(args.router_root, found)
    text = "\n".join(lines)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
