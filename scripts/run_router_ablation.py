"""Router ablation: which domain classifier routes test images, and what it costs.

Additive script. For one benchmark (or several, as one cross-dataset stream of
tasks) and one seed it extracts pooled descriptors of every image with a chosen
backbone, builds routers from the fit split of each task (the same split as the
expert bank, so no router sees the held-out normals or any test image), and
reports test routing accuracy split by label. When expert banks of the same
benchmark and seed exist, it also reports image AUROC of every pool under every
router (held-out-calibrated score of the chosen expert, per category, averaged).

Routers (B = descriptor budget per task):
  centroid            cosine to the mean fit descriptor of each task
  1nn                 cosine nearest neighbour among B descriptors per task
  lda                 shrinkage LDA on B descriptors per task
  logreg              multinomial logistic regression on B descriptors per task
  logreg+defects      same, the task's synthetic defects added to its class
  gate as in article  per-task logistic heads, raw 0-255 input (no ImageNet
                      normalisation), negatives from EARLIER tasks only, positives
                      = normals + synthetic defects; argmax over heads
  gate, input fixed   the same heads on normalised input
  gate, heads fixed   one-vs-rest heads (negatives from all other tasks), raw input

    python scripts/run_router_ablation.py --benchmarks mpdd --seed-offset 0 \\
        --backbone resnet18 --bank-root runs/bank --output runs/router_ablation/mpdd_resnet18_offset_0.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np

logger = logging.getLogger("router_ablation")


def _load_module(filename: str, alias: str):
    path = pathlib.Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_module("run_continual_visual_ad.py", "fepools_visual_runner_base_router")
POOL_RESIZE = _BASE.MODEL_SPECS["padim"].default_resize
POOL_ORDER = ["padim", "patchcore", "cfa", "fastflow", "stfpm"]
STAGES = {"resnet18": ("layer1", "layer2", "layer3", "layer4"),
          "resnet50": ("layer1", "layer2", "layer3", "layer4"),
          "wide_resnet50_2": ("layer1", "layer2", "layer3", "layer4")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmarks", nargs="+", required=True)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--master-seed", type=int, default=123)
    p.add_argument("--backbone", default="resnet18", choices=sorted(STAGES))
    p.add_argument("--holdout-fraction", type=float, default=0.2)
    p.add_argument("--budget", type=int, default=256, help="descriptors per task for 1nn / lda / logreg")
    p.add_argument("--defects-per-task", type=int, default=32)
    p.add_argument("--bank-root", default=None, help="expert banks (ResNet-18 experts) for image AUROC")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--output", required=True)
    return p.parse_args()


def extractor(name: str, device: str):
    import torch
    import torchvision

    weights = {"resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
               "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V1,
               "wide_resnet50_2": torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1}[name]
    net = getattr(torchvision.models, name)(weights=weights).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def run(images: np.ndarray, normalise: bool, batch: int = 64) -> np.ndarray:
        import torch.nn.functional as F

        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                x = torch.from_numpy(np.asarray(images[i:i + batch], dtype=np.float32)).to(device)
                if x.shape[-1] == 3:
                    x = x.permute(0, 3, 1, 2)
                if normalise:
                    if float(x.max()) > 1.0:
                        x = x / 255.0
                    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
                    x = (x - mean) / std
                x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
                pooled = []
                for stage in STAGES[name]:
                    x = getattr(net, stage)(x)
                    pooled.append(x.mean(dim=(2, 3)))
                out.append(torch.cat(pooled, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    return run


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_benchmark(bench: str, args, seed: int):
    root = _BASE.resolve_visual_benchmark_root(benchmark=bench, root=None, registry_path=None)
    ds = _BASE.read_registered_visual_benchmark_dataset(
        benchmark=bench, root=root, registry_path=None, categories=args.categories, data_mode="numpy",
        resize_to=(POOL_RESIZE, POOL_RESIZE), color_mode="rgb",
        max_train_samples_per_category=args.max_train, max_test_samples_per_category=args.max_test)
    train, test = ds.train_concepts(), ds.test_concepts()
    fit_idx = []
    bank_meta = None
    if args.bank_root:
        mp = os.path.join(args.bank_root, bench, "resnet18", "padim", f"offset_{args.seed_offset}", "meta.npz")
        if os.path.exists(mp):
            bank_meta = np.load(mp)
    for t, c in enumerate(train):
        if bank_meta is not None:
            fit_idx.append(bank_meta[f"fit_idx_{t}"])
        else:  # same rule as run_expert_bank.py
            perm = np.random.default_rng(seed + 1000 * t).permutation(len(c.data))
            n_cal = max(1, int(round(args.holdout_fraction * len(c.data))))
            fit_idx.append(np.sort(perm[n_cal:]))
    return train, test, fit_idx


def bank_scores(bank_root: str, bench: str, offset: int):
    """{pool: (test_scores TxN, held-out mu, sd)} for the pools whose banks are complete."""
    import glob

    fams = {}
    for f in POOL_ORDER:
        d = os.path.join(bank_root, bench, "resnet18", f, f"offset_{offset}")
        if not os.path.exists(os.path.join(d, ".done")):
            continue
        meta = np.load(os.path.join(d, "meta.npz"))
        ex = [np.load(p) for p in sorted(glob.glob(os.path.join(d, "expert_*.npz")))]
        cal_task = meta["cal_task"]
        S = np.stack([e["test_scores"] for e in ex])
        mu = np.array([e["cal_scores"][cal_task == k].mean() for k, e in enumerate(ex)])
        sd = np.array([e["cal_scores"][cal_task == k].std() + 1e-8 for k, e in enumerate(ex)])
        fams[f] = (S, mu, sd)
    pools = {f: v for f, v in fams.items()}
    if all(f in fams for f in POOL_ORDER):
        T = fams["padim"][0].shape[0]
        pick = [POOL_ORDER[t % 5] for t in range(T)]
        pools["5-family"] = (np.stack([fams[f][0][t] for t, f in enumerate(pick)]),
                             np.array([fams[f][1][t] for t, f in enumerate(pick)]),
                             np.array([fams[f][2][t] for t, f in enumerate(pick)]))
    return pools


def mean_auroc(task, y, s):
    from sklearn.metrics import roc_auc_score

    vals = [roc_auc_score(y[task == c], s[task == c]) for c in np.unique(task) if len(np.unique(y[task == c])) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from fepools.models.vision.synthetic_validation import build_synthetic_validation_set_from_array

    seed = _BASE.generate_seeds(args.master_seed, args.seed_offset + 1)[args.seed_offset]
    _BASE.set_global_seeds(seed)
    rng = np.random.default_rng(seed)
    feat = extractor(args.backbone, args.device)
    t0 = time.time()

    tasks, fit_norm, fit_raw, dfx_norm, dfx_raw = [], [], [], [], []
    test_norm, test_raw, test_task, test_label, test_bench = [], [], [], [], []
    for bench in args.benchmarks:
        train, test, fit_idx = load_benchmark(bench, args, seed)
        base = len(tasks)
        for t, c in enumerate(train):
            tasks.append(f"{bench}/{c.name}")
            imgs = c.data[fit_idx[t]]
            sub = imgs[rng.choice(len(imgs), size=min(args.budget, len(imgs)), replace=False)]
            fit_norm.append(feat(sub, True)); fit_raw.append(feat(sub, False))
            src = imgs[rng.choice(len(imgs), size=min(args.defects_per_task, len(imgs)), replace=False)]
            synth = build_synthetic_validation_set_from_array(src, seed=seed + t).anomalous
            dfx_norm.append(feat(synth, True)); dfx_raw.append(feat(synth, False))
        for t, c in enumerate(test):
            test_norm.append(feat(c.data, True)); test_raw.append(feat(c.data, False))
            test_task.append(np.full(len(c.data), base + t))
            test_label.append(np.asarray(c.labels).reshape(-1))
            test_bench.append(np.full(len(c.data), bench, dtype=object))
        logger.info("%s: %d tasks, features %.0fs", bench, len(train), time.time() - t0)
    T = len(tasks)
    Xt_n, Xt_r = np.concatenate(test_norm), np.concatenate(test_raw)
    task, y, tb = np.concatenate(test_task), np.concatenate(test_label).astype(int), np.concatenate(test_bench)

    def stack(blocks, with_defects=None):
        X = np.concatenate(blocks + (with_defects or []))
        yy = np.concatenate([np.full(len(b), t) for t, b in enumerate(blocks)]
                            + [np.full(len(b), t) for t, b in enumerate(with_defects or [])])
        return X, yy

    chosen: Dict[str, np.ndarray] = {}
    # centroid, 1nn on normalised, unit-length descriptors
    cents = unit(np.stack([unit(b).mean(axis=0) for b in fit_norm]))
    chosen["centroid"] = np.argmax(unit(Xt_n) @ cents.T, axis=1)
    Xf, yf = stack(fit_norm)
    sims = unit(Xt_n) @ unit(Xf).T
    chosen["1nn"] = yf[np.argmax(sims, axis=1)]
    sc = StandardScaler().fit(Xf)
    chosen["lda"] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Xf), yf).predict(sc.transform(Xt_n))
    chosen["logreg"] = LogisticRegression(max_iter=3000).fit(sc.transform(Xf), yf).predict(sc.transform(Xt_n))
    Xd, yd = stack(fit_norm, dfx_norm)
    scd = StandardScaler().fit(Xd)
    chosen["logreg+defects"] = LogisticRegression(max_iter=3000).fit(scd.transform(Xd), yd).predict(scd.transform(Xt_n))

    def heads(fits, defects, Xtest, earlier_only: bool):
        """Per-task binary logistic heads as in the article's gate (C=1, sklearn defaults)."""
        scores = np.zeros((len(Xtest), T))
        for t in range(T):
            pos = np.concatenate([fits[t], defects[t]])
            others = range(t) if earlier_only else [k for k in range(T) if k != t]
            if earlier_only and t == 0:
                others = [1] if T > 1 else []   # the provisional gate of task 0 is refitted once, against task 1
            neg = np.concatenate([fits[k] for k in others]) if others else np.zeros((0, pos.shape[1]))
            if len(neg) == 0:
                scores[:, t] = 0.5
                continue
            X = np.concatenate([pos, neg]); yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(X, yy)
            scores[:, t] = clf.predict_proba(Xtest)[:, 1]
        return np.argmax(scores, axis=1)

    chosen["gate as in article"] = heads(fit_raw, dfx_raw, Xt_r, earlier_only=True)
    chosen["gate, input fixed"] = heads(fit_norm, dfx_norm, Xt_n, earlier_only=True)
    chosen["gate, heads fixed"] = heads(fit_raw, dfx_raw, Xt_r, earlier_only=False)

    result = {"benchmarks": args.benchmarks, "seed": seed, "seed_offset": args.seed_offset, "backbone": args.backbone,
              "budget": args.budget, "defects_per_task": args.defects_per_task, "tasks": tasks,
              "feature_dim": int(Xf.shape[1]), "seconds": time.time() - t0, "routers": {}}
    pools = bank_scores(args.bank_root, args.benchmarks[0], args.seed_offset) if (args.bank_root and len(args.benchmarks) == 1) else {}
    # The banks must describe the same test images in the same order (same --max-test / categories).
    pools = {p: v for p, v in pools.items() if v[0].shape == (T, len(task))}
    idx = np.arange(len(task))
    for name, ch in chosen.items():
        ok = ch == task
        entry = {"acc_normal": float(ok[y == 0].mean()), "acc_anomalous": float(ok[y == 1].mean()) if (y == 1).any() else None,
                 "per_task_acc": {tasks[t]: float(ok[task == t].mean()) for t in range(T)},
                 "wrong_benchmark_share": float((np.array([tasks[c].split("/")[0] for c in ch]) != tb).mean())}
        entry["auroc"] = {p: mean_auroc(task, y, ((S - mu[:, None]) / sd[:, None])[ch, idx]) for p, (S, mu, sd) in pools.items()}
        result["routers"][name] = entry
        logger.info("%-20s normal %.3f anomalous %s %s", name, entry["acc_normal"], entry["acc_anomalous"],
                    {k: round(v, 3) for k, v in entry["auroc"].items()})
    if pools:
        result["task_identity_auroc"] = {p: mean_auroc(task, y, ((S - mu[:, None]) / sd[:, None])[task, idx]) for p, (S, mu, sd) in pools.items()}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    # Decisions too, so image AUROC can be computed later from banks that finish after this job.
    np.savez_compressed(args.output.replace(".json", "") + ".chosen.npz", task=task, label=y,
                        **{f"router::{k}": v for k, v in chosen.items()})
    with open(args.output + ".tmp", "w") as fh:
        json.dump(result, fh, indent=1)
    os.replace(args.output + ".tmp", args.output)
    logger.info("written %s", args.output)


if __name__ == "__main__":
    main()
