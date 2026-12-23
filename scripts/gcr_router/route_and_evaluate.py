"""Step 2: GCR's routing rule on the cached tokens, evaluated like the router ablation.

    python scripts/gcr_router/route_and_evaluate.py [mvtec visa mpdd dagm btech]

Needs the cache of extract_features.py, the ResNet-18 expert sets and the router ablation. For each
of the five benchmarks and the joint 43-product stream (mvtec+visa+mpdd+dagm), and each seed offset:
  * GCR rule: all test images of the stream in task order, unshuffled batches of 32; per batch one
    random draw of M_r = 32 of the 196 token positions (CPU torch.Generator seeded with the run seed,
    fresh for each stream and seed); every head of the stream is a candidate (evaluation after the
    last task); raw squared Euclidean distance to the nearest of the K = 196 prototypes of each
    head, summed over the 32 tokens; smallest sum wins.
  * Sanity check A: the stored centroid decisions of runs/router_ablation/*.chosen.npz go through
    this file's evaluate(); every number must equal runs/router_ablation/*.json exactly.
  * Sanity check B: the centroid router is re-computed from this pipeline's own images and 960-d
    descriptors (same budget sub-sampling draws as run_router_ablation.py); decisions are compared.
Writes runs/gcr_router/<stream>_resnet18_offset_<o>.json and .chosen.npz. With benchmark names as
arguments only those benchmarks are evaluated, without the joint stream.
"""
from __future__ import annotations

import json
import logging
import sys
import time

import numpy as np
import torch

import gcr_common as G

logger = logging.getLogger("gcr_route")
CENTROID_STORED = "centroid (stored decisions)"
CENTROID_RECOMP = "centroid (recomputed here)"
GCR_ALL_TOKENS = "gcr rule, resnet18 patches, all 196 tokens"


def load_cache(bench: str):
    t = np.load(G.CACHE / f"{bench}_test_tokens.npz")
    b = np.load(G.CACHE / f"{bench}_banks.npz")
    if "tokens" in t.files:
        tokens = t["tokens"]
    else:  # not cached (disk): re-encode the test images, category by category
        import extract_features as X
        tokens = X.test_tokens(bench, G.resnet18_encoder(G.device_name()))
    return {"tokens": tokens, "desc": t["desc"], "test_task": t["test_task"], "test_label": t["test_label"].astype(int),
            "concepts": [str(c) for c in b["concepts"]], "train_desc": b["train_desc"], "train_task": b["train_task"],
            "banks": {o: b[f"banks_offset_{o}"] for o in G.OFFSETS}, "timing": json.loads(str(b["timing"]))}


def batches(parts, size):
    """Consecutive batches of `size` over the concatenation of `parts` (no full copy)."""
    buf, n = [], 0
    for a in parts:
        i = 0
        while i < len(a):
            take = min(size - n, len(a) - i)
            buf.append(a[i:i + take]); n += take; i += take
            if n == size:
                yield np.concatenate(buf) if len(buf) > 1 else buf[0]
                buf, n = [], 0
    if buf:
        yield np.concatenate(buf) if len(buf) > 1 else buf[0]


def gcr_route(token_parts, banks: np.ndarray, seed: int, patch_samples: int):
    """token_parts: list of (N_b, 196, C) float16 arrays, the stream's test images in order;
    banks (T, K, C) float32 -> head per image, seconds."""
    T, K, C = banks.shape
    mu_all = torch.from_numpy(np.ascontiguousarray(banks.reshape(T * K, C), dtype=np.float32))
    gen = torch.Generator().manual_seed(int(seed))
    out = []
    t0 = time.time()
    with torch.no_grad():
        for tb in batches(token_parts, G.EVAL_BATCH):
            feats = torch.from_numpy(tb.astype(np.float32))
            head, _ = G.route_topk(feats, mu_all, T, K, patch_samples, gen)
            out.append(head.numpy())
    return np.concatenate(out).astype(np.int64), time.time() - t0


def centroid_recompute(caches, benches, offset: int, seed: int):
    """run_router_ablation.py 'centroid': same rng draws (budget 256, then the 32 defect sources per
    task), unit descriptors, centroid of unit fit descriptors, cosine argmax."""
    rng = np.random.default_rng(seed)
    fit_blocks, test_blocks = [], []
    for bench in benches:
        c = caches[bench]
        meta = G.bank_meta(bench, offset)
        for t in range(len(c["concepts"])):
            fit = meta[f"fit_idx_{t}"]
            d = c["train_desc"][c["train_task"] == t][fit]
            sub = rng.choice(len(d), size=min(G.CENTROID_BUDGET, len(d)), replace=False)
            rng.choice(len(d), size=min(G.CENTROID_DEFECTS, len(d)), replace=False)  # defect sources (unused here)
            fit_blocks.append(d[sub])
        test_blocks.append(c["desc"])
    cents = G.unit(np.stack([G.unit(b).mean(axis=0) for b in fit_blocks]))
    return np.argmax(G.unit(np.concatenate(test_blocks)) @ cents.T, axis=1).astype(np.int64)


def compare_entries(mine: dict, ref: dict):
    """Largest absolute difference between two router entries over every reported number."""
    diffs = {}
    for k in ("acc_normal", "acc_anomalous", "wrong_benchmark_share"):
        if ref.get(k) is not None:
            diffs[k] = abs(mine[k] - ref[k])
    diffs["per_task_acc"] = max(abs(mine["per_task_acc"][t] - v) for t, v in ref["per_task_acc"].items())
    for p, v in ref.get("auroc", {}).items():
        diffs[f"auroc/{p}"] = abs(mine["auroc"][p] - v)
    if set(ref.get("auroc", {})) != set(mine["auroc"]):
        diffs["auroc pools differ"] = float("inf")
    return diffs


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    G.ensure_dirs()
    seeds = G.run_seeds()
    only = sys.argv[1:]
    caches = {b: load_cache(b) for b in (only or G.BENCHMARKS)}
    streams = [[b] for b in only] if only else [[b] for b in G.BENCHMARKS] + [G.STREAM]
    for benches in streams:
        tag = G.stream_tag(benches)
        tasks = [f"{b}/{n}" for b in benches for n in caches[b]["concepts"]]
        offs, task, y, tb = 0, [], [], []
        for b in benches:
            task.append(caches[b]["test_task"] + offs)
            y.append(caches[b]["test_label"])
            tb.append(np.full(len(caches[b]["test_task"]), b, dtype=object))
            offs += len(caches[b]["concepts"])
        task, y, tb = np.concatenate(task), np.concatenate(y), np.concatenate(tb)
        tokens = [caches[b]["tokens"] for b in benches]
        for o in G.OFFSETS:
            seed = seeds[o]
            banks = np.concatenate([caches[b]["banks"][o] for b in benches])
            ref = json.load(open(G.ABLATION / f"{tag}_resnet18_offset_{o}.json"))
            ref_ch = np.load(G.ABLATION / f"{tag}_resnet18_offset_{o}.chosen.npz")
            if ref["tasks"] != tasks or ref["seed"] != seed or not np.array_equal(ref_ch["task"], task) \
                    or not np.array_equal(ref_ch["label"], y):
                raise RuntimeError(f"{tag} offset {o}: tasks / seed / test order differ from runs/router_ablation")
            pools = G.bank_scores(benches[0], o) if len(benches) == 1 else {}
            pools = {p: v for p, v in pools.items() if v[0].shape == (len(tasks), len(task))}

            chosen = {}
            chosen[G.GCR_NAME], sec = gcr_route(tokens, banks, seed, G.ROUTING_TOKENS)
            chosen[GCR_ALL_TOKENS], _ = gcr_route(tokens, banks, seed, 0)
            chosen[CENTROID_STORED] = ref_ch["router::centroid"].astype(np.int64)
            chosen[CENTROID_RECOMP] = centroid_recompute(caches, benches, o, seed)

            result = {"benchmarks": benches, "seed": seed, "seed_offset": o, "backbone": "resnet18",
                      "gcr": {"bank_size": G.BANK_SIZE, "routing_tokens": G.ROUTING_TOKENS, "eval_batch": G.EVAL_BATCH,
                              "kcenter_seed": seed + G.KCENTER_SEED_SHIFT, "token_dim": int(banks.shape[-1]),
                              "encoder": "torchvision resnet18 IMAGENET1K_V1, avgpool2x2(layer2) ++ layer3, 14x14x384, float16",
                              "router_bytes_per_task_float32": int(banks.shape[1] * banks.shape[2] * 4),
                              "routing_ms_per_image_cpu": 1000.0 * sec / len(task),
                              "encode_ms_per_image": float(np.mean([caches[b]["timing"]["encode_ms_per_image"] for b in benches]))},
                      "tasks": tasks, "routers": {}}
            for name, ch in chosen.items():
                result["routers"][name] = G.evaluate(ch, task, y, tb, tasks, pools)
            if pools:
                idx = np.arange(len(task))
                result["task_identity_auroc"] = {p: G.mean_auroc(task, y, ((S - mu[:, None]) / sd[:, None])[task, idx])
                                                 for p, (S, mu, sd) in pools.items()}
            # sanity checks
            dA = compare_entries(result["routers"][CENTROID_STORED], ref["routers"]["centroid"])
            if pools:
                dA.update({f"task_identity/{p}": abs(result["task_identity_auroc"][p] - v)
                           for p, v in ref["task_identity_auroc"].items()})
            agree = float((chosen[CENTROID_RECOMP] == chosen[CENTROID_STORED]).mean())
            result["sanity"] = {"A_stored_centroid_max_abs_diff": max(dA.values()), "A_diffs": dA,
                                "B_recomputed_centroid_decision_agreement": agree,
                                "B_recomputed_centroid_decisions_differing": int((chosen[CENTROID_RECOMP] != chosen[CENTROID_STORED]).sum())}
            out = G.RESULTS / f"{tag}_resnet18_offset_{o}.json"
            np.savez_compressed(str(out).replace(".json", ".chosen.npz"), task=task, label=y,
                                **{f"router::{k}": v for k, v in chosen.items()})
            with open(out, "w") as fh:
                json.dump(result, fh, indent=1)
            e = result["routers"][G.GCR_NAME]
            logger.info("%s offset %d: GCR normal %.3f anomalous %.3f other-set %.4f auroc %s | sanity A max diff %.3g, "
                        "B agreement %.4f | route %.2f ms/img", tag, o, e["acc_normal"], e["acc_anomalous"],
                        e["wrong_benchmark_share"], {k: round(v, 3) for k, v in e["auroc"].items()},
                        result["sanity"]["A_stored_centroid_max_abs_diff"], agree, result["gcr"]["routing_ms_per_image_cpu"])


if __name__ == "__main__":
    main()
