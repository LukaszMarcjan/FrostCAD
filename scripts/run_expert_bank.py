"""Expert bank: one frozen expert per task, scored on everything the routing,
calibration and growth policies need, so those policies can be compared offline.

Additive script; nothing in the existing runners changes. For every task (one
category per task, dataset order) it:

* splits the task's training normals into a fit part and a held-out calibration
  part (``--holdout-fraction``, seeded);
* fits one expert of ``--family`` on the fit part and freezes it;
* records the expert's image scores on its own fit part (in-sample calibration,
  what the current pool uses), on every task's held-out part (held-out
  calibration and growth decisions), and on every test image of every category
  (routing by any rule);
* records its anomaly maps, downsampled, on its own held-out part and on the
  test images of its own category (pixel p-values and FDR masks);
* records fit and scoring time and the bytes the expert keeps.

Once per job it also stores ImageNet-normalised ResNet-18 pooled descriptors of
every image (domain routing and new-task decisions) and the ground-truth masks.

Experts are trained independently, so the bank does not depend on the task
order; any order, pool composition (one family, round-robin over families) or
policy is assembled offline from banks of different families with the same seed.

Output: ``<output-dir>/meta.npz``, ``features.npz``, ``expert_<t>.npz`` per task
and ``.done``. An expert whose file exists is skipped, so a killed job resumes.

    python scripts/run_expert_bank.py --benchmark mpdd --family cfa \\
        --seed-offset 0 --device cuda:0 --output-dir runs/bank/mpdd/cfa/seed_0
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

logger = logging.getLogger("expert_bank")


def _load_module(filename: str, alias: str):
    module_path = pathlib.Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_module("run_continual_visual_ad.py", "fepools_visual_runner_base_bank")

# The heterogeneous pool resized every image to the first family's size (PaDiM,
# 224) and let each expert's own preprocessor take it from there; keep that, so
# bank experts see the same inputs as the pool's experts did.
POOL_RESIZE = _BASE.MODEL_SPECS["padim"].default_resize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", required=True)
    p.add_argument("--family", required=True, choices=sorted(_BASE.MODEL_SPECS.keys()))
    p.add_argument("--root", default=None, help="benchmark root (default: registry / FEPOOLS_VISUAL_DATASETS_ROOT)")
    p.add_argument("--master-seed", type=int, default=123)
    p.add_argument("--seed-offset", type=int, default=0, help="k-th seed of the master stream, as in the pool runs")
    p.add_argument("--holdout-fraction", type=float, default=0.2)
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--map-size", type=int, default=112, help="side of the stored anomaly maps and masks")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--contamination", type=float, default=0.0,
                   help="move this fraction (relative to the fit split) of each task's real anomalous TEST images "
                        "into its training data, and drop them from the test set (contaminated-training test)")
    p.add_argument("--coreset-ratio", type=float, default=None,
                   help="PatchCore coreset sampling ratio (default: the model's 0.1); memory-accuracy sweep")
    p.add_argument("--halves", action="store_true",
                   help="instead of the full experts, fit two experts per task on two halves of its fit split "
                        "(duplicate vs. update test); writes halves_<t>.npz and .done_halves")
    return p.parse_args()


def base_args(args: argparse.Namespace) -> argparse.Namespace:
    """The base runner's full namespace, so build_model_config sees the same
    defaults the pool runs used (pretrained ResNet-18, 50 epochs, batch 32)."""
    argv = ["run_continual_visual_ad.py", "--model", args.family, "--benchmark", args.benchmark,
            "--backbone", args.backbone, "--pretrained", "--batch-size", str(args.batch_size),
            "--epochs", str(args.epochs), "--device", args.device, "--n-runs", "1",
            "--master-seed", str(args.master_seed)]
    saved = sys.argv
    try:
        sys.argv = argv
        ns = _BASE.parse_args()
    finally:
        sys.argv = saved
    ns.resize = None  # each expert keeps its spec size, as in the pool
    return ns


def build_expert(ns: argparse.Namespace, family: str, seed: int):
    ns.model = family
    config = _BASE.build_model_config(ns, seed)
    spec = _BASE.MODEL_SPECS[family]
    return _BASE._load_attr(spec.model_module, spec.model_name)(config)


def freeze(expert) -> None:
    import torch.nn as nn

    for name in ("module", "model", "net", "teacher", "student", "encoder", "decoder"):
        obj = getattr(expert, name, None)
        if isinstance(obj, nn.Module):
            obj.eval()
            for prm in obj.parameters():
                prm.requires_grad_(False)


def state_bytes(obj, _seen=None, _depth=0) -> int:
    """Bytes of numpy arrays and torch tensors reachable from the expert."""
    import torch

    seen = _seen if _seen is not None else set()
    if id(obj) in seen or _depth > 4:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, torch.Tensor):
        return int(obj.element_size() * obj.nelement())
    if isinstance(obj, torch.nn.Module):
        return sum(int(t.element_size() * t.nelement()) for t in obj.state_dict().values())
    if isinstance(obj, (list, tuple)):
        return sum(state_bytes(x, seen, _depth + 1) for x in obj)
    if isinstance(obj, dict):
        return sum(state_bytes(x, seen, _depth + 1) for x in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(state_bytes(x, seen, _depth + 1) for x in vars(obj).values())
    return 0


def _state_breakdown(expert) -> Dict[str, int]:
    """Arrays / tensors / frozen vs trainable modules (frozen = pretrained backbone)."""
    from fepools.callbacks.evaluation.state_bytes_callback import state_bytes as breakdown

    return breakdown(expert)


def downsample_maps(maps: np.ndarray, size: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    if len(maps) == 0:
        return np.zeros((0, size, size), dtype=np.float16)
    t = torch.from_numpy(np.asarray(maps, dtype=np.float32))
    if t.ndim == 4:
        t = t[:, 0]
    t = F.interpolate(t[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    return t.numpy().astype(np.float16)


def score_in_batches(fn, data: np.ndarray, batch: int = 64) -> np.ndarray:
    out = [np.asarray(fn(data[i:i + batch]), dtype=np.float64) for i in range(0, len(data), batch)]
    return np.concatenate(out) if out else np.zeros(0)


def maps_in_batches(expert, data: np.ndarray, size: int, batch: int = 32) -> np.ndarray:
    out = [downsample_maps(expert.score_maps(data[i:i + batch], resize_to_input=True), size)
           for i in range(0, len(data), batch)]
    return np.concatenate(out) if out else np.zeros((0, size, size), dtype=np.float16)


def domain_features(images: np.ndarray, device: str, batch: int = 64) -> np.ndarray:
    """ImageNet-normalised ResNet-18 descriptors: spatial means of layer1-4."""
    import torch
    import torch.nn.functional as F
    import torchvision

    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.asarray(images[i:i + batch], dtype=np.float32)).to(device)
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            if float(x.max()) > 1.0:
                x = x / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            pooled = []
            for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
                x = layer(x)
                pooled.append(x.mean(dim=(2, 3)))
            out.append(torch.cat(pooled, dim=1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def load_masks(args, root, test_concepts, size: int):
    """Ground-truth masks in the order of the test concepts, checked against labels."""
    from fepools.callbacks.evaluation.visual_pixel_utils import (
        index_registered_visual_test_samples,
        load_ground_truth_mask,
    )

    grouped = index_registered_visual_test_samples(
        benchmark=args.benchmark, root=root, categories=args.categories,
        max_test_samples_per_category=args.max_test)
    masks, has_mask = [], []
    for c in test_concepts:
        samples = grouped.get(c.name, [])
        if len(samples) != len(c.data):
            raise RuntimeError(f"{c.name}: {len(samples)} indexed test samples vs {len(c.data)} images")
        labels = np.asarray(c.labels).reshape(-1)
        for s, y in zip(samples, labels):
            if int(s.image_label) != int(y):
                raise RuntimeError(f"{c.name}: label order mismatch at {s.image_path}")
            masks.append(load_ground_truth_mask(s, resize_to=(size, size)))
            has_mask.append(s.mask_path is not None or int(y) == 0)
    return np.stack(masks).astype(np.uint8), np.asarray(has_mask, dtype=bool)


def run_halves(args, ns, seed, out, names, train, fit_idx, cal_images, cal_task, test_images, test_task) -> None:
    """Two experts per task, each on one half of the task's fit split.

    The full bank expert of the same task (fitted on both halves) is the 'update'
    arm; these two are the 'duplicate' arm. Scored on the task's own held-out
    normals and own test images only, with own maps, bytes and times.
    """
    import torch

    for t, name in enumerate(names):
        path = out / f"halves_{t:02d}.npz"
        if path.exists():
            logger.info("halves %d (%s): exist, skipped", t, name)
            continue
        perm = np.random.default_rng(seed + 1000 * t + 7).permutation(fit_idx[t])
        halves = {"A": np.sort(perm[: len(perm) // 2]), "B": np.sort(perm[len(perm) // 2:])}
        own_cal, own_test = cal_images[cal_task == t], test_images[test_task == t]
        record: Dict[str, np.ndarray] = {}
        for h, idx in halves.items():
            t0 = time.time()
            expert = build_expert(ns, args.family, seed)
            expert.fit(train[t].data[idx])
            freeze(expert)
            record[f"{h}_fit_seconds"] = time.time() - t0
            record[f"{h}_idx"] = idx
            record[f"{h}_fit_scores"] = score_in_batches(expert.score_data, train[t].data[idx])
            record[f"{h}_cal_scores"] = score_in_batches(expert.score_data, own_cal)
            record[f"{h}_test_scores"] = score_in_batches(expert.score_data, own_test)
            record[f"{h}_cal_maps_own"] = maps_in_batches(expert, own_cal, args.map_size)
            record[f"{h}_test_maps_own"] = maps_in_batches(expert, own_test, args.map_size)
            record[f"{h}_state_bytes"] = state_bytes(expert)
            br = _state_breakdown(expert)
            record[f"{h}_state_bytes_without_frozen"] = br["total"] - br["frozen_modules"]
            del expert
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        tmp = out / f".halves_{t:02d}.tmp.npz"
        np.savez_compressed(tmp, **record)
        tmp.rename(path)
        logger.info("halves %d (%s): %d + %d images, %.1f + %.1f MB", t, name, len(halves["A"]), len(halves["B"]),
                    record["A_state_bytes"] / 1e6, record["B_state_bytes"] / 1e6)
    (out / ".done_halves").write_text(json.dumps({"seed": seed, "family": args.family, "benchmark": args.benchmark}))
    logger.info("halves done")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    seed = _BASE.generate_seeds(args.master_seed, args.seed_offset + 1)[args.seed_offset]
    _BASE.set_global_seeds(seed)
    logger.info("bank: benchmark=%s family=%s seed=%d (offset %d) -> %s",
                args.benchmark, args.family, seed, args.seed_offset, out)

    root = _BASE.resolve_visual_benchmark_root(benchmark=args.benchmark, root=args.root, registry_path=None)
    dataset = _BASE.read_registered_visual_benchmark_dataset(
        benchmark=args.benchmark, root=root, registry_path=None, categories=args.categories,
        data_mode="numpy", resize_to=(POOL_RESIZE, POOL_RESIZE), color_mode="rgb",
        max_train_samples_per_category=args.max_train, max_test_samples_per_category=args.max_test)
    train, test = dataset.train_concepts(), dataset.test_concepts()
    names = [c.name for c in train]
    if [c.name for c in test] != names:
        raise RuntimeError(f"train/test concept order differs: {names} vs {[c.name for c in test]}")

    # Held-out split per task, seeded by the run seed and the task index.
    fit_idx, cal_idx = [], []
    for t, c in enumerate(train):
        perm = np.random.default_rng(seed + 1000 * t).permutation(len(c.data))
        n_cal = max(1, int(round(args.holdout_fraction * len(c.data))))
        cal_idx.append(np.sort(perm[:n_cal]))
        fit_idx.append(np.sort(perm[n_cal:]))

    cal_task = np.concatenate([np.full(len(i), t) for t, i in enumerate(cal_idx)])
    cal_images = np.concatenate([train[t].data[i] for t, i in enumerate(cal_idx)])
    test_task = np.concatenate([np.full(len(c.data), t) for t, c in enumerate(test)])
    test_label = np.concatenate([np.asarray(c.labels).reshape(-1) for c in test]).astype(np.int8)
    test_images = np.concatenate([c.data for c in test])

    # Contaminated training: real anomalies of task t leave the test set and join t's fit data.
    keep = np.ones(len(test_task), dtype=bool)
    extra_fit: List[np.ndarray] = [np.zeros((0,) + test_images.shape[1:], dtype=test_images.dtype) for _ in names]
    if args.contamination > 0:
        for t in range(len(names)):
            anom = np.where((test_task == t) & (test_label == 1))[0]
            k = min(int(np.ceil(args.contamination * len(fit_idx[t]))), max(len(anom) - 2, 0))
            if k > 0:
                moved = np.random.default_rng(seed + 5000 + t).choice(anom, size=k, replace=False)
                extra_fit[t] = test_images[moved]
                keep[moved] = False
        logger.info("contamination %.3f: %d anomalous test images moved into training", args.contamination,
                    int((~keep).sum()))
    moved_from_test = np.where(~keep)[0]
    test_task, test_label, test_images = test_task[keep], test_label[keep], test_images[keep]

    meta_path = out / "meta.npz"
    if not meta_path.exists():
        masks, has_mask = load_masks(args, root, test, args.map_size)
        masks, has_mask = masks[keep], has_mask[keep]
        tmp_meta = out / f".meta.{os.getpid()}.tmp.npz"  # atomic: a parallel halves job may write it too
        np.savez_compressed(
            tmp_meta, concepts=np.asarray(names), seed=seed, family=args.family,
            benchmark=args.benchmark, holdout_fraction=args.holdout_fraction,
            cal_task=cal_task, test_task=test_task, test_label=test_label,
            test_masks=masks, test_has_mask=has_mask,
            contamination=args.contamination, moved_from_test=moved_from_test,
            coreset_ratio=np.nan if args.coreset_ratio is None else args.coreset_ratio,
            **{f"fit_idx_{t}": i for t, i in enumerate(fit_idx)},
            **{f"cal_idx_{t}": i for t, i in enumerate(cal_idx)})
        os.replace(tmp_meta, meta_path)
        logger.info("meta: %d tasks, %d held-out normals, %d test images", len(names), len(cal_task), len(test_task))

    feat_path = out / "features.npz"
    if not feat_path.exists():
        t0 = time.time()
        train_task = np.concatenate([np.full(len(c.data), t) for t, c in enumerate(train)])
        tmp_feat = out / f".features.{os.getpid()}.tmp.npz"
        train_feat = domain_features(np.concatenate([c.data for c in train]), args.device)
        t1 = time.time()
        test_feat = domain_features(test_images, args.device)
        np.savez_compressed(
            tmp_feat, train=train_feat, train_task=train_task, test=test_feat,
            seconds_per_image=(time.time() - t1) / max(len(test_images), 1))
        os.replace(tmp_feat, feat_path)
        logger.info("domain features: %.0fs", time.time() - t0)

    ns = base_args(args)
    if args.coreset_ratio is not None:
        ns.coreset_ratio = args.coreset_ratio
    if args.halves:
        run_halves(args, ns, seed, out, names, train, fit_idx, cal_images, cal_task, test_images, test_task)
        return
    for t, name in enumerate(names):
        path = out / f"expert_{t:02d}.npz"
        if path.exists():
            logger.info("expert %d (%s): exists, skipped", t, name)
            continue
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        fit_data = train[t].data[fit_idx[t]]
        if len(extra_fit[t]):
            fit_data = np.concatenate([fit_data, extra_fit[t]])
        t0 = time.time()
        expert = build_expert(ns, args.family, seed)
        expert.fit(fit_data)
        freeze(expert)
        fit_s = time.time() - t0

        t0 = time.time()
        own_test = test_task == t
        record: Dict[str, np.ndarray] = {
            "fit_scores": score_in_batches(expert.score_data, fit_data),
            "cal_scores": score_in_batches(expert.score_data, cal_images),
        }
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_test = time.time()  # inference latency of this expert, per test image
        record["test_scores"] = score_in_batches(expert.score_data, test_images)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        record["test_seconds_per_image"] = (time.time() - t_test) / max(len(test_images), 1)
        record["cal_maps_own"] = maps_in_batches(expert, cal_images[cal_task == t], args.map_size)
        record["test_maps_own"] = maps_in_batches(expert, test_images[own_test], args.map_size)
        score_s = time.time() - t0
        breakdown = _state_breakdown(expert)
        record.update(
            fit_seconds=fit_s, score_seconds=score_s, state_bytes=state_bytes(expert),
            state_bytes_frozen_modules=breakdown["frozen_modules"],
            state_bytes_without_frozen=breakdown["total"] - breakdown["frozen_modules"],
            peak_gpu_bytes=int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            threshold=float(getattr(expert, "_threshold", np.nan) or np.nan))
        tmp = out / f".expert_{t:02d}.tmp.npz"
        np.savez_compressed(tmp, **record)
        tmp.rename(path)
        logger.info("expert %d (%s): fit %.0fs, score %.0fs, %.1f MB state", t, name, fit_s, score_s,
                    record["state_bytes"] / 1e6)
        del expert
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out / ".done").write_text(json.dumps({"seed": seed, "family": args.family, "benchmark": args.benchmark}))
    logger.info("done")


if __name__ == "__main__":
    main()
