"""Shared pieces of the GCR-rule router ablation (offline, on the stored frozen experts).

GCR = Chae et al., "GCR: Geometry-Consistent Routing for Task-Agnostic Continual Anomaly
Detection", arXiv:2601.01856, release github.com/jw-chae/GCR (branch main, 2 commits, git tree
5e3c6f3, read on 2026-12-01). Only GCR's routing rule is used here; the experts, splits, test images and metrics
are those of scripts/run_router_ablation.py and of the expert banks in runs/bank.

Behaviour of the authors' release that the two functions below reproduce. They are an
independent implementation; the release itself has no license and none of its code is included:
  * model/bank.py get_coreset: greedy k-center, start index np.random.RandomState(seed).randint(n),
    squared Euclidean distance as norms + norms[f] - 2 X x_f in float32 numpy, n_samples - 1 steps
    of argmax of the running minimum distance. build_banks seeds it with cfg seed + 777 + ci, where
    ci is the position in the category list passed in; in continual mode (engine/trainer.py) that
    list is [cat], so ci = 0 for every task.
  * model/module.py MultiHeadModel.route_topk(topk=1, patch_samples=M_r): tokens laid out as
    feats.permute(0, 2, 3, 1).view(B, h*w, C); ONE torch.randperm(h*w)[:M_r] per call (per test
    batch, shared by all images in the batch); no L2 normalisation; dist = |q|^2 + |mu|^2 - 2 q.mu
    (no clamp); min over the K prototypes of each candidate head; sum over the M_r tokens;
    torch.topk(..., largest=False) picks the head.
  * engine/evaluator.py / trainer.py: routing_eval_patch_samples = 32; one joint, unshuffled test
    loader over all seen categories, batch_size 32, drop_last False.

Deviation (the only one in the rule's inputs): the encoder. GCR uses OpenCLIP ViT-B/16
(laion400m_e32), resblock 6, 14 x 14 x 768 tokens. Here: the frozen torchvision ResNet-18
(IMAGENET1K_V1, ImageNet mean/std, 224 x 224), layer2 average-pooled 2 x 2 to the 14 x 14 grid
of layer3 and concatenated with layer3 (PatchCore-style, no 3 x 3 neighbourhood aggregation),
196 tokens x 384 dims. Images are those of the expert banks (the runners' loader, resized to 224 x 224),
not GCR's bicubic PIL resize. Tokens are stored as float16 (GCR's own tokens come out of CUDA
autocast, also half precision) and every distance is computed in float32 from them. The random
token draw uses a CPU torch.Generator seeded with the run seed (the release uses the global CUDA
generator after seed_everything(cfg seed)), so the drawn subsets cannot be bit-identical to the
release's.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
BANK_ROOT = REPO / "runs" / "bank"
ABLATION = REPO / "runs" / "router_ablation"
# Default image root: data/ in the repository (see README.md, Datasets); the shared-root lookup of
# fepools.data.readers.visual_dataset_registry finds the five benchmark folders there.
os.environ.setdefault("FEPOOLS_VISUAL_DATASETS_ROOT", str(REPO / "data"))

# BENCHMARKS = ["mvtec", "visa", "mpdd", "dagm"]          # tab:router columns (original, before BTech)
BENCHMARKS = ["mvtec", "visa", "mpdd", "dagm", "btech"]  # 2026-12-01: BTech added; the joint STREAM stays 4 benchmarks
STREAM = ["mvtec", "visa", "mpdd", "dagm"]              # the joint 43-product stream, in this order
OFFSETS = [0, 1, 2]
MASTER_SEED = 123
POOL_ORDER = ["padim", "patchcore", "cfa", "fastflow", "stfpm"]

# GCR paper defaults (release cli/run.py)
BANK_SIZE = 196            # K, MEMORY_BANK_SIZE
ROUTING_TOKENS = 32        # M_r, ROUTING_PATCH_SAMPLES -> routing_eval_patch_samples
EVAL_BATCH = 32            # --batch_size default, same loader settings for test
KCENTER_SEED_SHIFT = 777   # build_banks: seed + 777 + ci, ci = 0 in continual mode

# run_router_ablation.py, for the centroid re-computation of the sanity check
CENTROID_BUDGET = 256
CENTROID_DEFECTS = 32

GCR_NAME = "gcr rule, resnet18 patches"


def load_base():
    """scripts/run_continual_visual_ad.py, loaded the way run_router_ablation.py loads it."""
    alias = "fepools_visual_runner_base_gcr_router"
    if alias in sys.modules:
        return sys.modules[alias]
    path = REPO / "scripts" / "run_continual_visual_ad.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def run_seeds():
    """Seed of each offset, exactly as run_expert_bank.py / run_router_ablation.py derive it."""
    rng = np.random.default_rng(MASTER_SEED)
    seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=max(OFFSETS) + 1)]
    return {o: seeds[o] for o in OFFSETS}


def bank_dir(bench: str, family: str, offset: int) -> pathlib.Path:
    return BANK_ROOT / bench / "resnet18" / family / f"offset_{offset}"


def bank_meta(bench: str, offset: int):
    return np.load(bank_dir(bench, "padim", offset) / "meta.npz")


# ----------------------------------------------------------------------------- encoder
def device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resnet18_encoder(device: str):
    """images (N, H, W, 3) uint8 -> (tokens (N, 196, 384) float16, descriptor (N, 960) float32).

    Input handling copies run_router_ablation.extractor(normalise=True): divide by 255 when the
    batch max exceeds 1, bilinear resize to 224 x 224 (identity for the 224 x 224 bank images),
    ImageNet mean/std. The 960-d descriptor is that extractor's output (global means of layer1-4),
    used only to re-compute the centroid router for the sanity check.
    """
    import torch
    import torch.nn.functional as F
    import torchvision

    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def run(images: np.ndarray, batch: int = 64):
        toks, descs = [], []
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.asarray(images[i:i + batch], dtype=np.float32)).to(device)
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            if float(x.max()) > 1.0:
                x = x / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            l1 = net.layer1(h)
            l2 = net.layer2(l1)
            l3 = net.layer3(l2)
            l4 = net.layer4(l3)
            descs.append(torch.cat([l.mean(dim=(2, 3)) for l in (l1, l2, l3, l4)], dim=1).float().cpu().numpy())
            grid = F.adaptive_avg_pool2d(l2, l3.shape[-2:])          # 28 x 28 -> 14 x 14 (2 x 2 means)
            t = torch.cat([grid, l3], dim=1)                          # (B, 384, 14, 14)
            b, c, hh, ww = t.shape
            # GCR token layout: feats.permute(0, 2, 3, 1).view(B, h * w, C)
            toks.append(t.permute(0, 2, 3, 1).reshape(b, hh * ww, c).to(torch.float16).cpu().numpy())
        return np.concatenate(toks), np.concatenate(descs).astype(np.float32)

    return run


# ----------------------------------------------------------------------------- GCR rule
def get_coreset(features: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Greedy k-center selection: start at a random point, then repeatedly add the point that is
    farthest (squared Euclidean distance) from the points selected so far."""
    x = np.asarray(features, dtype=np.float32)
    count = x.shape[0]
    if count == 0:
        return np.empty((0, x.shape[1]), dtype=np.float32)
    budget = min(int(n_samples), count)
    selected = np.empty(budget, dtype=np.int64)
    selected[0] = np.random.RandomState(int(seed)).randint(count)
    sq_norm = (x * x).sum(axis=1)

    def sq_dist_to(i: int) -> np.ndarray:
        return sq_norm + float(sq_norm[i]) - 2.0 * (x @ x[i])

    gap = sq_dist_to(int(selected[0]))            # distance of every point to the selected set
    for step in range(1, budget):
        selected[step] = int(np.argmax(gap))
        gap = np.minimum(gap, sq_dist_to(int(selected[step])))
    return x[selected]


def route_topk(feats, mu_all, n_heads: int, k: int, patch_samples: int, generator):
    """Route each image of a batch to the head whose k prototypes are closest to its tokens.

    feats: (B, N, C) tokens; mu_all: (n_heads * k, C) prototypes, grouped by head. A random subset
    of patch_samples token positions (one draw per batch) is scored. Returns the chosen head and its
    summed distance, both of shape (B,).
    """
    import torch

    tokens = feats.float()
    batch, n_pos, dim = tokens.shape
    if patch_samples and 0 < int(patch_samples) < n_pos:
        keep = torch.randperm(n_pos, generator=generator)[: int(patch_samples)].to(tokens.device)
        tokens = tokens.index_select(1, keep)
    flat = tokens.reshape(-1, dim)
    sq_tok = (flat * flat).sum(dim=1, keepdim=True)
    sq_proto = (mu_all * mu_all).sum(dim=1, keepdim=True).t()
    sq_dist = sq_tok + sq_proto - 2.0 * (flat @ mu_all.t())
    nearest = sq_dist.view(flat.shape[0], n_heads, k).amin(dim=2)
    per_image = nearest.view(batch, -1, n_heads).sum(dim=1)
    best_dist, best_head = torch.topk(per_image, k=1, dim=1, largest=False)
    return best_head[:, 0], best_dist[:, 0]


# ----------------------------------------------------------------------------- evaluation
def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def bank_scores(bench: str, offset: int):
    """{pool: (test_scores T x N, held-out mean, held-out sd)}: the z-score calibration of the
    domain-router rows (run_router_ablation.bank_scores), for the five single-family pools and the
    five-family pool (family of task t = POOL_ORDER[t % 5])."""
    fams = {}
    for f in POOL_ORDER:
        d = bank_dir(bench, f, offset)
        if not (d / ".done").exists():
            continue
        meta = np.load(d / "meta.npz")
        ex = [np.load(p) for p in sorted(glob.glob(str(d / "expert_*.npz")))]
        cal_task = meta["cal_task"]
        S = np.stack([e["test_scores"] for e in ex])
        mu = np.array([e["cal_scores"][cal_task == k].mean() for k, e in enumerate(ex)])
        sd = np.array([e["cal_scores"][cal_task == k].std() + 1e-8 for k, e in enumerate(ex)])
        fams[f] = (S, mu, sd)
    pools = dict(fams)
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


def evaluate(chosen, task, y, tb, tasks, pools):
    """Routing accuracy by label, other-benchmark share and image AUROC of every pool under the
    given routing decisions (the entry format of run_router_ablation.py)."""
    T = len(tasks)
    idx = np.arange(len(task))
    ok = chosen == task
    entry = {"acc_normal": float(ok[y == 0].mean()),
             "acc_anomalous": float(ok[y == 1].mean()) if (y == 1).any() else None,
             "per_task_acc": {tasks[t]: float(ok[task == t].mean()) for t in range(T)},
             "wrong_benchmark_share": float((np.array([tasks[c].split("/")[0] for c in chosen]) != tb).mean())}
    entry["auroc"] = {p: mean_auroc(task, y, ((S - mu[:, None]) / sd[:, None])[chosen, idx]) for p, (S, mu, sd) in pools.items()}
    return entry


def stream_tag(benches) -> str:
    return "+".join(benches)


def ensure_dirs():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
