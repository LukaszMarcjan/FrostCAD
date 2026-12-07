"""Step 1: ResNet-18 patch tokens and GCR prototype banks per benchmark, cached to .npz.

    python paper/gcr_router/extract_features.py [mvtec visa mpdd dagm]

Per benchmark it loads the images exactly as run_expert_bank.py / run_router_ablation.py do
(registered dataset loader, 224 x 224 RGB, numpy; one category at a time, which gives bit-identical
images and keeps memory low), checks that the test order and labels equal the expert banks'
meta.npz, and writes
  cache/<bench>_test_tokens.npz  test descriptors (N, 960) float32, test_task, test_label and, when
                                 the disk has room, the test tokens (N, 196, 384) float16
  cache/<bench>_banks.npz        per seed offset: GCR banks (T, 196, 384) float32, built by greedy
                                 k-center (K = 196, seed + 777) from the tokens of the task's fit
                                 split only (meta fit_idx_t of that offset); train descriptors (960-d)
Training tokens are never stored; they only build the banks. Test tokens are skipped when they would
leave less than MIN_FREE_GB on the disk (DAGM, 8050 test images, on this machine);
route_and_evaluate.py then re-encodes that benchmark's test images (test_tokens()).
Reruns skip a benchmark whose two cache files exist.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import time

import numpy as np

import gcr_common as G

logger = logging.getLogger("gcr_extract")
MIN_FREE_GB = 2.0


def load_category(bench: str, name: str):
    base = G.load_base()
    root = base.resolve_visual_benchmark_root(benchmark=bench, root=None, registry_path=None)
    resize = base.MODEL_SPECS["padim"].default_resize   # POOL_RESIZE of run_expert_bank.py
    ds = base.read_registered_visual_benchmark_dataset(
        benchmark=bench, root=root, registry_path=None, categories=[name], data_mode="numpy",
        resize_to=(resize, resize), color_mode="rgb",
        max_train_samples_per_category=None, max_test_samples_per_category=None)
    (train,), (test,) = ds.train_concepts(), ds.test_concepts()
    if train.name != name or test.name != name:
        raise RuntimeError(f"{bench}: asked for {name}, got {train.name} / {test.name}")
    return train, test


def check_test(bench: str, t: int, test, metas):
    labels = np.asarray(test.labels).reshape(-1).astype(np.int8)
    for o, m in metas.items():
        if not np.array_equal(m["test_label"][m["test_task"] == t], labels):
            raise RuntimeError(f"{bench} offset {o} task {t}: test labels/order differ from the expert bank")
    return labels


def test_tokens(bench: str, enc) -> np.ndarray:
    """Test tokens of a benchmark whose tokens are not cached: re-encode, category by category."""
    metas = {o: G.bank_meta(bench, o) for o in G.OFFSETS}
    out = []
    for t, name in enumerate(str(c) for c in metas[0]["concepts"]):
        _, test = load_category(bench, name)
        check_test(bench, t, test, metas)
        out.append(enc(test.data)[0])
        logger.info("%s: test tokens of %s re-encoded", bench, name)
    return np.concatenate(out)


def extract(bench: str, enc, seeds) -> dict:
    tok_path = G.CACHE / f"{bench}_test_tokens.npz"
    bank_path = G.CACHE / f"{bench}_banks.npz"
    if tok_path.exists() and bank_path.exists():
        logger.info("%s: cached, skipped", bench)
        return json.loads(str(np.load(bank_path)["timing"]))
    t0 = time.time()
    metas = {o: G.bank_meta(bench, o) for o in G.OFFSETS}
    names = [str(c) for c in metas[0]["concepts"]]
    for o, m in metas.items():
        if [str(c) for c in m["concepts"]] != names:
            raise RuntimeError(f"{bench} offset {o}: task order differs between seeds")
    n_test = len(metas[0]["test_task"])
    need_gb = n_test * 196 * 384 * 2 / 1e9
    free_gb = shutil.disk_usage(G.CACHE).free / 1e9
    store_tokens = free_gb - need_gb > MIN_FREE_GB
    logger.info("%s: %d test images, tokens %.2f GB raw, %.2f GB free -> %s", bench, n_test, need_gb, free_gb,
                "stored" if store_tokens else "NOT stored (re-encoded by route_and_evaluate.py)")

    banks = {o: [] for o in G.OFFSETS}
    n_fit_patches = {o: [] for o in G.OFFSETS}
    train_desc, train_task, test_tok, test_desc, test_task, test_label = [], [], [], [], [], []
    t_load = t_enc_train = t_enc_test = t_kc = 0.0
    n_train = 0
    for t, name in enumerate(names):
        t1 = time.time()
        train, test = load_category(bench, name)
        t_load += time.time() - t1
        test_label.append(check_test(bench, t, test, metas))
        test_task.append(np.full(len(test.data), t))
        t1 = time.time()
        tok, desc = enc(train.data)
        t_enc_train += time.time() - t1
        n_train += len(train.data)
        train_desc.append(desc)
        train_task.append(np.full(len(train.data), t))
        t1 = time.time()
        for o in G.OFFSETS:
            fit = metas[o][f"fit_idx_{t}"]
            flat = tok[fit].reshape(-1, tok.shape[-1]).astype(np.float32)   # every patch of the fit images
            n_fit_patches[o].append(int(flat.shape[0]))
            banks[o].append(G.get_coreset(flat, G.BANK_SIZE, seed=seeds[o] + G.KCENTER_SEED_SHIFT))
            del flat
        t_kc += time.time() - t1
        del tok
        t1 = time.time()
        tt, td = enc(test.data)
        t_enc_test += time.time() - t1
        test_desc.append(td)
        if store_tokens:
            test_tok.append(tt)
        del tt, train, test
        logger.info("%s task %d/%d %s: banks for %d seeds, %.0fs", bench, t + 1, len(names), name, len(G.OFFSETS),
                    time.time() - t0)
    test_task, test_label = np.concatenate(test_task), np.concatenate(test_label)
    for o, m in metas.items():
        if not (np.array_equal(m["test_task"], test_task) and np.array_equal(m["test_label"], test_label)):
            raise RuntimeError(f"{bench} offset {o}: test order/labels differ from the expert bank")
    timing = {"load_s": t_load, "encode_train_s": t_enc_train, "kcenter_s": t_kc, "encode_test_s": t_enc_test,
              "n_train": int(n_train), "n_test": int(len(test_task)), "test_tokens_stored": bool(store_tokens),
              "encode_ms_per_image": 1000.0 * (t_enc_train + t_enc_test) / (n_train + len(test_task))}
    tmp = G.CACHE / f".{bench}_banks.tmp.npz"
    np.savez_compressed(
        tmp, concepts=np.asarray(names), train_desc=np.concatenate(train_desc), train_task=np.concatenate(train_task),
        timing=json.dumps(timing),
        **{f"banks_offset_{o}": np.stack(banks[o]) for o in G.OFFSETS},
        **{f"kcenter_seed_offset_{o}": np.int64(seeds[o] + G.KCENTER_SEED_SHIFT) for o in G.OFFSETS},
        **{f"n_fit_patches_offset_{o}": np.asarray(n_fit_patches[o]) for o in G.OFFSETS})
    tmp.replace(bank_path)
    tmp = G.CACHE / f".{bench}_test_tokens.tmp.npz"
    extra = {"tokens": np.concatenate(test_tok)} if store_tokens else {}
    np.savez_compressed(tmp, desc=np.concatenate(test_desc), test_task=test_task, test_label=test_label, **extra)
    tmp.replace(tok_path)
    logger.info("%s: written (%.0fs total) %s", bench, time.time() - t0, timing)
    return timing


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    G.ensure_dirs()
    benches = sys.argv[1:] or G.BENCHMARKS
    dev = G.device_name()
    logger.info("device %s", dev)
    enc = G.resnet18_encoder(dev)
    seeds = G.run_seeds()
    for b in benches:
        extract(b, enc, seeds)


if __name__ == "__main__":
    main()
