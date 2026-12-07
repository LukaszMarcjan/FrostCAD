"""Backward transfer and forgetting for the rows of tab:baselines, from recorded results only.

Usage (from the repo root):
    python3 paper/bwt/compute_bwt.py --repo DIR_WITH_RUNS [--article PATH/article.tex] [--workers 5] [--out DIR]

Writes bwt.json and table_bwt.tex to --out (default out/bwt). No training, no GPU.

Definitions (R[t][j] = AUROC on product j after learning step t; products in task order;
t, j = 1..T; R[j][j] taken at the step where product j was learned):
    BWT        = 1/(T-1) * sum_{j<T} (R[T][j] - R[j][j])                      (GEM, Lopez-Paz and Ranzato 2017)
    Forgetting = 1/(T-1) * sum_{j<T} (max_{l=j..T-1} R[l][j] - R[T][j])        (Chaudhry et al. 2018)
Entries that are NaN are skipped; the mean is then over the products that remain.
fepools.metrics.continual.backward_transfer / forgetting_measure are deliberately NOT used: the
first divides by T(T-1)/2 instead of T-1, the second takes the max over all rows, also those
before the product was learned.

Sources (the same runs gen_tables.py reads for tab:baselines):
  * single continual detectors: runs/cl_baselines/<b>/resnet18/<method>/*.json, square
    concept_metric_callback matrices (outer key = learned concept = training step, inner key =
    evaluated concept; concepts_order = training order). STFPM naive/replay ONLY from *_bnfix.
  * UCAD and ReplayCAD (reduced): runs/multi_expert/<b>/*/*/min_score_grow1e9_*me-{ucad,replaycad}_*/*.json,
    rectangular matrices (rows step_0..step_{T-1}, columns test concepts, first_seen_step maps
    a concept to the step that learned it). ReplayCAD on MVTec AD and DAGM only from the
    step-keyed mask reruns (_mstep, _mstep_evfinal), as in gen_tables.py.
  * pools: runs/bank/<b>/resnet18/<family>/offset_<k>/ re-evaluated after every step by
    routed_pool_step_matrix() below (new; bank_policies.py is used unchanged).
A cell needs three completed seeds, as in tab:baselines.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.abspath(os.path.join(HERE, "..", ".."))  # repository root (holds runs/ after the experiments)
sys.path.insert(0, os.path.join(DEFAULT_REPO, "src"))
from fepools.analysis import bank_policies as bp  # noqa: E402  (used unchanged)

BENCH = [("mvtec", "MVTec AD"), ("visa", "VisA"), ("mpdd", "MPDD"), ("dagm", "DAGM"), ("btech", "BTech")]
BENCH5 = [b for b, _ in BENCH]
SEED_OF_OFFSET = {"offset_0": 33158374, "offset_1": 1465339467, "offset_2": 1273345680}

# Same rows and run patterns as gen_tables.py (tab:baselines).
CL = [
    ("PaDiM CL", "runs/cl_baselines/{b}/resnet18/padim_cl_buf0.2/*.json"),
    ("PatchCore CL", "runs/cl_baselines/{b}/resnet18/patchcore_cl_buf0.2/*.json"),
    ("CFA CL, full history", "runs/cl_baselines/{b}/resnet18/cfa_cl-full_buf0.2/*.json"),
    ("CFA CL, bounded", "runs/cl_baselines/{b}/resnet18/cfa_cl-bounded_buf0.2/*.json"),
    ("STFPM, naive", "runs/cl_baselines/{b}/resnet18/stfpm_naive_buf0.2_bnfix/*.json"),
    ("STFPM, replay", "runs/cl_baselines/{b}/resnet18/stfpm_replay_buf0.2_bnfix/*.json"),
    ("FastFlow, naive", "runs/cl_baselines/{b}/resnet18/fastflow_naive_buf0.2/*.json"),
    ("FastFlow, replay", "runs/cl_baselines/{b}/resnet18/fastflow_replay_buf0.2/*.json"),
    ("UCAD", "runs/multi_expert/{b}/*/*/min_score_grow1e9_*me-ucad_seed-123/*.json"),
    ("ReplayCAD, reduced", "runs/multi_expert/{b}/*/*/min_score_grow1e9_*me-replaycad_*/*.json"),
]
RC_NAME = "ReplayCAD, reduced"
RC_MASKFIX = {
    "mvtec": "runs/multi_expert/mvtec/*/*/min_score_grow1e9_*me-replaycad_*_mstep_seed-123/*.json",
    "dagm": "runs/multi_expert/dagm/*/*/min_score_grow1e9_*me-replaycad_*_mstep_evfinal_seed-123/*.json",
}
RC_OLD = ("runs/multi_expert/{b}/*/*/min_score_grow1e9_v1_asg-round_robin_me-replaycad_rclite-c2000-i10-s100"
          "_seed-123/*.json")
POOLS = [("padim", "PaDiM only"), ("patchcore", "PatchCore only"), ("cfa", "CFA only"),
         ("fastflow", "FastFlow only"), ("stfpm", "STFPM only"), ("5-family", "Five families")]


# ------------------------------------------------------------------ metrics (own implementation)

def _finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and np.isfinite(x)


def bwt(R: np.ndarray) -> float:
    """GEM backward transfer; R is T x T, rows = steps, columns = products in task order."""
    T = R.shape[0]
    d = [R[T - 1, j] - R[j, j] for j in range(T - 1) if _finite(R[T - 1, j]) and _finite(R[j, j])]
    return float(np.mean(d)) if d else float("nan")


def forgetting(R: np.ndarray) -> float:
    """Chaudhry et al. forgetting; max over the steps l = j..T-1 after product j was learned."""
    T = R.shape[0]
    d = []
    for j in range(T - 1):
        col = [R[l, j] for l in range(j, T - 1) if _finite(R[l, j])]
        if col and _finite(R[T - 1, j]):
            d.append(max(col) - R[T - 1, j])
    return float(np.mean(d)) if d else float("nan")


def final_avg(R: np.ndarray) -> float:
    v = [x for x in R[-1] if _finite(x)]
    return float(np.mean(v)) if v else float("nan")


def _self_test() -> List[str]:
    """Hand-checkable cases; raises on mismatch."""
    out = []
    R = np.array([[0.9, 0.1, 0.2],
                  [0.7, 0.8, 0.3],
                  [0.6, 0.85, 0.95]])
    # BWT = ((0.6-0.9) + (0.85-0.8)) / 2 = -0.125 ; F = ((0.9-0.6) + (0.8-0.85)) / 2 = 0.125
    assert abs(bwt(R) - (-0.125)) < 1e-12 and abs(forgetting(R) - 0.125) < 1e-12
    R2 = np.array([[0.9, np.nan, 0.2],
                   [0.95, 0.8, 0.3],
                   [0.6, np.nan, 0.95]])
    # product 2 skipped (NaN after the last step): BWT = 0.6 - 0.9 = -0.3 ; F = max(0.9, 0.95) - 0.6 = 0.35
    assert abs(bwt(R2) - (-0.3)) < 1e-12 and abs(forgetting(R2) - 0.35) < 1e-12
    out.append("synthetic 3x3 and NaN cases: ok")
    return out


def _hand_check(repo: str) -> str:
    """One real matrix checked by hand: PaDiM CL, MPDD, seed 1273345680 (T = 6).

    Only metal_plate (product 5) changes after it is learned: R[5][5] = 0.4517876489707475 at
    its own step, R[6][5] = 0.4550379198266522 after the last one; products 1-4 are constant.
    BWT = (0.4550379198266522 - 0.4517876489707475) / 5 = 0.00065005; forgetting = -0.00065005
    (max over l = 5..5 is R[5][5]). The library BackwardTransfer stored in the file is
    0.00021668 = 0.0032503 / 15, i.e. divided by T(T-1)/2.
    """
    f = os.path.join(repo, "runs/cl_baselines/mpdd/resnet18/padim_cl_buf0.2/"
                           "padim_cl_both_train-quantile-0p95_seed_1273345680.json")
    if not os.path.exists(f):
        return "hand check skipped (file missing)"
    R, _ = square_matrix(json.load(open(f))["concept_metric_callback_ROC-AUC"])
    hand = (0.4550379198266522 - 0.4517876489707475) / 5
    assert abs(bwt(R) - hand) < 1e-12 and abs(forgetting(R) + hand) < 1e-12, (bwt(R), forgetting(R))
    return f"hand check PaDiM CL / MPDD / seed 1273345680: BWT {bwt(R):.8f} = hand {hand:.8f}: ok"


# ------------------------------------------------------------------ run readers

def square_matrix(cb: dict):
    """concept_metric_callback: outer key = learned concept (training step), inner = evaluated."""
    order = list(cb["concepts_order"])
    mm = cb["metric_matrix"]
    if list(mm.keys()) != order:
        raise ValueError("outer keys of metric_matrix are not concepts_order")
    R = np.full((len(order), len(order)), np.nan)
    for t, learned in enumerate(order):
        for j, c in enumerate(order):
            v = mm[learned].get(c)
            R[t, j] = np.nan if v is None else float(v)
    return R, order


def rect_matrix(cb: dict):
    """rectangular_*callback for a 1xN schedule: rows step_0..step_{T-1}, columns concepts.

    Returns (None, reason) when the run was not evaluated after every step."""
    fs = cb.get("first_seen_step") or {}
    mm = cb["metric_matrix"]
    order = sorted(fs, key=lambda c: fs[c])
    T = len(order)
    if sorted(fs.values()) != list(range(T)):
        raise ValueError("first_seen_step is not one new concept per step")
    rows = list(mm.keys())
    if rows != [f"step_{t}" for t in range(T)]:
        return None, "evaluated after " + ", ".join(rows) + " only (eval_final_only run)"
    R = np.full((T, T), np.nan)
    for t in range(T):
        for j, c in enumerate(order):
            v = mm[f"step_{t}"].get(c)
            R[t, j] = np.nan if v is None else float(v)
    return (R, order), None


def read_run(path: str) -> Optional[dict]:
    try:
        j = json.load(open(path))
    except Exception:
        return None
    state = j.get("run_status", {}).get("state")
    if state not in (None, "completed"):
        return {"path": path, "state": state}
    ik = [k for k in j if k.endswith("ROC-AUC") and "pixel" not in k.lower()
          and isinstance(j[k], dict) and "metric_matrix" in j[k]]
    pk = [k for k in j if k.endswith("Pixel-ROC-AUC") and isinstance(j[k], dict) and "metric_matrix" in j[k]]
    if not ik:
        return {"path": path, "state": "no image matrix"}
    seed = j.get("run_config", {}).get("seed")
    rec = {"path": path, "state": "completed", "seed": seed}
    for level, keys in (("image", ik), ("pixel", pk)):
        if not keys:
            continue
        cb = j[keys[0]]
        if keys[0].startswith("rectangular"):
            res, why = rect_matrix(cb)
            if res is None:
                rec[level] = {"no_per_step_matrix": why,
                              "final_avg": float(np.nanmean([v for v in list(cb["metric_matrix"].values())[-1].values()
                                                              if v is not None]))}
                continue
            R, order = res
        else:
            R, order = square_matrix(cb)
        rec[level] = {"bwt": bwt(R), "forgetting": forgetting(R), "final_avg": final_avg(R),
                      "T": int(R.shape[0]), "task_order": order,
                      "n_nan": int(np.isnan(R[np.tril_indices(R.shape[0])]).sum())}
        if level == "image":
            lib = cb.get("metrics", {}).get("BackwardTransfer")
            if lib is not None:
                rec[level]["library_BackwardTransfer_not_used"] = lib
    return rec


def collect_single(repo: str, pattern: str) -> dict:
    runs = [read_run(f) for f in sorted(glob.glob(os.path.join(repo, pattern)))]
    runs = [r for r in runs if r is not None]
    done = [r for r in runs if r["state"] == "completed"]
    return {"completed": done, "other": [{"path": os.path.relpath(r["path"], repo), "state": r["state"]}
                                         for r in runs if r["state"] != "completed"]}


# ------------------------------------------------------------------ pools

def load_bank_scores(path: str) -> Optional[dict]:
    """bank_policies.load_bank restricted to what image routing needs (no maps, no masks)."""
    if not os.path.exists(os.path.join(path, ".done")):
        return None
    m = np.load(os.path.join(path, "meta.npz"))
    meta = {k: m[k] for k in ("concepts", "test_task", "test_label", "cal_task")}
    t = len(meta["concepts"])
    meta["fit_idx"] = [m[f"fit_idx_{i}"] for i in range(t)]
    meta["cal_idx"] = [m[f"cal_idx_{i}"] for i in range(t)]
    feats = dict(np.load(os.path.join(path, "features.npz")))
    experts = []
    for f in sorted(glob.glob(os.path.join(path, "expert_*.npz"))):
        e = np.load(f)
        experts.append({k: e[k] for k in ("fit_scores", "cal_scores", "test_scores")})
    if len(experts) != t:
        return None
    return {"meta": meta, "feats": feats, "experts": experts}


def routed_pool_step_matrix(pool: dict) -> np.ndarray:
    """Image AUROC of a pool of frozen experts after every learning step (new, additive).

    After step t (0-based) the pool holds the experts of products 0..t in task order; the
    domain router picks, for each test image, the nearest of their centroids only (cosine on
    ImageNet-normalised ResNet-18 descriptors of the fit images, as bank_policies.evaluate_pool);
    the image score is the chosen expert's z-score with mean and sd of its own held-out
    normals. R[t, j] is the AUROC on product j's test images for j <= t; NaN for j > t.
    The last row equals evaluate_pool's "img AUROC: domain router" per product.
    """
    meta, ex = pool["meta"], pool["experts"]
    T = len(meta["concepts"])
    task, y, cal_task = meta["test_task"], meta["test_label"].astype(int), meta["cal_task"]
    S = np.stack([e["test_scores"] for e in ex])                      # T x N
    own_cal = [ex[k]["cal_scores"][cal_task == k] for k in range(T)]
    mu_ho = np.array([c.mean() for c in own_cal]); sd_ho = np.array([c.std() + 1e-8 for c in own_cal])
    Z_ho = (S - mu_ho[:, None]) / sd_ho[:, None]
    idx = np.arange(S.shape[1])
    fit_d, _, test_d = bp.descriptors(pool)
    cent = bp.unit(np.stack([d.mean(axis=0) for d in fit_d]))
    sim = test_d @ cent.T                                              # N x T, same product as evaluate_pool
    R = np.full((T, T), np.nan)
    for t in range(T):
        chosen = np.argmax(sim[:, : t + 1], axis=1)
        z = Z_ho[chosen, idx]
        for j in range(t + 1):
            sel = task == j
            if len(np.unique(y[sel])) == 2:
                R[t, j] = roc_auc_score(y[sel], z[sel])
    return R


def pool_work(item):
    bench, off, repo = item
    root = os.path.join(repo, "runs", "bank", bench, "resnet18")
    banks = {}
    for fam in bp.POOL_ORDER:
        b = load_bank_scores(os.path.join(root, fam, off))
        if b is not None:
            banks[fam] = b
    out = {}
    for pool_name, _ in POOLS:
        pool = bp.assemble(banks, pool_name) if banks else None
        if pool is None:
            continue
        R = routed_pool_step_matrix(pool)
        out[pool_name] = {"bwt": bwt(R), "forgetting": forgetting(R), "final_avg": final_avg(R),
                          "T": int(R.shape[0]), "task_order": [str(c) for c in pool["meta"]["concepts"]],
                          "families": pool["families"],
                          "R": [[None if np.isnan(v) else float(v) for v in row] for row in R]}
    return bench, off, out


# ------------------------------------------------------------------ article table (for the sanity check)

def article_cells(path: Optional[str]) -> Dict[str, List[str]]:
    if not path or not os.path.exists(path):
        return {}
    t = open(path).read()
    i = t.index("\\label{tab:baselines}")
    block = t[i: t.index("\\end{table*}", i)]
    rows = {}
    for line in block.splitlines():
        line = line.strip()
        if line.startswith("%") or "&" not in line or not line.endswith("\\\\"):
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        clean = [re.sub(r"\\(best|pending)\{([^}]*)\}", r"\2", c) for c in cells]
        rows[clean[0]] = clean[1:]
    return rows


# ------------------------------------------------------------------ formatting

def fmt(v: Optional[float]) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return r"\pending{--}"
    s = f"{v:.3f}"
    if s in ("-0.000", "0.000"):
        return "0.000"
    return f"$-${s[1:]}" if s.startswith("-") else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--article", default=None, help="article.tex, to compare final values with tab:baselines")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=os.path.join("out", "bwt"))
    ap.add_argument("--results", default=os.path.join("out", "results"),
                    help="output folder of paper_numbers.py, for the check of the last step")
    args = ap.parse_args()
    repo = args.repo
    log = _self_test() + [_hand_check(repo)]

    res = {"definitions": {
        "R": "R[t][j] = AUROC on product j after learning step t; rows = steps, columns = products in task order",
        "bwt": "1/(T-1) * sum_{j=1}^{T-1} (R[T][j] - R[j][j])  (GEM, Lopez-Paz and Ranzato 2017)",
        "forgetting": "1/(T-1) * sum_{j=1}^{T-1} (max_{l=j..T-1} R[l][j] - R[T][j])  (Chaudhry et al. 2018)",
        "nan": "NaN entries skipped; mean over the remaining products",
        "cell": "mean over seeds; a cell needs 3 completed seeds with a per-step matrix (as tab:baselines)",
        "pool_pixel": "0 by construction: every test image is scored with the maps of its own frozen expert",
    }, "methods": {}, "sanity_check": {}, "notes": []}

    # ---------------- single continual detectors
    for name, pat in CL:
        entry = {"kind": "single"}
        for b in BENCH5:
            cell = {}
            if name == RC_NAME and b in RC_MASKFIX:
                got = collect_single(repo, RC_MASKFIX[b])
                cell["source_pattern"] = RC_MASKFIX[b]
                old = collect_single(repo, RC_OLD.format(b=b))
                if old["completed"]:
                    cell["superseded_runs_not_in_table"] = {
                        "pattern": RC_OLD.format(b=b),
                        "why": "per-product SAM mask policy did not apply (step_k concept names); being recomputed",
                        "seeds": {str(r["seed"]): {lv: {k: r[lv][k] for k in ("bwt", "forgetting", "final_avg")}
                                                   for lv in ("image", "pixel") if lv in r and "bwt" in r[lv]}
                                  for r in old["completed"]}}
            else:
                got = collect_single(repo, pat.format(b=b))
                cell["source_pattern"] = pat.format(b=b)
            done = got["completed"]
            cell["not_completed"] = got["other"]
            cell["seeds"] = {}
            for r in done:
                s = {"file": os.path.relpath(r["path"], repo)}
                for lv in ("image", "pixel"):
                    if lv in r:
                        s[lv] = r[lv]
                cell["seeds"][str(r["seed"])] = s
            per_step = [r for r in done if "image" in r and "bwt" in r["image"]]
            if len(done) >= 3 and len(per_step) < 3:
                cell["status"] = "no per-step matrix"
                cell["note"] = done[0]["image"].get("no_per_step_matrix", "")
            elif len(per_step) < 3:
                cell["status"] = f"pending ({len(per_step)} of 3 seeds with a per-step matrix)"
                if name == RC_NAME and b in RC_MASKFIX:
                    cell["note"] = "rerun with the step-keyed mask policy not finished"
            else:
                cell["status"] = "ok"
                mean = {}
                for lv in ("image", "pixel"):
                    vals = [r[lv] for r in per_step if lv in r and "bwt" in r[lv]]
                    if len(vals) >= 3:
                        mean[lv] = {k: float(np.nanmean([v[k] for v in vals])) for k in ("bwt", "forgetting", "final_avg")}
                cell["mean"] = mean
                cell["n_seeds"] = len(per_step)
            entry[b] = cell
        res["methods"][name] = entry

    # ---------------- pools
    items = [(b, off, repo) for b in BENCH5 for off in SEED_OF_OFFSET]
    with Pool(args.workers) as p:
        pool_out = p.map(pool_work, items)
    for pool_name, label in POOLS:
        entry = {"kind": "pool", "pool": pool_name}
        for b in BENCH5:
            seeds = {}
            for bench, off, out in pool_out:
                if bench == b and pool_name in out:
                    seeds[str(SEED_OF_OFFSET[off])] = dict(out[pool_name], offset=off)
            cell = {"seeds": seeds, "source": f"runs/bank/{b}/resnet18/<family>/offset_*"}
            if len(seeds) >= 3:
                cell["status"] = "ok"
                cell["n_seeds"] = len(seeds)
                cell["mean"] = {"image": {k: float(np.mean([s[k] for s in seeds.values()]))
                                          for k in ("bwt", "forgetting", "final_avg")},
                                "pixel": {"bwt": 0.0, "forgetting": 0.0, "by_construction": True}}
            else:
                cell["status"] = f"pending ({len(seeds)} of 3 seeds)"
            entry[b] = cell
        res["methods"][label] = entry

    # ---------------- sanity check: last row vs the final-step evaluation and the article
    art = article_cells(args.article)
    all_ok = True
    for pool_name, label in POOLS:
        for bi, b in enumerate(BENCH5):
            cell = res["methods"][label][b]
            per_seed = []
            for seed, s in cell["seeds"].items():
                rj = json.load(open(os.path.join(args.results,
                                                 f"{b}__resnet18__{s['offset']}.json")))
                ref = rj["pools"][pool_name]["img AUROC: domain router"]
                per_seed.append((seed, s["final_avg"], ref, abs(s["final_avg"] - ref)))
            mine = float(np.mean([x[1] for x in per_seed]))
            ref_mean = float(np.mean([x[2] for x in per_seed]))
            table = art.get(label, [None] * 10)[2 * bi] if art else None
            ok = f"{mine:.3f}" == f"{ref_mean:.3f}" and (table is None or f"{mine:.3f}" == table)
            all_ok &= ok
            res["sanity_check"][f"{label} / {b}"] = {
                "last_row_mean": mine, "results_json_mean": ref_mean, "article_table": table,
                "max_abs_diff_per_seed": max(x[3] for x in per_seed), "match_3_decimals": ok}
            if not ok:
                cell["status"] = "FAILED sanity check"
                cell.pop("mean", None)
    # the single detectors' last rows must give tab:baselines too
    for name, _ in CL:
        for bi, b in enumerate(BENCH5):
            cell = res["methods"][name][b]
            if cell.get("status") != "ok" or not art or name not in art:
                continue
            for li, lv in enumerate(("image", "pixel")):
                if lv in cell["mean"]:
                    mine = f"{cell['mean'][lv]['final_avg']:.3f}"
                    table = art[name][2 * bi + li]
                    ok = mine == table
                    res["sanity_check"][f"{name} / {b} / {lv}"] = {"last_row_mean": mine, "article_table": table,
                                                                    "match_3_decimals": ok}
                    if not ok:
                        res["notes"].append(f"{name} on {b} ({lv}): last row {mine} vs table {table}")
    res["sanity_check"]["all_pools_match"] = bool(all_ok)

    # ---------------- table
    def cells_for(label):
        out = []
        for b in BENCH5:
            cell = res["methods"][label][b]
            if cell.get("status") != "ok":
                out += [r"\pending{--}", r"\pending{--}"]
                continue
            img = cell["mean"].get("image", {}).get("bwt")
            if res["methods"][label]["kind"] == "pool":
                out += [fmt(img), "0"]
            else:
                pix = cell["mean"].get("pixel", {}).get("bwt")
                out += [fmt(img), fmt(pix)]
        return " & ".join(out)

    rows = [r"\multicolumn{11}{l}{\emph{Single continual detectors}} \\"]
    rows += [f"{name} & {cells_for(name)} \\\\" for name, _ in CL]
    rows += [r"\midrule", r"\multicolumn{11}{l}{\emph{Pools with the domain router}} \\"]
    for pool_name, label in POOLS:
        if pool_name == "5-family":
            rows.append(r"\midrule")
        rows.append(f"{label} & {cells_for(label)} \\\\")
    tex = r"""\begin{table*}[t]
\caption{Backward transfer of the single continual detectors and of the pools of frozen experts
under the domain router, image and pixel AUROC, mean over three seeds. With $R_{t,j}$ the AUROC
on product $j$ after learning step $t$ of $T$, $\mathrm{BWT} = \frac{1}{T-1}\sum_{j=1}^{T-1}
(R_{T,j} - R_{j,j})$. Negative values mean forgetting. The pools are evaluated after every step
with the experts and router centroids of the products learned so far. Each test image is scored
at the pixel level with the maps of its own frozen expert, so the pixel BWT of the pools is zero
by construction. Gray: being recomputed or not evaluated after every step.}
\label{tab:bwt}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l cc cc cc cc cc}
\toprule
& \multicolumn{2}{c}{MVTec AD} & \multicolumn{2}{c}{VisA} & \multicolumn{2}{c}{MPDD} & \multicolumn{2}{c}{DAGM} & \multicolumn{2}{c}{BTech} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Method & Image & Pixel & Image & Pixel & Image & Pixel & Image & Pixel & Image & Pixel \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
%s\end{table*}
""" % ("\n".join(rows), "".join(
        f"% TODO (on-going): {name} on {b}: {res['methods'][name][b]['status']}"
        + (f" ({res['methods'][name][b]['note']})" if res['methods'][name][b].get('note') else "") + "\n"
        for name in [n for n, _ in CL] + [l for _, l in POOLS] for b in BENCH5
        if res["methods"][name][b].get("status") != "ok"))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bwt.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(os.path.join(args.out, "table_bwt.tex"), "w") as fh:
        fh.write(tex)

    # ---------------- console summary
    for line in log:
        print("self-test:", line)
    print("sanity check (pools, last row vs results JSON and article):")
    for k, v in res["sanity_check"].items():
        if isinstance(v, dict) and "results_json_mean" in v:
            print(f"  {k:28s} mine {v['last_row_mean']:.4f}  json {v['results_json_mean']:.4f}  "
                  f"table {v['article_table']}  max|diff| {v['max_abs_diff_per_seed']:.1e}  "
                  f"{'ok' if v['match_3_decimals'] else 'MISMATCH'}")
    bad = [k for k, v in res["sanity_check"].items() if isinstance(v, dict) and "results_json_mean" not in v
           and not v["match_3_decimals"]]
    print("single detectors, last row vs article:", "all match" if not bad else f"MISMATCH {bad}")
    print("\nimage BWT / forgetting (mean over seeds):")
    for name in [n for n, _ in CL] + [l for _, l in POOLS]:
        row = []
        for b in BENCH5:
            c = res["methods"][name][b]
            if c.get("status") == "ok":
                m = c["mean"]["image"]
                row.append(f"{b} {m['bwt']:+.3f}/{m['forgetting']:+.3f}")
            else:
                row.append(f"{b} --")
        print(f"  {name:22s} " + "  ".join(row))


if __name__ == "__main__":
    main()
