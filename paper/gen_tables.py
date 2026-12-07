"""LaTeX tables for the Results section, straight from the paper_numbers.py JSONs.

    python gen_tables.py RESULTS_DIR HALVES_JSON OUT_TEX
Missing groups are left as '--' and listed on stderr.
"""
import collections
import glob
import json
import sys

import numpy as np

RES, HALVES, OUT = sys.argv[1:4]
BB_MB = 11.15  # one copy of the shared ResNet-18 backbone (stages 1-3, float32)
BENCH = [("mvtec", "MVTec AD"), ("visa", "VisA"), ("mpdd", "MPDD"), ("dagm", "DAGM"), ("btech", "BTech")]
FAM = [("padim", "PaDiM"), ("patchcore", "PatchCore"), ("cfa", "CFA"), ("fastflow", "FastFlow"), ("stfpm", "STFPM")]

data = collections.defaultdict(lambda: collections.defaultdict(dict))  # (bench, variant) -> pool -> off -> r
for f in sorted(glob.glob(f"{RES}/*.json")):
    d = json.load(open(f))
    for pool, r in d["pools"].items():
        data[(d["benchmark"], d["variant"])][pool][d["offset"]] = r
missing = []


def vals(bench, key, pool="5-family", variant="resnet18", offsets=None):
    runs = data.get((bench, variant), {}).get(pool, {})
    if offsets is not None:
        runs = {o: r for o, r in runs.items() if o in offsets}
    v = [r.get(key) for r in runs.values()]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        missing.append((bench, variant, pool, key))
    return np.array(v, dtype=float)


def f3(bench, key, **kw):
    v = vals(bench, key, **kw)
    return "--" if len(v) == 0 else f"{v.mean():.3f}"


def f2(bench, key, **kw):
    v = vals(bench, key, **kw)
    return "--" if len(v) == 0 else f"{v.mean():.2f}"


def sdmax(keys, pool="5-family", variant="resnet18"):
    m = 0.0
    for b, _ in BENCH:
        for k in keys:
            v = vals(b, k, pool=pool, variant=variant)
            if len(v) > 1:
                m = max(m, v.std(ddof=1))
    return m


def nseeds(b, pool="5-family", variant="resnet18"):
    return len(data.get((b, variant), {}).get(pool, {}))


def n_products(b):
    runs = data.get((b, "resnet18"), {}).get("5-family", {})
    for r in runs.values():
        return len(r.get("per_product", []))
    return 0


out = []
# ------------------------------------------------------------------ routing
R = ["domain router", "score rule, in-sample z", "score rule, held-out z"]
rows = []
for b, name in BENCH:
    acc = " & ".join(f"{f2(b, 'route acc normal: ' + r)} / {f2(b, 'route acc anomalous: ' + r)}" for r in R)
    auc = " & ".join(f3(b, "img AUROC: " + r) for r in ["task identity"] + R)
    rows.append(f"{name} & {nseeds(b)} & {acc} & {auc} \\\\")
sd = sdmax([f"img AUROC: {r}" for r in ["task identity"] + R])
out.append(r"""\begin{table*}[t]
\caption{Routing in the five-family pool after the last task. Left: routing accuracy on
normal / anomalous test images. Right: image AUROC on the z-score of the chosen expert,
per product and averaged. Domain: domain router; Min.\ score, $F$ / $H$: minimum-score
rule with z-scores computed on the training images $F$ or on the held-out images $H$;
Task id: task-identity routing. Image AUROC uses the z-scores on $F$ for Min.\ score, $F$
and those on $H$ for all other columns. Mean over seeds.
The standard deviation of image AUROC is at most %.3f.}
\label{tab:routing}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{lc ccc cccc}
\toprule
& & \multicolumn{3}{c}{Routing accuracy, normal / anomalous} & \multicolumn{4}{c}{Image AUROC} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
Benchmark & Seeds & Domain & Min.\ score, $F$ & Min.\ score, $H$ & Task id & Domain & Min.\ score, $F$ & Min.\ score, $H$ \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % (sd, "\n".join(rows)))

# ------------------------------------------------------------------ homogeneous pools, image AUROC
rows = []
for b, name in BENCH:
    cells = []
    for p, _ in FAM:
        cells.append(f"{f3(b, 'img AUROC: domain router', pool=p)} / {f3(b, 'img AUROC: score rule, in-sample z', pool=p)}")
    cells.append(f"{f3(b, 'img AUROC: domain router')} / {f3(b, 'img AUROC: score rule, in-sample z')}")
    rows.append(f"{name} & " + " & ".join(cells) + r" \\")
out.append(r"""\begin{table*}[t]
\caption{Image AUROC of every pool under the domain router / the score rule with in-sample
calibration (mean over three seeds). Single-family pools use one family for every product;
the five-family pool assigns the families to the products round-robin.}
\label{tab:pools}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l cccccc}
\toprule
Benchmark & PaDiM & PatchCore & CFA & FastFlow & STFPM & Five families \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % "\n".join(rows))

# ------------------------------------------------------------------ alarms
rows = []
for b, name in BENCH:
    tq = " & ".join(f2(b, k) for k in ["FPR mean: train-quantile", "FPR max: train-quantile", "recall: train-quantile"])
    cf = " & ".join(f2(b, k) for k in ["FPR mean: conformal", "FPR max: conformal",
                                        "share of products FPR<=0.08: conformal", "recall: conformal"])
    un = vals(b, "products with alpha unattainable")
    unt = "--" if len(un) == 0 else f"{int(round(un.mean()))}/{n_products(b)}"
    rows.append(f"{name} & {tq} & {cf} & {unt} \\\\")
out.append(r"""\begin{table*}[t]
\caption{Image alarms of the five-family pool under the domain router, mean over seeds.
Quantile on $F$: threshold at a quantile of the expert's scores on its training images $F$;
FPR and max: false-alarm rate, i.e., the share of a product's normal test images with an
alarm, as mean and maximum over the products of a seed; $\le 0.08$: share of products with
FPR at most 0.08 (criterion~(a)); recall: share of anomalous test images with an alarm;
unatt.: products with fewer than 19 held-out images, which cannot raise an alarm at
$\alpha = 0.05$.}
\label{tab:alarms}
\small
\begin{tabular}{l ccc cccc c}
\toprule
& \multicolumn{3}{c}{Quantile on $F$, 0.95} & \multicolumn{4}{c}{Conformal, $\alpha = 0.05$} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Benchmark & FPR & max & recall & FPR & max & $\le 0.08$ & recall & unatt. \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % "\n".join(rows))

# ------------------------------------------------------------------ masks
rows = []
for b, name in BENCH:
    rows.append(f"{name} & " + " & ".join(f3(b, k) for k in ["pixel AUROC (own expert)", "BH pixel FDR on anomalous",
                                                               "BH pixel recall", "BH any-pixel alarm on normals"]) + r" \\")
out.append(r"""\begin{table}[t]
\caption{Defect masks of the five-family pool, with maps at $112 \times 112$ and the
Benjamini--Hochberg procedure at $q = 0.05$. FDR and recall: observed false-discovery rate and recall on anomalous images;
normals: share of normal test images with a non-empty mask. Mean over seeds.}
\label{tab:masks}
\small
\begin{tabular}{lcccc}
\toprule
Benchmark & Pixel AUROC & FDR & Recall & Normals \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))

# ------------------------------------------------------------------ growth
rows = []
for b, name in BENCH:
    cells = [f"{f2(b, 'domain test: spawn correct')} / {f2(b, 'domain test: update correct')}"]
    for cal in ("in-sample", "held-out"):
        for lam in ("0", "1"):
            cells.append(f"{f2(b, f'delta rule {cal} d={lam}: spawn correct')} / {f2(b, f'delta rule {cal} d={lam}: update correct')}")
    rows.append(f"{name} & " + " & ".join(cells) + r" \\")
out.append(r"""\begin{table*}[t]
\caption{Pool growth decisions in the five-family pool. Entries give the share of correct
decisions to add a new expert and to update an expert, as new / update, on batches of 16
held-out images, or on all held-out images of a product with fewer. Under the minimum-score
rule, a batch joins the expert with the lowest mean z-score if that mean is at most $\lambda$, with
z-scores computed on the training images $F$ or on the held-out images $H$. Mean over seeds.}
\label{tab:growth}
\small
\begin{tabular}{l c cc cc}
\toprule
& & \multicolumn{2}{c}{Min.\ score, $F$} & \multicolumn{2}{c}{Min.\ score, $H$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Benchmark & Domain test & $\lambda = 0$ & $\lambda = 1$ & $\lambda = 0$ & $\lambda = 1$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % "\n".join(rows))

# ------------------------------------------------------------------ halves
H = json.load(open(HALVES))
rows = []
for b, name in [("mpdd", "MPDD"), ("visa", "VisA")]:
    for p, pn in FAM:
        r = H.get(f"{b}|{p}")
        if r is None:
            rows.append(f"{name} & {pn} & -- & -- & -- & -- \\\\")
            continue
        rows.append(f"{name} & {pn} & {r['upd']:.3f} & {r['dup']:.3f} & {r['half']:.3f} & {r['ratio']:.2f} \\\\")
    if b == "mpdd":
        rows.append(r"\midrule")
out.append(r"""\begin{table}[t]
\caption{Update or duplicate. Update: one expert fitted on both halves of a product's fit
images; duplicate: one expert per half, combined by the lower held-out z-score; one half:
mean AUROC of a single half. Image AUROC on the product's own test images; bytes: update
over duplicate, beyond the shared backbone. Mean over products and three seeds.}
\label{tab:halves}
\small
\begin{tabular}{llcccc}
\toprule
Benchmark & Family & Update & Duplicate & One half & Bytes \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))

# ------------------------------------------------------------------ contamination (seed 0)
rows = []
for b, name in [("mpdd", "MPDD"), ("visa", "VisA")]:
    for c, var in [("0", "resnet18"), ("0.05", "resnet18_contam0.05"), ("0.10", "resnet18_contam0.10")]:
        kw = dict(variant=var, offsets={"offset_0"})
        rows.append(f"{name} & {c} & " + " & ".join(
            f3(b, k, **kw) for k in ["img AUROC: domain router", "FPR mean: conformal", "recall: conformal",
                                      "pixel AUROC (own expert)"]) + r" \\")
    if b == "mpdd":
        rows.append(r"\midrule")
out.append(r"""\begin{table}[t]
\caption{Anomalies in the training data (contamination test, Section~\ref{sec:setup}):
five-family pool, domain router, one seed.}
\label{tab:contam}
\small
\begin{tabular}{lccccc}
\toprule
Benchmark & $c$ & Image AUROC & FPR & Recall & Pixel AUROC \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))

# ------------------------------------------------------------------ cost
rows = []
for p, pn in FAM:
    mb = []
    for b, _ in BENCH[:3]:
        v = vals(b, "MB per expert", pool=p)
        mb.append("--" if len(v) == 0 else f"{v.mean() - BB_MB:.1f}")
    lat = []
    for b, _ in BENCH[:3]:
        a = vals(b, "ms per image: router + chosen expert", pool=p)
        z = vals(b, "ms per image: all experts (score rule)", pool=p)
        lat.append("--" if len(a) == 0 else f"{a.mean():.1f} / {z.mean():.1f}")
    rows.append(f"{pn} & " + " & ".join(mb) + " & " + " & ".join(lat) + r" \\")
lat5 = []
for b, _ in BENCH[:3]:
    a = vals(b, "ms per image: router + chosen expert")
    z = vals(b, "ms per image: all experts (score rule)")
    lat5.append("--" if len(a) == 0 else f"{a.mean():.1f} / {z.mean():.1f}")
mb5 = []
for b, _ in BENCH[:3]:
    v = vals(b, "MB per expert")
    mb5.append("--" if len(v) == 0 else f"{v.mean() - BB_MB:.1f}")
rows.append(r"\midrule")
rows.append("Five families & " + " & ".join(mb5) + " & " + " & ".join(lat5) + r" \\")
out.append(r"""\begin{table*}[t]
\caption{Cost per expert. Memory: MB per expert beyond one shared copy of the first three stages
of the frozen ResNet-18 (%.2f\,MB), mean over products. Latency: ms per test image of the descriptor network
and the chosen expert / of all experts, which the minimum-score rule runs, mean over seeds. Images are
scored in batches of 64 on one GPU. Family rows: the single-family pool of that family.}
\label{tab:cost}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l ccc ccc}
\toprule
& \multicolumn{3}{c}{MB per expert} & \multicolumn{3}{c}{ms per image: router + one expert / all experts} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Family & MVTec AD & VisA & MPDD & MVTec AD & VisA & MPDD \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % (BB_MB, "\n".join(rows)))

# ------------------------------------------------------------------ coreset
rows = []
for b, name in [("mpdd", "MPDD"), ("visa", "VisA")]:
    for r_, var in [("0.01", "resnet18_coreset0.01"), ("0.025", "resnet18_coreset0.025"), ("0.1", "resnet18"),
                    ("0.25", "resnet18_coreset0.25")]:
        v = vals(b, "MB per expert", pool="patchcore", variant=var)
        mb = "--" if len(v) == 0 else f"{v.mean() - BB_MB:.1f}"
        rows.append(f"{name} & {r_} & {mb} & {f3(b, 'img AUROC: domain router', pool='patchcore', variant=var)} & "
                    f"{f3(b, 'pixel AUROC (own expert)', pool='patchcore', variant=var)} \\\\")
    if b == "mpdd":
        rows.append(r"\midrule")
out.append(r"""\begin{table}[t]
\caption{PatchCore-only pool with coreset ratios from 0.01 to 0.25 (0.1 is the default): MB per
expert beyond the shared backbone, image and pixel AUROC under the domain router, three seeds.}
\label{tab:coreset}
\small
\begin{tabular}{lcccc}
\toprule
Benchmark & Coreset & MB & Image AUROC & Pixel AUROC \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows))

# ------------------------------------------------------------------ continual baselines
# Single continual detectors read from their run JSONs (image / pixel AUROC averaged over
# the products of the last row of the metric matrix, i.e. after the last task; completed
# seeds only). REPO is the directory that holds runs/ (default: the repository root, where the
# runners write runs/). One-for-More is left out (its standalone runs are faulty).
import os
REPO = os.environ.get("FEPOOLS_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BENCH5 = [b for b, _ in BENCH]


def _final_row(cb):
    mm = cb["metric_matrix"]
    last = mm[list(mm.keys())[-1]] if isinstance(mm, dict) else mm[-1]
    vals = list(last.values()) if isinstance(last, dict) else list(last)
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else np.nan


def _runs(pattern):
    img, pix = [], []
    for f in glob.glob(pattern):
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if j.get("run_status", {}).get("state") not in (None, "completed"):
            continue
        ik = [k for k in j if k.endswith("ROC-AUC") and "pixel" not in k.lower() and "metric_matrix" in j[k]]
        pk = [k for k in j if k.endswith("Pixel-ROC-AUC") and "metric_matrix" in j[k]]
        if not ik:
            continue
        img.append(_final_row(j[ik[0]]))
        pix.append(_final_row(j[pk[0]]) if pk else np.nan)
    return img, pix


def _cell(img, pix):
    if not img:
        return "-- & --"
    p = [x for x in pix if not np.isnan(x)]
    return f"{np.mean(img):.3f} & " + (f"{np.mean(p):.3f}" if p else "--")


CL = [
    ("PaDiM CL", "runs/cl_baselines/{b}/resnet18/padim_cl_buf0.2/*.json"),
    ("PatchCore CL", "runs/cl_baselines/{b}/resnet18/patchcore_cl_buf0.2/*.json"),
    ("CFA CL, full history", "runs/cl_baselines/{b}/resnet18/cfa_cl-full_buf0.2/*.json"),
    ("CFA CL, bounded", "runs/cl_baselines/{b}/resnet18/cfa_cl-bounded_buf0.2/*.json"),
    # train-mode fix: STFPM naive / replay only from the _bnfix runs (student in train mode on
    # every task); the original runs trained tasks >= 2 in eval mode. Original lines --
    # ("STFPM, naive", "runs/cl_baselines/{b}/resnet18/stfpm_naive_buf0.2/*.json"),
    # ("STFPM, replay", "runs/cl_baselines/{b}/resnet18/stfpm_replay_buf0.2/*.json"),
    ("STFPM, naive", "runs/cl_baselines/{b}/resnet18/stfpm_naive_buf0.2_bnfix/*.json"),
    ("STFPM, replay", "runs/cl_baselines/{b}/resnet18/stfpm_replay_buf0.2_bnfix/*.json"),
    ("FastFlow, naive", "runs/cl_baselines/{b}/resnet18/fastflow_naive_buf0.2/*.json"),
    ("FastFlow, replay", "runs/cl_baselines/{b}/resnet18/fastflow_replay_buf0.2/*.json"),
    ("UCAD", "runs/multi_expert/{b}/*/*/min_score_grow1e9_*me-ucad_seed-123/*.json"),
    ("ReplayCAD, reduced", "runs/multi_expert/{b}/*/*/min_score_grow1e9_*me-replaycad_*/*.json"),
]
# mask-step-alias: added -- ReplayCAD on MVTec AD and DAGM is read only from the reruns in
# which its per-product mask policy reaches the step names (directory tag _mstep; DAGM also
# _evfinal, evaluated after the last task only). The earlier runs used SAM "area" masks for
# seven MVTec AD products, and all DAGM seeds stopped at Class8. Until three reruns are in,
# the cell is grey (\pending in the article): MVTec AD shows the earlier values, DAGM "--".
RC_NAME = "ReplayCAD, reduced"
RC_MASKFIX = {
    "mvtec": "runs/multi_expert/mvtec/*/*/min_score_grow1e9_*me-replaycad_*_mstep_seed-123/*.json",
    "dagm": "runs/multi_expert/dagm/*/*/min_score_grow1e9_*me-replaycad_*_mstep_evfinal_seed-123/*.json",
}
RC_OLD = "runs/multi_expert/{b}/*/*/min_score_grow1e9_v1_asg-round_robin_me-replaycad_rclite-c2000-i10-s100_seed-123/*.json"
RC_PENDING = []
rows, todo = [r"\multicolumn{11}{l}{\emph{Single continual detectors}} \\"], []
for name, pat in CL:
    cells = []
    for b in BENCH5:
        # mask-step-alias: added --
        if name == RC_NAME and b in RC_MASKFIX:
            img, pix = _runs(os.path.join(REPO, RC_MASKFIX[b]))
            if len(img) >= 3:
                cells.append(_cell(img, pix))
                continue
            todo.append(f"{name} on {b}: rerun with the step-keyed mask policy ({len(img)} of 3 seeds)")
            old_img, old_pix = _runs(os.path.join(REPO, RC_OLD.format(b=b)))
            if len(old_img) >= 3:
                cells.append(" & ".join(r"\pending{%s}" % x for x in _cell(old_img, old_pix).split(" & ")))
            else:
                cells.append(r"\pending{--} & \pending{--}")
            RC_PENDING.append(b)
            continue
        img, pix = _runs(os.path.join(REPO, pat.format(b=b)))
        # a cell is shown only with all three seeds; partial cells stay "--" with a TODO
        if 0 < len(img) < 3:
            todo.append(f"{name} on {b} (only {len(img)} of 3 seeds)")
            img, pix = [], []
        elif not img:
            todo.append(f"{name} on {b}")
        cells.append(_cell(img, pix))
    line = f"{name} & " + " & ".join(cells) + r" \\"
    # a row without any finished run stays out of the PDF until its runs are in
    rows.append(("% TODO (on-going) row: " + line) if all(c == "-- & --" for c in cells) else line)
rows.append(r"\midrule")
rows.append(r"\multicolumn{11}{l}{\emph{Pools with the domain router}} \\")
for pool, label in (("padim", "PaDiM only"), ("patchcore", "PatchCore only"), ("cfa", "CFA only"),
                    ("fastflow", "FastFlow only"), ("stfpm", "STFPM only"), ("5-family", "Five families")):
    cells = [f"{f3(b, 'img AUROC: domain router', pool=pool)} & {f3(b, 'pixel AUROC (own expert)', pool=pool)}"
             for b in BENCH5]
    if pool == "5-family":
        rows.append(r"\midrule")
    rows.append(f"{label} & " + " & ".join(cells) + r" \\")
todo_tex = "".join(f"% TODO (on-going): not complete yet: {t}\n" for t in todo)
if any(x.startswith("ReplayCAD, reduced on mpdd") for x in todo):
    todo_tex += ("% TODO (on-going): the two finished ReplayCAD (reduced) seeds on MPDD give image AUROC\n"
                 "% below chance (0.467 and 0.461; pixel about 0.91). Check before reporting; keep '--'\n"
                 "% until three seeds exist.\n")
out.append(r"""\begin{table*}[t]
\caption{Single continual detectors and pools of frozen experts under the domain router,
image / pixel AUROC after the last task, mean over seeds. The single detectors are fitted
on all training images and their maps and masks are evaluated at $224 \times 224$. The
pools are fitted on 80\%% of the training images and their maps are evaluated at
$112 \times 112$. Halving the pools' map resolution changes their pixel AUROC by at most
0.002.}
\label{tab:baselines}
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
""" % ("\n".join(rows), todo_tex))
# mask-step-alias: added -- the caption says what grey means only while a grey cell exists.
if RC_PENDING:
    out[-1] = out[-1].replace("changes their pixel AUROC by at most\n0.002.}",
                              "changes their pixel AUROC by at most\n0.002. Gray: being recomputed.}", 1)

# ------------------------------------------------------------------ backbone check
def _best_single(b, bb):
    best = None
    for name, d in (("PaDiM CL", "padim_cl_buf0.2"), ("PatchCore CL", "patchcore_cl_buf0.2"),
                    ("CFA CL, full", "cfa_cl-full_buf0.2"), ("CFA CL, bounded", "cfa_cl-bounded_buf0.2"),
                    ("FastFlow, naive", "fastflow_naive_buf0.2"), ("FastFlow, replay", "fastflow_replay_buf0.2"),
                    # train-mode fix: STFPM only from the _bnfix runs
                    ("STFPM, naive", "stfpm_naive_buf0.2_bnfix"), ("STFPM, replay", "stfpm_replay_buf0.2_bnfix")):
        img, _ = _runs(os.path.join(REPO, f"runs/cl_baselines/{b}/{bb}/{d}/*.json"))
        if len(img) == 3 and (best is None or np.mean(img) > best[1]):
            best = (name, float(np.mean(img)))
    return best


def _best_pool(b, bb):
    best = None
    for p, _ in FAM:
        v = vals(b, "img AUROC: domain router", pool=p, variant=bb)
        if len(v) == 3 and (best is None or v.mean() > best[1]):
            best = (dict(FAM)[p], float(v.mean()))
    return best


brows = []
for bb, bname in (("resnet18", "ResNet-18"), ("efficientnet_b0", "EfficientNet-B0")):
    n = [nseeds(b, variant=bb) for b, _ in BENCH]
    brows.append(r"\multicolumn{6}{l}{\emph{%s experts}} \\" % bname)
    def cells(key, fmt="{:.3f}", pool="5-family"):
        out_ = []
        for b, _ in BENCH:
            v = vals(b, key, pool=pool, variant=bb)
            out_.append("--" if len(v) < 3 else fmt.format(v.mean()))
        return out_
    brows.append("Five families, image AUROC & " + " & ".join(cells("img AUROC: domain router")) + r" \\")
    brows.append("Five families, pixel AUROC & " + " & ".join(cells("pixel AUROC (own expert)")) + r" \\")
    bp = [_best_pool(b, bb) for b, _ in BENCH]
    brows.append("Best single-family pool, image & " + " & ".join("--" if x is None else f"{x[1]:.3f}" for x in bp) + r" \\")
    brows.append("Conformal FPR, mean ($\\alpha = 0.05$) & " + " & ".join(cells("FPR mean: conformal", "{:.2f}")) + r" \\")
    sp = cells("domain test: spawn correct", "{:.2f}"); up = cells("domain test: update correct", "{:.2f}")
    brows.append("Domain test, new / update correct & " + " & ".join(f"{a_} / {b_}" for a_, b_ in zip(sp, up)) + r" \\")
    bs = [_best_single(b, bb) for b, _ in BENCH]
    brows.append("Best single continual detector, image & " + " & ".join("--" if x is None else f"{x[1]:.3f}" for x in bs) + r" \\")
    if bb == "resnet18":
        brows.append(r"\midrule")
out.append(r"""\begin{table*}[t]
\caption{Backbone check: the same pools, decisions, and single continual detectors with
ResNet-18 and with EfficientNet-B0 expert backbones. Three seeds. Best single-family pool:
the most accurate of the five single-family pools under the domain router. Best single
continual detector: the most accurate of PaDiM CL, PatchCore
CL, CFA CL (full history or bounded), and FastFlow and STFPM (naive or with replay). UCAD and
ReplayCAD are not run with EfficientNet-B0 and are left out for both backbones, so the
ResNet-18 value on MVTec AD, 0.900 for PaDiM CL, is below the 0.913 of UCAD in
Table~\ref{tab:baselines}. Domain test: share of correct decisions to add a new expert and to
update an expert, as new / update.}
\label{tab:backbone}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l ccccc}
\toprule
& MVTec AD & VisA & MPDD & DAGM & BTech \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % "\n".join(brows))

# ------------------------------------------------------------------ router ablation
RA = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(REPO, "runs/router_ablation/*_resnet18_offset_*.json"))):
    d = json.load(open(f))
    RA["+".join(d["benchmarks"])].append(d)
RNAMES = [("centroid", "Nearest centroid (ours)"), ("1nn", "Cosine 1-NN"), ("lda", "LDA, shrinkage"),
          ("logreg", "Logistic regression"), ("logreg+defects", "Logistic regression + defects"),
          ("gate as in article", "Gates, raw input"), ("gate, input fixed", "Gates, normalised input"),
          ("gate, heads fixed", "Gates, all-other negatives")]
RB = [("mvtec", "MVTec AD"), ("visa", "VisA"), ("mpdd", "MPDD"), ("dagm", "DAGM")]
STREAM = "mvtec+visa+mpdd+dagm"
rrows = []
for key, label in RNAMES:
    cells = []
    for b, _ in RB:
        ds = RA.get(b, [])
        if len(ds) < 3:
            cells.append("-- & --"); continue
        an = np.mean([d["routers"][key]["acc_normal"] for d in ds]); aa = np.mean([d["routers"][key]["acc_anomalous"] for d in ds])
        au = [d["routers"][key].get("auroc", {}).get("5-family") for d in ds]
        au = [x for x in au if x is not None]
        cells.append(f"{an:.2f} / {aa:.2f} & " + (f"{np.mean(au):.3f}" if len(au) == 3 else "--"))
    ds = RA.get(STREAM, [])
    if len(ds) == 3:
        an = np.mean([d["routers"][key]["acc_normal"] for d in ds]); aa = np.mean([d["routers"][key]["acc_anomalous"] for d in ds])
        wb = np.mean([d["routers"][key].get("wrong_benchmark_share") or 0.0 for d in ds])
        cells.append(f"{an:.2f} / {aa:.2f} & {wb:.3f}")
    else:
        cells.append("-- & --")
    rrows.append(f"{label} & " + " & ".join(cells) + r" \\")
ti = []
for b, _ in RB:
    ds = RA.get(b, [])
    v = [d.get("task_identity_auroc", {}).get("5-family") for d in ds]
    v = [x for x in v if x is not None]
    ti.append("-- & " + (f"{np.mean(v):.3f}" if len(v) == 3 else "--"))
rrows.append(r"\midrule")
rrows.append("Task identity (reference) & " + " & ".join(ti) + r" & -- & -- \\")
out.append(r"""\begin{table*}[t]
\caption{Router ablation (configurations in Section~\ref{sec:decision-baselines}; at most
$B = 256$ fit descriptors per product, three seeds). For each benchmark: routing accuracy on
normal / anomalous test images and image AUROC of the five-family pool under that router.
Joint stream: the 43 products of MVTec AD, VisA, MPDD and DAGM in one stream; ``other set'':
share of test images sent to a product of another benchmark. Gates: per-product logistic
heads; raw / normalised input: unnormalised / ImageNet-normalised input, negatives from
earlier products; all-other negatives: unnormalised input, negatives from all other
products.}
\label{tab:router}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l cc cc cc cc cc}
\toprule
& \multicolumn{2}{c}{MVTec AD} & \multicolumn{2}{c}{VisA} & \multicolumn{2}{c}{MPDD} & \multicolumn{2}{c}{DAGM} & \multicolumn{2}{c}{Joint stream} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Router & Routing & AUROC & Routing & AUROC & Routing & AUROC & Routing & AUROC & Routing & Other set \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % "\n".join(rrows))

# ------------------------------------------------------------------ revision 2026-11-30 (added)
# Additive: every block above is unchanged. This block (1) replaces the update-or-duplicate and
# contamination tables by versions over all five benchmarks, with grey \pending{--} cells where
# the runs are not in yet, and (2) wraps the best value of a comparison in \best{} (bold in the
# article): Table baselines per column, routing per benchmark among the three routers (task
# identity is a reference), update vs duplicate, best single-family pool vs best single
# continual detector in the backbone check.
import re as _re


def _replace_table(label, new_tex):
    for i, t in enumerate(out):
        if "\\label{%s}" % label in t:
            out[i] = new_tex
            return
    out.append(new_tex)


def _num(cell):
    c = cell.strip()
    return float(c) if _re.fullmatch(r"-?\d+(\.\d+)?", c) else None


def _best(cell):
    return r"\best{%s}" % cell.strip()


def _table_rows(tex):
    """(index, cells) of the data rows of a table string: '&' rows outside comments."""
    lines = tex.split("\n")
    rows_ = []
    for i, l in enumerate(lines):
        if l.lstrip().startswith("%") or "&" not in l or not l.rstrip().endswith("\\\\"):
            continue
        if l.lstrip().startswith(("\\multicolumn", "&", "Method &", "Benchmark &", "Family &", "Router &")):
            continue
        rows_.append((i, [c.strip() for c in l.rstrip()[:-2].split(" & ")]))
    return lines, rows_


def _bold_columns(label, cols):
    for k, t in enumerate(out):
        if "\\label{%s}" % label not in t:
            continue
        lines, rows_ = _table_rows(t)
        for c in cols:
            v = [(i, _num(cells[c])) for i, cells in rows_ if c < len(cells) and _num(cells[c]) is not None]
            if not v:
                continue
            m = max(x for _, x in v)
            for i, x in v:
                if x == m:
                    cells = [cc for ii, cc in rows_ if ii == i][0]
                    cells[c] = _best(cells[c])
        for i, cells in rows_:
            lines[i] = " & ".join(cells) + r" \\"
        out[k] = "\n".join(lines)


def _bold_within_rows(label, cols):
    for k, t in enumerate(out):
        if "\\label{%s}" % label not in t:
            continue
        lines, rows_ = _table_rows(t)
        for i, cells in rows_:
            v = [(c, _num(cells[c])) for c in cols if c < len(cells) and _num(cells[c]) is not None]
            if len(v) < 2:
                continue
            m = max(x for _, x in v)
            for c, x in v:
                if x == m:
                    cells[c] = _best(cells[c])
            lines[i] = " & ".join(cells) + r" \\"
        out[k] = "\n".join(lines)


# (1a) update or duplicate, all five benchmarks; families as rows
_pend = False
hrows = []
for p, pn in FAM:
    cells = []
    for b, _ in BENCH:
        r = H.get(f"{b}|{p}")
        if r is None:
            cells += [r"\pending{--}"] * 3
            _pend = True
            continue
        u, d_ = f"{r['upd']:.3f}", f"{r['dup']:.3f}"
        cells += [_best(u) if float(u) >= float(d_) else u, _best(d_) if float(d_) >= float(u) else d_,
                  f"{r['ratio']:.2f}"]
    hrows.append(f"{pn} & " + " & ".join(cells) + r" \\")
_replace_table("tab:halves", r"""\begin{table*}[t]
\caption{Update or duplicate: image AUROC on the product's own test images and the bytes of the
update over those of the duplicate, beyond the shared backbone. Update: one expert fitted on both
halves of a product's training images. Duplicate: one expert per half, combined by the lower of
their z-scores with calibration on the held-out images. Mean over products and three seeds. Bold: the better of update and duplicate.%s}
\label{tab:halves}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l ccc ccc ccc ccc ccc}
\toprule
& %s \\
%s
Family & %s \\
\midrule
%s
\bottomrule
\end{tabular}%%
}
\end{table*}
""" % (" Gray: being computed." if _pend else "",
       " & ".join(r"\multicolumn{3}{c}{%s}" % n for _, n in BENCH),
       "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * j, 4 + 3 * j) for j in range(len(BENCH))),
       " & ".join(["Upd. & Dup. & Bytes"] * len(BENCH)),
       "\n".join(hrows)))

# (1b) contamination, all five benchmarks (first seed, as before)
_pend = False
crows = []
for j, (b, name) in enumerate(BENCH):
    for c, var in [("0", "resnet18"), ("0.05", "resnet18_contam0.05"), ("0.10", "resnet18_contam0.10")]:
        kw = dict(variant=var, offsets={"offset_0"})
        cells = [f3(b, k, **kw) for k in ["img AUROC: domain router", "FPR mean: conformal", "recall: conformal",
                                           "pixel AUROC (own expert)"]]
        if all(x == "--" for x in cells):
            cells = [r"\pending{--}"] * 4
            _pend = True
        crows.append(f"{name} & {c} & " + " & ".join(cells) + r" \\")
    if j < len(BENCH) - 1:
        crows.append(r"\midrule")
_replace_table("tab:contam", r"""\begin{table}[t]
\caption{Anomalies in the training data (contamination test, Section~\ref{sec:banks}):
five-family pool, domain router, one seed.%s}
\label{tab:contam}
\small
\begin{tabular}{lccccc}
\toprule
Benchmark & $c$ & Image AUROC & FPR & Recall & Pixel AUROC \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (" Gray: being computed." if _pend else "", "\n".join(crows)))

# (2) best values
_bold_columns("tab:baselines", list(range(1, 11)))
_bold_within_rows("tab:routing", [6, 7, 8])
for k, t in enumerate(out):
    if "\\label{tab:backbone}" not in t:
        continue
    lines = t.split("\n")
    pool_i = [i for i, l in enumerate(lines) if l.startswith("Best single-family pool, image &")]
    single_i = [i for i, l in enumerate(lines) if l.startswith("Best single continual detector, image &")]
    for pi, si in zip(pool_i, single_i):
        pc = [c.strip() for c in lines[pi].rstrip()[:-2].split(" & ")]
        sc = [c.strip() for c in lines[si].rstrip()[:-2].split(" & ")]
        for c in range(1, len(pc)):
            a_, b_ = _num(pc[c]), _num(sc[c])
            if a_ is None or b_ is None:
                continue
            if a_ >= b_:
                pc[c] = _best(pc[c])
            if b_ >= a_:
                sc[c] = _best(sc[c])
        lines[pi] = " & ".join(pc) + r" \\"
        lines[si] = " & ".join(sc) + r" \\"
    out[k] = "\n".join(lines)

# (3) say what bold means in the captions of the tables that now mark best values
def _caption_add(label, old_end, new_end):
    for k, t in enumerate(out):
        if "\\label{%s}" % label in t:
            assert t.count(old_end) == 1, (label, old_end)
            out[k] = t.replace(old_end, new_end, 1)


_caption_add("tab:routing", "standard deviation of image AUROC is at most",
             "standard deviation of image AUROC is at most")
for k, t in enumerate(out):
    if "\\label{tab:routing}" in t:
        i = t.index("\\label{tab:routing}")
        j = t.rindex("}", 0, i)
        out[k] = t[:j] + " Bold: the most accurate of the three routers on each benchmark.\nTask-identity routing is a reference and is not marked." + t[j:]
for k, t in enumerate(out):
    if "\\label{tab:baselines}" in t:
        i = t.index("\\label{tab:baselines}")
        j = t.rindex("}", 0, i)
        cap = t[:j]
        if cap.endswith("Gray: being recomputed."):
            cap = cap[: -len("Gray: being recomputed.")] + "Bold: best value per column. Gray: being recomputed."
        else:
            cap = cap + " Bold: best value per column."
        out[k] = cap + t[j:]
    if "\\label{tab:backbone}" in t:
        i = t.index("\\label{tab:backbone}")
        j = t.rindex("}", 0, i)
        out[k] = t[:j] + " Bold: the better of the best single-family pool and the best single continual\ndetector." + t[j:]

open(OUT, "w").write("\n".join(out))
for m in sorted(set(missing)):
    print("missing:", m, file=sys.stderr)
