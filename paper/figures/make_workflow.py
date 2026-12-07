"""Overview figure (Fig. 1): train, route, decide and grow, drawn from real data.

Everything shown comes from the expert bank of MVTec AD, PaDiM, ResNet-18,
offset_0 (seed 33158374) and from the MVTec AD images:

* descriptors, centroids, router, image p-value and the Benjamini-Hochberg mask use
  the code of src/fepools/analysis/bank_policies.py (imported where it is a function,
  copied line for line where it is inline there);
* the 2-D view is a PCA fitted on the unit-length training descriptors (3629 x 960);
* the test image is hazelnut test/crack/007 (index 7 of the hazelnut test images in
  loader order; checked against its ground-truth mask);
* the grow examples are domain tests on batches of m = 16 held-out training images,
  with the cross-fitted null of 200 draws and theta_k = 2 Q_0.99 (seeded, SEED).

The default width is the text width of the article (31 pc = 372 pt), so the figure is
included at its natural size and no text is smaller than 6.5 pt. --width-in scales
the whole drawing (fonts and lines too), e.g. --width-in 6.7 for a 6.7 in PDF that is
then included at \\textwidth.

Usage:
    python make_workflow.py [--bank DIR] [--images DIR] [--repo DIR]
                            [--out fig/workflow.pdf] [--png preview.png] [--width-in 5.1667]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import to_rgb
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("FEPOOLS_REPO", os.path.abspath(os.path.join(HERE, "..", "..")))  # or --repo
BANK = f"{REPO}/runs/bank/mvtec/resnet18/padim/offset_0"
IMAGES = os.path.join(os.environ.get("FEPOOLS_VISUAL_DATASETS_ROOT", f"{REPO}/data"), "mvtec_ad")
OUT = os.path.join(HERE, "workflow.pdf")

ALPHA, FDR_Q, CHUNK, NULL_DRAWS, SEED = 0.05, 0.05, 16, 200, 0
STREAM = ["hazelnut", "screw", "pill"]          # the three products drawn in colour
NEW_PRODUCT = "metal_nut"                       # grow example without an expert of its own
TEST_PRODUCT, TEST_DEFECT, TEST_FILE = "hazelnut", "crack", "007"

# design canvas in inches (text width of the article: 31 pc = 372 pt)
W, H = 372 / 72.0, 3.00

# colours
INK, INK2, GRAYTXT = "#1d1d1b", "#52514E", "#8a8985"
GREEN, BLUE, ORANGE, GREY_BG = "#3B8F5A", "#2A78D6", "#EB6834", "#BDBDBD"
PRODUCT_COLOR = {"hazelnut": "#A0602A", "screw": "#6A4FA8", "pill": "#D0629F"}   # validated for CVD


def tint(c, f):
    r, g, b = to_rgb(c)
    return (1 - f) + f * r, (1 - f) + f * g, (1 - f) + f * b


# ------------------------------------------------------------------ data
def compute(bank_dir, images_dir, repo):
    sys.path.insert(0, os.path.join(repo, "src"))
    from fepools.analysis.bank_policies import conformal_p, descriptors, load_bank, unit

    bank = load_bank(bank_dir)
    meta, feats, ex = bank["meta"], bank["feats"], bank["experts"]
    names = [str(c) for c in meta["concepts"]]
    T = len(names)
    fit_d, cal_d, test_d = descriptors(bank)
    cent = unit(np.stack([d.mean(axis=0) for d in fit_d]))            # as in evaluate_pool

    # test image: hazelnut crack/007, test files are listed in sorted order per defect folder
    h = names.index(TEST_PRODUCT)
    task, y, cal_task = meta["test_task"], meta["test_label"].astype(int), meta["cal_task"]
    tdir = os.path.join(images_dir, TEST_PRODUCT, "test")
    files = [(d, f) for d in sorted(os.listdir(tdir)) if os.path.isdir(os.path.join(tdir, d))
             for f in sorted(os.listdir(os.path.join(tdir, d))) if f.endswith(".png")]
    j = files.index((TEST_DEFECT, TEST_FILE + ".png"))
    own = np.where(task == h)[0]
    i = int(own[j])
    gt_path = os.path.join(images_dir, TEST_PRODUCT, "ground_truth", TEST_DEFECT, f"{TEST_FILE}_mask.png")
    gt112 = np.asarray(Image.open(gt_path).convert("L").resize((112, 112), Image.NEAREST)) > 127
    gt = meta["test_masks"][i] > 0
    assert y[i] == 1 and np.array_equal(gt, gt112), "test index does not match crack/007"

    # router (Eq. router): nearest centroid by cosine, no anomaly score
    cos = test_d[i] @ cent.T
    route = int(np.argmax(cos))
    assert route == h, f"router sends the test image to {names[route]}"

    # image p-value against the held-out scores of the chosen expert
    held = ex[route]["cal_scores"][cal_task == route]
    score = float(ex[route]["test_scores"][i])
    p = float(conformal_p(held, np.array([score]))[0])

    # pixel p-values and BH, as in evaluate_pool (maps of the own expert, in own-test order)
    amap = ex[route]["test_maps_own"].astype(np.float32)[j]
    cal_px = np.sort(ex[route]["cal_maps_own"].astype(np.float32).reshape(-1))
    pp = (1 + len(cal_px) - np.searchsorted(cal_px, amap.reshape(-1), side="left")) / (len(cal_px) + 1)
    order = np.sort(pp)
    ok = order <= FDR_Q * np.arange(1, len(order) + 1) / len(order)
    cut = order[np.max(np.where(ok)[0])] if ok.any() else -1.0
    mask = (pp <= cut).reshape(amap.shape)

    # 2-D view: PCA fitted on all unit-length training descriptors
    train = unit(feats["train"])
    pca = PCA(n_components=2).fit(train)

    # domain test (growth), as in evaluate_pool: cross-fitted null, theta = 2 Q_0.99
    rng = np.random.default_rng(SEED)

    def chunk_dist(x, c):
        return float(1.0 - unit(x.mean(axis=0, keepdims=True))[0] @ c)

    theta = []
    for k in range(T):
        dk = fit_d[k]
        size = min(CHUNK, max(1, len(dk) // 2))
        nulls = []
        for _ in range(NULL_DRAWS):
            pick = np.zeros(len(dk), dtype=bool)
            pick[rng.choice(len(dk), size=size, replace=False)] = True
            nulls.append(chunk_dist(dk[pick], unit(dk[~pick].mean(axis=0, keepdims=True))[0]))
        theta.append(2.0 * np.quantile(nulls, 0.99))
    theta = np.array(theta)

    def batch(t):
        sel = rng.choice(len(cal_d[t]), size=min(CHUNK, len(cal_d[t])), replace=False)
        dist = np.array([chunk_dist(cal_d[t][sel], cent[k]) for k in range(T)])
        train_files = sorted(f for f in os.listdir(os.path.join(images_dir, names[t], "train", "good"))
                             if f.endswith(".png"))
        paths = [os.path.join(images_dir, names[t], "train", "good", train_files[meta["cal_idx"][t][s]])
                 for s in sel]
        return dist, paths

    d_upd, upd_paths = batch(h)
    m = names.index(NEW_PRODUCT)
    d_new, new_paths = batch(m)
    others = [k for k in range(T) if k != m]                          # the pool before metal_nut arrives
    accept_upd = [k for k in range(T) if d_upd[k] <= theta[k]]
    accept_new = [k for k in others if d_new[k] <= theta[k]]
    assert accept_upd == [h], accept_upd
    assert accept_new == [], accept_new

    r = dict(
        names=names, h=h, i=i, cos=cos, route=route, score=score, n_held=len(held), held_max=float(held.max()),
        p=p, amap=amap, mask=mask, gt112=gt, gt_path=gt_path, cut=cut, cal_px=cal_px,
        test_path=os.path.join(tdir, TEST_DEFECT, TEST_FILE + ".png"),
        P=pca.transform(train), task=feats["train_task"], C=pca.transform(cent),
        X=pca.transform(test_d[i:i + 1])[0], evr=pca.explained_variance_ratio_,
        n_fit={n: len(meta["fit_idx"][k]) for k, n in enumerate(names)},
        n_cal={n: len(meta["cal_idx"][k]) for k, n in enumerate(names)},
        fit_first={n: int(meta["fit_idx"][k][0]) for k, n in enumerate(names)},
        d_upd=float(d_upd[h]), theta_upd=float(theta[h]),
        d_new_min=float(d_new[others].min()), theta_others_max=float(theta[others].max()),
        n_others=len(others), upd_paths=upd_paths, new_paths=new_paths, new_name=NEW_PRODUCT)
    r["flagged"] = int(mask.sum())
    r["inside"] = int((mask & gt).sum())
    r["gt_px"] = int(gt.sum())
    return r


def load_rgb(path, size):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS))


def train_image(images_dir, name, idx):
    files = sorted(f for f in os.listdir(os.path.join(images_dir, name, "train", "good")) if f.endswith(".png"))
    return os.path.join(images_dir, name, "train", "good", files[idx])


# ------------------------------------------------------------------ drawing
def draw(r, images_dir, out_pdf, out_png, width_in):
    S = width_in / W                                     # scale of fonts and lines
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "pdf.fonttype": 42, "font.size": 7 * S})
    F_MAIN, F_SMALL, F_HEAD = 7.0 * S, 6.5 * S, 8.0 * S
    LW = 0.6 * S

    fig = plt.figure(figsize=(W * S, H * S))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")

    def axes_at(x0, y0, w, h, z=2):
        a = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
        a.set_zorder(z)
        return a

    def text(x, y, s, size=F_MAIN, color=INK, ha="center", va="center", **kw):
        return cv.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)

    def box(x0, y0, w, h, fc="white", ec=INK2, lw=LW, rad=0.05, z=1, ls="-"):
        cv.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                    fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def arrow(p0, p1, color=INK2, lw=0.7, z=3, ax=None, ms=6.0, style="-|>", shrinkA=0, shrinkB=0, **kw):
        (ax or cv).add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms * S, lw=lw * S,
                                             color=color, shrinkA=shrinkA * S, shrinkB=shrinkB * S, zorder=z, **kw))

    def image(x0, y0, size, arr, frame=None, flw=1.1, z=3):
        a = axes_at(x0, y0, size, size, z)
        a.imshow(arr, interpolation="lanczos")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(frame or "#9a9994"); sp.set_linewidth((flw if frame else 0.4) * S)
        return a

    def band(x0, y0, w, h, color, num, label, fill=0.07):
        box(x0, y0, w, h, fc=tint(color, fill), ec=tint(color, 0.55), lw=0.7 * S, rad=0.07, z=0)
        cx, cy = x0 + 0.13, y0 + h - 0.13
        cv.add_patch(Circle((cx, cy), 0.075, fc=color, ec="none", zorder=2))
        text(cx, cy - 0.004, str(num), size=F_MAIN, color="white", zorder=3)
        text(cx + 0.11, cy - 0.004, r"$\mathbf{" + label + "}$", size=F_HEAD, color=color, ha="left", zorder=3)

    def snowflake(cx, cy, rr, color=INK2):
        for a in np.deg2rad([90, 30, 150]):
            dx, dy = rr * np.cos(a), rr * np.sin(a)
            cv.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=0.6 * S, solid_capstyle="round", zorder=4)
            for sgn in (1, -1):
                bx, by = cx + sgn * 0.55 * dx, cy + sgn * 0.55 * dy
                for b in (a + np.deg2rad(40), a - np.deg2rad(40)):
                    cv.plot([bx, bx + sgn * 0.35 * rr * np.cos(b)], [by, by + sgn * 0.35 * rr * np.sin(b)],
                            color=color, lw=0.5 * S, solid_capstyle="round", zorder=4)

    def star(x, y, color, s=34, ax=None, z=5):
        (ax or cv).scatter([x], [y], marker="*", s=s * S * S, c=[color], edgecolors="white",
                           linewidths=0.5 * S, zorder=z)

    # ---------------- bands
    top_y0, top_h = 0.86, H - 0.86 - 0.02
    gx = 0.08
    bw = [1.46, 1.82]
    bx = [0.02, 0.02 + bw[0] + gx, 0.02 + bw[0] + gx + bw[1] + gx]
    bw.append(W - 0.02 - bx[2])
    band(bx[0], top_y0, bw[0], top_h, GREEN, 1, r"Train")
    band(bx[1], top_y0, bw[1], top_h, BLUE, 2, r"Route")
    band(bx[2], top_y0, bw[2], top_h, ORANGE, 3, r"Decide")
    band(0.02, 0.02, W - 0.04, 0.78, INK2, 4, r"Grow", fill=0.05)
    for k in (0, 1):                                    # chevrons between the bands
        xm = bx[k] + bw[k] + gx / 2
        ym = top_y0 + top_h / 2
        cv.add_patch(plt.Polygon([[xm - 0.028, ym + 0.07], [xm + 0.03, ym], [xm - 0.028, ym - 0.07]],
                                 closed=True, fc=INK2, ec="none", zorder=2))

    top = top_y0 + top_h            # top edge of the upper bands

    # ---------------- 1 Train
    x0 = bx[0]
    th = 0.34
    xs = [x0 + 0.08 + k * 0.43 for k in range(3)]
    ty = top - 0.28 - th
    for xk, name in zip(xs, STREAM):
        image(xk, ty, th, load_rgb(train_image(images_dir, name, r["fit_first"][name]), 160), PRODUCT_COLOR[name])
        text(xk + th / 2, ty - 0.075, name, size=F_SMALL)
    text(xs[-1] + th + 0.075, ty + th / 2, "...", size=F_MAIN, color=INK2)
    ay = ty - 0.17
    arrow((x0 + 0.08, ay), (x0 + bw[0] - 0.08, ay), color=INK2, lw=0.6)
    text(x0 + bw[0] / 2, ay - 0.09, "one product at a time", size=F_SMALL, color=INK2)

    # split of each product's defect-free images, drawn to scale (hazelnut: |F| and |H|)
    nf, nh = r["n_fit"]["hazelnut"], r["n_cal"]["hazelnut"]
    sx0, sw = x0 + 0.08, bw[0] - 0.16
    text(x0 + bw[0] / 2, ay - 0.205, "defect-free images, split once", size=F_SMALL, color=INK2)
    sy, sh = ay - 0.44, 0.16
    fw = sw * nf / (nf + nh)
    cv.add_patch(FancyBboxPatch((sx0, sy), fw, sh, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=tint(GREEN, 0.30), ec=GREEN, lw=0.6 * S, zorder=2))
    cv.add_patch(FancyBboxPatch((sx0 + fw + 0.015, sy), sw - fw - 0.015, sh, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="white", ec=GREEN, lw=0.6 * S, zorder=2))
    text(sx0 + fw / 2, sy + sh / 2, r"training images $F$ (80%)", size=F_SMALL, zorder=3)
    hx = sx0 + fw + 0.0075 + (sw - fw) / 2
    text(hx, sy + sh / 2, r"$H$", size=F_SMALL, zorder=3)
    by_top, bh, lwb = sy - 0.11, 0.52, 0.76
    box(sx0, by_top - bh, lwb, bh, fc="white", ec=GREEN, lw=0.6 * S, z=1)
    box(sx0 + lwb + 0.06, by_top - bh, sw - lwb - 0.06, bh, fc="white", ec=GREEN, lw=0.6 * S, z=1)
    cxL = sx0 + lwb / 2
    arrow((cxL, sy), (cxL, by_top), color=GREEN)
    arrow((hx, sy), (hx, by_top), color=GREEN)
    text(cxL, by_top - 0.105, "fit the expert,", size=F_SMALL)
    text(cxL - 0.06, by_top - 0.215, "then freeze it", size=F_SMALL)
    snowflake(cxL + 0.285, by_top - 0.212, 0.042)
    star(cxL - 0.17, by_top - 0.33, PRODUCT_COLOR["hazelnut"], s=30)
    text(cxL - 0.12, by_top - 0.33, "centroid", size=F_SMALL, ha="left")
    text(cxL, by_top - 0.435, r"of $\Psi(F)$", size=F_SMALL)
    cxR = sx0 + lwb + 0.06 + (sw - lwb - 0.06) / 2
    for q, line in enumerate(["held out:", "scores and", "maps for", "calibration"]):
        text(cxR, by_top - 0.105 - 0.11 * q, line, size=F_SMALL)
    text(x0 + bw[0] / 2, by_top - bh - 0.11, rf"hazelnut: $|F| = {nf}$, $|H| = {nh}$", size=F_SMALL, color=INK2)

    # ---------------- 2 Route
    x0 = bx[1]
    P, C, X, task = r["P"], r["C"], r["X"], r["task"]
    names, h = r["names"], r["h"]
    xmin, xmax = P[:, 0].min() - 0.42, P[:, 0].max() + 0.03
    ymin, ymax = P[:, 1].min() - 0.05, P[:, 1].max() + 0.05
    sc_x0, sc_w = x0 + 0.03, bw[1] - 0.06
    scale = sc_w / (xmax - xmin)                     # inches per PCA unit, equal aspect
    sc_h = (ymax - ymin) * scale
    sc_y0 = top - 0.25 - sc_h
    ax = axes_at(sc_x0, sc_y0, sc_w, sc_h, z=2)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.axis("off"); ax.patch.set_alpha(0)
    hi = [names.index(n) for n in STREAM]
    for k in range(len(names)):
        if k in hi:
            continue
        ax.scatter(*P[task == k].T, s=1.3 * S * S, c=GREY_BG, alpha=0.6, lw=0, zorder=1)
        ax.scatter([C[k, 0]], [C[k, 1]], marker="*", s=16 * S * S, c="#a3a3a3", edgecolors="white",
                   linewidths=0.4 * S, zorder=3)
    for k in hi:
        ax.scatter(*P[task == k].T, s=1.6 * S * S, c=PRODUCT_COLOR[names[k]], alpha=0.6, lw=0, zorder=2)
    for k in hi:                                   # the routed-to star on top of the others
        star(C[k, 0], C[k, 1], PRODUCT_COLOR[names[k]], s=58 if k == h else 46, ax=ax, z=7 if k == h else 6)

    def to_in(px, py):
        return sc_x0 + (px - xmin) * scale, sc_y0 + (py - ymin) * scale

    # test image and its descriptor
    tsz = 0.31
    tx_in, ty_in = to_in(X[0], X[1])
    timg_x0 = sc_x0 + 0.03
    image(timg_x0, ty_in - tsz / 2, tsz, load_rgb(r["test_path"], 200), frame=INK2, flw=0.6)
    text(timg_x0 - 0.01, ty_in - tsz / 2 - 0.075, r"test image $x$", size=F_SMALL, ha="left")
    arrow((timg_x0 + tsz + 0.02, ty_in), (tx_in - 0.045, ty_in), color=INK2, lw=0.6)
    text((timg_x0 + tsz + tx_in) / 2 - 0.01, ty_in + 0.075, r"$\Psi(x)$", size=F_SMALL, color=INK2)
    ax.scatter([X[0]], [X[1]], marker="X", s=30 * S * S, c=INK, edgecolors="white", linewidths=0.5 * S, zorder=7)
    arrow((X[0], X[1]), (C[h, 0], C[h, 1]), color=BLUE, lw=1.0, ax=ax, z=5, shrinkA=3, shrinkB=3.5, ms=6.5,
          connectionstyle="arc3,rad=0.2")

    # product labels (ink text next to each coloured cloud)
    lab = {"hazelnut": (0.075, -0.012, "left"), "pill": (0.0, 0.07, "center"), "screw": (0.115, -0.115, "left")}
    for n in STREAM:
        k = names.index(n)
        dx, dy, ha = lab[n]
        ax.text(C[k, 0] + dx, C[k, 1] + dy, n, fontsize=F_SMALL, color=INK, ha=ha, va="center", zorder=8)
    k = names.index("screw")                       # leader from the label to its cloud
    ax.plot([C[k, 0] + 0.035, C[k, 0] + 0.105], [C[k, 1] - 0.03, C[k, 1] - 0.10], color=INK2, lw=0.45 * S, zorder=8)
    ax.text(xmax, ymin + 0.005, f"{len(names) - len(STREAM)} other products", fontsize=F_SMALL, color=GRAYTXT,
            ha="right", va="bottom")
    star(xmin + 0.03, ymax - 0.03, "#7d7d7d", s=26, ax=ax)
    ax.text(xmin + 0.07, ymax - 0.03, "centroid of an expert", fontsize=F_SMALL, color=INK2, ha="left", va="center")

    # cosine strip: the router reads only these 15 values
    ys = sc_y0 - 0.17
    ca = axes_at(sc_x0 + 0.08, ys - 0.05, sc_w - 0.16, 0.10, z=2)
    cos = r["cos"]
    other = np.array([c for k, c in enumerate(cos) if k != h])
    ca.axhline(0, color=GRAYTXT, lw=0.5 * S, zorder=1)
    ca.scatter(other, np.zeros_like(other), s=11 * S * S, c=GREY_BG, edgecolors="white", linewidths=0.3 * S, zorder=2)
    ca.scatter([cos[h]], [0], s=18 * S * S, c=PRODUCT_COLOR["hazelnut"], edgecolors="white", linewidths=0.3 * S,
               zorder=3)
    ca.set_xlim(np.floor(cos.min() * 10) / 10 - 0.02, 0.92); ca.set_ylim(-1, 1)
    ca.axis("off"); ca.patch.set_alpha(0)
    ca.text(cos[h], 1.1, f"hazelnut {cos[h]:.2f}", fontsize=F_SMALL, color=INK, ha="center", va="bottom")
    ca.text(other.max() + 0.005, 1.1, f"{len(other)} others " + r"$\leq$" + f" {other.max():.2f}",
            fontsize=F_SMALL, color=INK2, ha="right", va="bottom")
    text(x0 + bw[1] / 2, ys - 0.115, r"cosine of $\Psi(x)$ to each centroid", size=F_SMALL, color=INK2)
    text(x0 + bw[1] / 2, top_y0 + 0.20, r"nearest centroid $\rightarrow$ hazelnut expert", size=F_MAIN, color=BLUE)
    text(x0 + bw[1] / 2, top_y0 + 0.09, "no anomaly score used", size=F_SMALL, color=INK2)

    # ---------------- 3 Decide
    x0 = bx[2]
    isz = 0.77
    base = load_rgb(r["test_path"], 448).astype(np.float32) / 255.0
    gray = base.mean(axis=2, keepdims=True) * np.ones((1, 1, 3)) * 0.9

    def up(a, mode=Image.BILINEAR):
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize((448, 448), mode))

    amap = up(r["amap"])
    lo_v = float(np.quantile(r["cal_px"], 0.5))           # median of the held-out pixel values
    t = np.clip((amap - lo_v) / (amap.max() - lo_v), 0, 1)
    rgba = plt.get_cmap("inferno")(0.15 + 0.85 * t)
    al = (t ** 0.8)[..., None] * 0.9
    over = gray * (1 - al) + rgba[..., :3] * al
    mx0, my0 = x0 + 0.07, top - 0.25 - isz
    image(mx0, my0, isz, over, frame=INK2, flw=0.6)
    text(mx0 - 0.01, my0 - 0.075, "anomaly map, hazelnut expert", size=F_SMALL, ha="left")

    # image p-value and alarm
    rx0 = mx0 + isz + 0.09
    text(rx0, my0 + isz - 0.03, "image p-value", size=F_SMALL, color=INK2, ha="left", va="top")
    exact = abs(r["p"] - 1 / (r["n_held"] + 1)) < 1e-12
    p_txt = rf"$p = 1/{r['n_held'] + 1} \approx {r['p']:.3f}$" if exact else rf"$p = {r['p']:.3f}$"
    text(rx0, my0 + isz - 0.20, p_txt, size=F_SMALL, ha="left", va="center")
    text(rx0, my0 + isz - 0.33, rf"$p \leq \alpha = {ALPHA:g}$", size=F_SMALL, ha="left", va="center")
    arrow((mx0 + isz + 0.01, my0 + isz - 0.265), (rx0 - 0.015, my0 + isz - 0.265), color=INK2, lw=0.6)
    bdg_y = my0 + 0.05
    box(rx0, bdg_y, 0.56, 0.18, fc=ORANGE, ec=ORANGE, rad=0.06, z=3)
    text(rx0 + 0.28, bdg_y + 0.09, r"$\mathbf{ALARM}$", size=F_MAIN, color="white", zorder=4)
    arrow((rx0 + 0.28, my0 + isz - 0.40), (rx0 + 0.28, bdg_y + 0.19), color=INK2, lw=0.6)

    # defect mask from BH
    kx0, ky0 = mx0, top_y0 + 0.08
    mask = up(r["mask"].astype(np.float32), Image.NEAREST) > 0.5
    over2 = gray.copy()
    over2[mask] = 0.35 * over2[mask] + 0.65 * np.array(to_rgb(ORANGE))
    ka = image(kx0, ky0, isz, over2, frame=INK2, flw=0.6)
    gt_full = np.asarray(Image.open(r["gt_path"]).convert("L").resize((448, 448), Image.NEAREST)) > 127
    ka.contour(gt_full.astype(float), levels=[0.5], colors="white", linewidths=0.7 * S, linestyles=[(0, (2.2, 1.4))])
    a_top, a_bot = my0 - 0.125, ky0 + isz + 0.015
    arrow((mx0 + 0.18, a_top), (mx0 + 0.18, a_bot), color=INK2, lw=0.6)
    text(mx0 + 0.23, (a_top + a_bot) / 2, "pixel p-values, BH", size=F_SMALL, color=INK2, ha="left")
    cv.add_patch(FancyBboxPatch((rx0, ky0 + isz - 0.105), 0.075, 0.075, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=ORANGE, ec="none", alpha=0.85, zorder=3))
    text(rx0 + 0.11, ky0 + isz - 0.03, "defect mask", size=F_SMALL, color=INK2, ha="left", va="top")
    for q, line in enumerate([rf"$q = {FDR_Q:g}$", f"{r['flagged']} pixels,", f"{100 * r['inside'] / r['flagged']:.0f}% inside",
                              "the defect"]):
        text(rx0, ky0 + isz - 0.20 - 0.11 * q, line, size=F_SMALL, ha="left")
    box(rx0, ky0 + 0.025, 0.16, 0.07, fc="#2b2b2b", ec="none", rad=0.012, z=3)
    cv.plot([rx0 + 0.02, rx0 + 0.14], [ky0 + 0.06, ky0 + 0.06], color="white", lw=0.7 * S, ls=(0, (2.2, 1.4)),
            zorder=4)
    text(rx0 + 0.19, ky0 + 0.06, "true defect", size=F_SMALL, color=INK2, ha="left")

    # ---------------- 4 Grow
    gy0, gh = 0.02, 0.78
    for q, line in enumerate(["batches of", rf"$m = {CHUNK}$ new", "training images"]):
        text(0.07, gy0 + 0.40 - 0.11 * q, line, size=F_SMALL, color=INK2, ha="left")
    rows = [(gy0 + 0.50, r["upd_paths"], PRODUCT_COLOR["hazelnut"], "new hazelnut images",
             rf"$\delta = {r['d_upd']:.3f} \leq \theta = {r['theta_upd']:.3f}$", "close to its centroid",
             "update the hazelnut expert"),
            (gy0 + 0.20, r["new_paths"], INK2, "metal nut, no expert yet",
             rf"$\delta \geq {np.floor(r['d_new_min'] * 100) / 100:.2f} > \theta$ for all {r['n_others']} experts",
             "far from all centroids", "add a new expert (step 1)")]
    tz = 0.25
    col_thumb, col_lab, col_box, box_w, col_out = 0.80, 1.34, 2.50, 1.25, 3.89
    text(col_box + box_w / 2, gy0 + gh - 0.075, r"domain test on $\Psi$: distance $\delta$ of the batch, threshold $\theta$", size=F_SMALL,
         color=BLUE)
    for yc, paths, colr, lab1, dtxt, why, outcome in rows:
        for q in range(3):
            image(col_thumb + q * 0.11, yc - tz / 2, tz, load_rgb(paths[q], 120), frame=colr, flw=0.7, z=3 + q)
        text(col_lab, yc, lab1, size=F_SMALL, ha="left")
        arrow((col_box - 0.11, yc), (col_box - 0.025, yc), color=INK2, lw=0.6)
        box(col_box, yc - 0.12, box_w, 0.24, fc="white", ec=BLUE, lw=0.7 * S, rad=0.05, z=2)
        text(col_box + box_w / 2, yc + 0.05, dtxt, size=F_SMALL, zorder=3)
        text(col_box + box_w / 2, yc - 0.06, why, size=F_SMALL, color=INK2, zorder=3)
        arrow((col_box + box_w + 0.025, yc), (col_out - 0.03, yc), color=INK2, lw=0.6)
        text(col_out, yc, outcome, size=F_SMALL, ha="left")

    fig.savefig(out_pdf, dpi=300)
    if out_png:
        fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", default=BANK)
    ap.add_argument("--images", default=IMAGES)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--png", default=None, help="also write a PNG preview here")
    ap.add_argument("--width-in", type=float, default=W, help="PDF width in inches (default: 372 pt)")
    a = ap.parse_args()
    r = compute(a.bank, a.images, a.repo)
    n = r["names"]
    print(f"test image: index {r['i']} = {TEST_PRODUCT}/test/{TEST_DEFECT}/{TEST_FILE}.png")
    top = np.argsort(-r["cos"])[:3]
    print("router cosines:", ", ".join(f"{n[k]} {r['cos'][k]:.4f}" for k in top), "-> routed to", n[r["route"]])
    print(f"image p-value: score {r['score']:.3f}, max of {r['n_held']} held-out scores {r['held_max']:.3f}, "
          f"p = {r['p']:.5f}, alarm = {r['p'] <= ALPHA}")
    print(f"BH mask: {r['flagged']} of {r['mask'].size} pixels, {r['inside']} inside the ground truth "
          f"({r['inside'] / r['flagged']:.3f}), ground truth {r['gt_px']} px, recall {r['inside'] / r['gt_px']:.3f}, "
          f"BH cut p = {r['cut']:.5f}")
    print(f"domain test: hazelnut batch delta {r['d_upd']:.4f} <= theta {r['theta_upd']:.4f}; "
          f"{NEW_PRODUCT} batch min delta over {r['n_others']} other experts {r['d_new_min']:.4f}, "
          f"max theta {r['theta_others_max']:.4f}")
    print("PCA explained variance:", np.round(r["evr"], 3))
    draw(r, a.images, a.out, a.png, a.width_in)
    print("wrote", a.out, a.png or "")


if __name__ == "__main__":
    main()
