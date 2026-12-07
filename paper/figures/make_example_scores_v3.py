"""(v3) Fig. 2(b) from the expert banks (runs/bank, MVTec AD, ResNet-18, five-family pool,
offset_0 = seed 33158374), in-sample z-scores as in the score rule of Eq. (1)-(2); v2 read the
routing archive of an older pool run. Same plot as v2.

    python make_example_scores_v3.py OUT_DIR [BANK_ROOT]

BANK_ROOT defaults to the small extract in data/bank_mvtec_resnet18 (make_example_extract.py);
pass runs/bank/mvtec/resnet18 to read the full expert sets instead.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
BANK = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                                           "bank_mvtec_resnet18")
FAMS = ["padim", "patchcore", "cfa", "fastflow", "stfpm"]   # five-family pool: family of expert t = FAMS[t % 5]

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#c3c2b7"

meta = np.load(f"{BANK}/padim/offset_0/meta.npz", allow_pickle=True)
order = [str(c) for c in meta["concepts"]]
types = [FAMS[t % len(FAMS)] for t in range(len(order))]
ex = [np.load(f"{BANK}/{types[t]}/offset_0/expert_{t:02d}.npz") for t in range(len(order))]
task, y = meta["test_task"], meta["test_label"]
own = order.index("hazelnut")
# hazelnut test images in loader order: crack/000..017 first; index 7 = crack/007 (its mask
# in meta["test_masks"] equals ground_truth/crack/007_mask.png, IoU 1.0)
i = int(np.where(task == own)[0][7])
assert y[i] == 1
mu = np.array([e["fit_scores"].mean() for e in ex]); sd = np.array([e["fit_scores"].std() + 1e-8 for e in ex])
s = np.array([(ex[k]["test_scores"][i] - mu[k]) / sd[k] for k in range(len(ex))])
am = int(s.argmin())
print("seed", int(meta["seed"]), "owner", types[own], order[own], round(float(s[own]), 2),
      "score rule ->", types[am], order[am], round(float(s[am]), 2),
      "ceiling of", order[am], round(float(-mu[am] / sd[am]), 2))

FAM = {"padim": "PaDiM", "patchcore": "PatchCore", "cfa": "CFA", "fastflow": "FastFlow", "stfpm": "STFPM"}
labels = [f"{FAM[types[k]]} \u00b7 {order[k].replace('_', ' ')}" for k in range(len(s))]
rank = np.argsort(s)  # lowest score at the top: that is the expert the score rule picks
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, ax = plt.subplots(figsize=(4.3, 3.4), dpi=300)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
n = len(s)
for row, k in enumerate(rank):
    v = float(s[k]); yy = n - 1 - row
    col = BLUE if k == own else ORANGE if k == am else NEUTRAL
    z_ = 3 if k in (own, am) else 2
    ax.scatter([v], [yy], s=42, color=col, edgecolors="white", linewidths=1.5, zorder=z_)
    if k in (own, am):
        ax.text(v * 1.09, yy, f"{v:.2f}", va="center", ha="left", color=INK, fontsize=7.5)
ax.set_xscale("log")
ax.set_xlim(max(0.8, 0.7 * float(s.min())), 1.4 * float(s.max()))
ax.set_xticks([2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
ax.minorticks_off()
ax.set_yticks(range(n))
ax.set_yticklabels([labels[k] for k in rank[::-1]], color=INK2, fontsize=7.8)
ax.set_ylim(-0.8, n - 0.4)
# (v2) no threshold line: the hybrid rule is no longer part of the method
ax.set_xlabel(r"calibrated score $\tilde{s}_k(x)$ (log scale)", color=INK2)
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(AXIS); ax.tick_params(axis="both", colors=INK2, length=0)
from matplotlib.lines import Line2D
mk = dict(marker="o", linestyle="", markersize=6.5, markeredgecolor="white", markeredgewidth=1.2)
handles = [Line2D([0], [0], color=BLUE, label="expert of the image's product", **mk),
           Line2D([0], [0], color=ORANGE, label="lowest score, chosen\nby the score rule", **mk),
           Line2D([0], [0], color=NEUTRAL, label="other experts", **mk)]
leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 0.0), frameon=False, fontsize=6.8, handletextpad=0.2, labelspacing=0.7)
for t in leg.get_texts(): t.set_color(INK)
fig.tight_layout()
fig.savefig(f"{OUT}/example_scores_v3.pdf"); fig.savefig(f"{OUT}/example_scores_v3.png")
print("done")
