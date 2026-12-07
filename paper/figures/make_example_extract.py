"""Small extract of the MVTec AD expert sets that make_example_scores_v3.py reads.

The figure needs, for the five-family pool of seed offset 0, the image scores of every
expert on its training images and on the test images, and the test labels. This script
copies exactly these arrays from the full expert sets (runs/bank/mvtec/resnet18) into
paper/figures/data/bank_mvtec_resnet18 with the same file layout, so the figure can be
redrawn without the full expert sets (which hold anomaly maps and descriptors).

    python paper/figures/make_example_extract.py runs/bank/mvtec/resnet18 [OUT_DIR]
"""
import os
import sys

import numpy as np

BANK = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                                           "bank_mvtec_resnet18")
FAMS = ["padim", "patchcore", "cfa", "fastflow", "stfpm"]  # five-family pool: family of expert t = FAMS[t % 5]

meta = np.load(f"{BANK}/padim/offset_0/meta.npz", allow_pickle=True)
os.makedirs(f"{OUT}/padim/offset_0", exist_ok=True)
np.savez_compressed(f"{OUT}/padim/offset_0/meta.npz", concepts=meta["concepts"], seed=meta["seed"],
                    test_task=meta["test_task"], test_label=meta["test_label"])
for t in range(len(meta["concepts"])):
    fam = FAMS[t % len(FAMS)]
    e = np.load(f"{BANK}/{fam}/offset_0/expert_{t:02d}.npz")
    os.makedirs(f"{OUT}/{fam}/offset_0", exist_ok=True)
    np.savez_compressed(f"{OUT}/{fam}/offset_0/expert_{t:02d}.npz", fit_scores=e["fit_scores"],
                        test_scores=e["test_scores"])
print("wrote", OUT)
