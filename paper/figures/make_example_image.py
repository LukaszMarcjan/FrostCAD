"""Fig. 2(a): the MVTec AD test image hazelnut/test/crack/007.png with its ground-truth outline.

The functions and the drawing lines are those of the asset script used for the paper's figures,
restricted to this one image.

    python make_example_image.py OUT_DIR [MVTEC_ROOT]

MVTEC_ROOT defaults to $FEPOOLS_VISUAL_DATASETS_ROOT/mvtec_ad, else data/mvtec_ad in the repository.
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
ROOT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.environ.get("FEPOOLS_VISUAL_DATASETS_ROOT", os.path.join(HERE, "..", "..", "data")), "mvtec_ad")
SIZE = 256


def load(path, size=SIZE, mode="RGB"):
    im = Image.open(path).convert(mode).resize((size, size), Image.BILINEAR)
    return np.asarray(im)


def contour(mask):
    m = mask > 0.5
    return m & ~ndimage.binary_erosion(m, iterations=2)


def save_with_contour(img, mask, path, color=(255, 255, 255)):
    out = img.copy()
    edge = contour(mask)
    halo = ndimage.binary_dilation(edge, iterations=1) & ~edge
    out[halo] = (11, 11, 11)
    out[edge] = color
    Image.fromarray(out).save(path)


os.makedirs(OUT, exist_ok=True)
# the real anomalous test image and its ground-truth mask
test_img = f"{ROOT}/hazelnut/test/crack/007.png"
gt = load(f"{ROOT}/hazelnut/ground_truth/crack/007_mask.png", mode="L") / 255.0
save_with_contour(load(test_img), gt, f"{OUT}/test_crack007.png")
print("wrote", f"{OUT}/test_crack007.png")
