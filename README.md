# FrostCAD: Frozen Expert Pools for Continual Industrial Anomaly Detection Without Task Labels

Code for the paper "FrostCAD: Frozen Expert Pools for Continual Industrial Anomaly Detection
Without Task Labels" by Łukasz Marcjan (AGH University of Krakow), Dorota Wilk-Kołodziejczyk (AGH
University of Krakow), and Roberto Corizzo (American University).

The code is built on [pyCLAD](https://github.com/lifelonglab/pyCLAD), a Python library for
continual anomaly detection. See "Dependency choice" and "Citation".

## What the method does

The method keeps a pool of frozen one-class detectors, one expert per product, and needs no
task label at test time.

- **Expert.** The normal training images of a product are split once, with a fixed seed, into
  a training part (80%), on which the expert is fitted and frozen, and a held-out part (20%),
  which only calibrates it. Experts come from five families: PaDiM, PatchCore, CFA, FastFlow
  and STFPM.
- **Domain router.** Every image is described by a frozen ImageNet ResNet-18 (spatial means of
  the four residual stages, 960 values, unit length). A test image goes to the expert whose
  centroid of training descriptors has the largest cosine. The router never reads an anomaly
  score, and only the chosen expert runs.
- **Alarms and masks.** The image score of the chosen expert is turned into a conformal p-value
  against its scores on its held-out images, and an alarm is raised when p <= alpha (0.05).
  Pixel p-values against the held-out anomaly maps, with the Benjamini-Hochberg procedure at
  level q (0.05), give the defect mask.
- **Pool growth.** A batch of 16 images of a new task is compared with every expert by the
  cosine distance of its mean descriptor to the expert's centroid. An expert accepts the batch
  when the distance is at most twice the 0.99 quantile of a cross-fitted null of 200 draws from
  its own training images. The closest accepting expert is updated; if none accepts, a new
  expert is added.

The experiments fit every expert once and record its scores, maps and descriptors in an
**expert set** (one detector family, one benchmark, one seed). All routing, alarm, mask and
growth rules are then evaluated offline on these recordings, without running the experts again.

## Repository layout

```
README.md            this file
LICENSE              MIT license of the vendored pyCLAD code (applies to the whole repository,
                     except the adapted files listed in THIRD_PARTY_NOTICES.md)
NOTICE               notices required by the Apache-2.0 code adapted from PatchCore and anomalib
THIRD_PARTY_NOTICES.md  models used in the paper and their licenses; origin of adapted code
LICENSES/            license texts of the adapted code (Apache-2.0, MIT for FrEIA)
pyproject.toml       package metadata and dependencies (pip install -e .)
requirements.txt     exact versions of the environment in which the commands below were tested
src/pyclad/          vendored subset of pyCLAD: detectors, continual variants, dataset readers,
                     metrics, runners' modules, and pyclad/analysis/bank_policies.py (the method)
scripts/             experiment runners
  run_expert_bank.py              one expert set (fit, freeze, record scores, maps, descriptors)
  run_continual_visual_ad_cl.py   single continual detectors built from the families
  run_multi_expert_bytes.py       standalone UCAD and ReplayCAD runs (with run_multi_expert_v2.py)
  run_router_ablation.py          router ablation
  run_continual_visual_ad*.py, cl_factory.py   shared runner code loaded by the scripts above
  reproduce.sh                    commands of every experiment in the paper
paper/               table and figure generators (code only; they read the outputs of the runners)
  paper_numbers.py   decisions and evaluation on the expert sets -> out/results/*.json
  halves_json.py     update-or-duplicate summary -> out/halves.json
  gen_tables.py      LaTeX tables of the paper
  collect.py         readable dump of out/results (mean and standard deviation over seeds)
  extract_table.py   print one table of the generated file by its label
  bwt/               backward transfer (tab:bwt)
  figures/           fig:method and fig:example
  gcr_router/        routing rule of GCR on the stored experts (router comparison)
```

## Dependency choice: vendored pyCLAD subset

The experiments were written on top of [pyCLAD](https://github.com/lifelonglab/pyCLAD), an MIT-licensed library for continual anomaly
detection. The latest pyCLAD release on PyPI (0.3.0) has no image anomaly detectors at all: it
lacks PaDiM, PatchCore, CFA, FastFlow and STFPM, their continual variants (PaDiM CL, PatchCore
CL, CFA CL with full or bounded history), the readers for MVTec AD, VisA, MPDD, DAGM and BTech,
the pixel-level metrics, UCAD, ReplayCAD and the multi-expert runner modules. A "pinned package
plus a small patch" would therefore have been most of the code. This repository instead vendors
the minimal subset of pyCLAD that the scripts import (138 modules under `src/pyclad`, found by
following every import, including lazy ones, from the scripts below), under its original
package name `pyclad`, so the code runs unchanged. The pyCLAD MIT license and its copyright
notice are kept in `LICENSE`.

The copied code is unchanged except for paths (file paths in docstrings, the default dataset and
output locations of the scripts, the default input locations of the paper scripts) and the
removal of a reference to earlier work from one docstring in `bank_policies.py`. The UCAD
contrastive loss is rewritten from the paper and gives the same values. Only what
the paper uses is kept: the runners' model table lists the six detectors of the paper (PaDiM,
PatchCore, CFA, FastFlow, STFPM, UCAD; ReplayCAD runs as a strategy), and the routing variants
of the multi-expert runner that the paper does not use were removed (the paper's runs use
`--router min_score --corrections v1`, whose results are unchanged by this removal). The readers
of the runners' optional manifest-based dataset mode are not included; choosing it raises an
import error. The routing rule of GCR is implemented offline in `paper/gcr_router` (see "Tables
and figures of the paper").

## Installation

Python 3.10 or newer (tested with 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .                 # expert sets, decisions, single continual detectors, tables, figures
pip install -e ".[ucad]"         # optional: UCAD baseline (timm, segment-anything)
pip install -e ".[replaycad]"    # optional: ReplayCAD baseline (diffusers, transformers, segment-anything)
```

`requirements.txt` lists the exact versions of the environment in which the checks of this
README were run (CPU, macOS). The versions used for the GPU runs were not recorded.

**STFPM and PyTorch Lightning.** With PyTorch Lightning 2.2 or newer, a refit after scoring
keeps the STFPM student in eval mode. Expert sets fit each expert once and are not affected. The
continual STFPM baselines (naive and replay) must be run with
`--config-json '{"train_mode_on_fit": true}'`, as
`scripts/reproduce.sh` does; the paper reports only these runs.

Pretrained weights are downloaded on first use (see "Pretrained weights" below). UCAD and
ReplayCAD also need the SAM ViT-H checkpoint `sam_vit_h_4b8939.pth` from
https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth (2.6 GB);
`scripts/reproduce.sh` expects it at `checkpoints/sam_vit_h_4b8939.pth` or at `$SAM_CKPT`.

## Datasets

This repository contains no image, mask or other file of the datasets. Download each benchmark
from its official source, under its license, and place it under one folder, by default `data/`
in the repository (ignored by git).

| Benchmark | Products | Official source | License | Folder |
|---|---|---|---|---|
| MVTec AD | 15 | https://www.mvtec.com/company/research/datasets/mvtec-ad (archive `mvtec_anomaly_detection.tar.xz`) | CC BY-NC-SA 4.0, non-commercial use only | `data/mvtec_ad/` |
| VisA | 12 | archive https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar and split file `split_csv/1cls.csv` of https://github.com/amazon-science/spot-diff | CC BY 4.0 | `data/VisA/` |
| MPDD | 6 | https://github.com/stepanje/MPDD (download link in its README) | CC BY-NC-SA 4.0 (`LICENSE` of that repository) | `data/MPDD/` |
| DAGM 2007 | 10 | Zenodo, https://doi.org/10.5281/zenodo.8086136 (`Class1.zip` to `Class10.zip`) | CC BY 4.0 | `data/dagm/` |
| BTAD | 3 | https://avires.dimi.uniud.it/papers/btad/btad.zip, linked from https://github.com/pankajmishra000/VT-ADL | CC BY-SA 4.0, as stated in the authors' repository | `data/BTech_Dataset_transformed/` |

Preparation:

- **MVTec AD:** extract the archive into `data/mvtec_ad/`, which then holds the 15 product folders.
- **VisA:** extract the archive into `data/VisA/`, so that the products are `data/VisA/<product>/`.
  Copy `split_csv/1cls.csv` from the spot-diff repository to `data/VisA/split_csv/1cls.csv`. The
  readers use the original layout with this split file; the repository's `prepare_data.py`
  step is not needed.
- **MPDD:** place the six product folders in `data/MPDD/`.
- **DAGM 2007:** extract the ten zip files into `data/dagm/`. Each class folder must contain
  `Train/` and `Test/`, each with a `Label/` folder that holds the defect masks `*_label.PNG`;
  please check this layout after extraction. Our experiments read the same images from a
  re-upload on Kaggle (folder `DAGM_KaggleUpload`, which the readers also accept); the original
  release on Zenodo is the source we recommend. Defective images of the training split are not
  used, because the experts are fitted on normal images only.
- **BTAD:** extract `btad.zip` into `data/`, which gives `data/BTech_Dataset_transformed/`.

Expected layout. The products form the tasks in the sorted order of their folder names (for
VisA, the order of `split_csv/1cls.csv`, which is also alphabetical; for DAGM, Class1, Class10,
Class2, ..., Class9):

```
data/
  mvtec_ad/<product>/train/good/*.png
                     test/<good|defect type>/*.png
                     ground_truth/<defect type>/*_mask.png
  VisA/split_csv/1cls.csv            # the official split file; image paths are relative to VisA/
  VisA/<product>/Data/Images/{Normal,Anomaly}/*.JPG, Data/Masks/Anomaly/*.png
  MPDD/<product>/train/good, test/<good|defect type>, ground_truth/<defect type>/*_mask.png
  dagm/Class<k>/Train/*.PNG, Train/Label/*_label.PNG
                Test/*.PNG,  Test/Label/*_label.PNG
  BTech_Dataset_transformed/<01|02|03>/train/ok, test/<ok|ko>, ground_truth/ko
```

The readers find the folders through the environment variable `PYCLAD_VISUAL_DATASETS_ROOT`
(the folder that holds the five benchmark folders; `scripts/reproduce.sh` sets it to `data/` if it is unset).
Accepted folder names are `mvtec_ad`, `mvtec` or `mvtec_anomaly_detection`; `VisA` or `visa`;
`MPDD` or `mpdd`; `dagm`, `DAGM_KaggleUpload` or `dagm_kaggleupload`; and
`BTech_Dataset_transformed`, `btech_dataset_transformed` or `btech`. A single benchmark can also
be given with `--root` (expert sets) or `PYCLAD_MVTEC_ROOT` / `PYCLAD_VISA_ROOT`.

```bash
export PYCLAD_VISUAL_DATASETS_ROOT=$PWD/data
```

If you use the datasets, please cite them:

- MVTec AD: P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD - A Comprehensive
  Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019,
  doi:10.1109/CVPR.2019.00982; and P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger,
  IJCV 129(4):1038-1059, 2021, doi:10.1007/s11263-020-01400-4.
- VisA: Y. Zou, J. Jeong, L. Pemula, D. Zhang, O. Dabeer, "SPot-the-Difference Self-Supervised
  Pre-training for Anomaly Detection and Segmentation", ECCV 2022,
  doi:10.1007/978-3-031-20056-4_23.
- MPDD: S. Jezek, M. Jonak, R. Burget, P. Dvorak, M. Skotak, "Deep learning-based defect
  detection of metal parts: evaluating current methods in complex conditions", ICUMT 2021,
  doi:10.1109/ICUMT54235.2021.9631567.
- DAGM 2007: M. Wieler, T. Hahn, F. A. Hamprecht, "Weakly supervised learning for industrial
  optical inspection", 2007, dataset, doi:10.5281/zenodo.8086136.
- BTAD: P. Mishra, R. Verk, D. Fornasier, C. Piciarelli, G. L. Foresti, "VT-ADL: A Vision
  Transformer Network for Image Anomaly Detection and Localization", ISIE 2021,
  doi:10.1109/ISIE45552.2021.9576231.

## Pretrained weights

No weight file is included. The libraries download them on first use, except the SAM checkpoint
(see "Installation"). By downloading them you accept their licenses.

| Model | Used by | Downloaded by | License |
|---|---|---|---|
| ResNet-18, ImageNet-1k (`IMAGENET1K_V1`), [He et al., CVPR 2016](https://arxiv.org/abs/1512.03385) | experts, domain router, GCR tokens | torchvision | torchvision is BSD-3-Clause and states no separate license for the weights; they are trained on ImageNet, whose terms may apply |
| EfficientNet-B0, ImageNet-1k (`IMAGENET1K_V1`), [Tan and Le, ICML 2019](https://arxiv.org/abs/1905.11946) | experts in the backbone check | torchvision | as above |
| [ViT-B/16 `vit_base_patch16_224.augreg_in21k`](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k), [Steiner et al., TMLR 2022](https://arxiv.org/abs/2106.10270) | UCAD | timm (Hugging Face) | Apache-2.0 |
| [SAM ViT-H `sam_vit_h_4b8939.pth`](https://github.com/facebookresearch/segment-anything), [Kirillov et al., ICCV 2023](https://arxiv.org/abs/2304.02643) | UCAD, ReplayCAD masks | manual download | Apache-2.0 |
| [`CompVis/ldm-text2im-large-256`](https://huggingface.co/CompVis/ldm-text2im-large-256), [Rombach et al., CVPR 2022](https://arxiv.org/abs/2112.10752) | ReplayCAD on MVTec AD, MPDD, DAGM and BTAD | diffusers (Hugging Face) | Apache-2.0 |
| [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [Rombach et al., CVPR 2022](https://arxiv.org/abs/2112.10752) | ReplayCAD on VisA | diffusers (Hugging Face) | CreativeML OpenRAIL-M, with use restrictions |

The detection models themselves (PaDiM, PatchCore, CFA, FastFlow, STFPM, UCAD, ReplayCAD and
GCR), their papers and the licenses of their public code are listed in `THIRD_PARTY_NOTICES.md`.

## Run one expert set

One family, one benchmark, one seed offset (offsets 0, 1, 2 give seeds 33158374, 1465339467 and
1273345680 of master seed 123). Results go to `runs/bank/<benchmark>/<variant>/<family>/offset_<k>/`,
the layout that the evaluation reads:

```bash
python scripts/run_expert_bank.py --benchmark mpdd --family padim --backbone resnet18 \
    --seed-offset 0 --master-seed 123 --holdout-fraction 0.2 --epochs 50 --batch-size 32 \
    --device cuda:0 --output-dir runs/bank/mpdd/resnet18/padim/offset_0
```

Each set holds `meta.npz` (split, labels, masks), `features.npz` (descriptors of every image),
one `expert_<t>.npz` per product (scores on its training images, on every held-out image and on
every test image, maps on its own held-out and test images at 112 x 112, fit and scoring time,
bytes) and a `.done` marker. A killed job resumes from the experts already saved. Variants:
`--backbone efficientnet_b0` (backbone check), `--coreset-ratio R` (PatchCore memory sweep,
variant `resnet18_coresetR`), `--contamination c` (variant `resnet18_contamc`) and `--halves`
(update or duplicate; writes `halves_<t>.npz` into the existing ResNet-18 set).

The paper uses 5 benchmarks x 5 families x 3 seeds with ResNet-18 experts, the same with
EfficientNet-B0, PatchCore coreset ratios 0.01, 0.025 and 0.25 on MPDD and VisA, the halves of
every ResNet-18 set, and contamination 0.05 and 0.10 on the first seed
(`scripts/reproduce.sh`, parts `experts`, `coreset`, `halves` and `contamination`).

## Run the decisions and evaluation

`src/pyclad/analysis/bank_policies.py` implements the domain router, the minimum-score rule
with calibration on the training or held-out images, task-identity routing, conformal alarms,
Benjamini-Hochberg masks, the domain test and the minimum-score growth rule, and assembles
single-family and five-family pools from the expert sets of one seed. `paper/paper_numbers.py`
runs it for every benchmark, variant and seed found under `runs/bank` and writes one JSON per
group into `out/results/`:

```bash
python paper/paper_numbers.py runs/bank out/results 6          # 6 worker processes
OUT=out/halves.json python paper/halves_json.py                  # update or duplicate (run from the repo root)
python paper/collect.py out/results                              # readable summary
python -m pyclad.analysis.bank_policies --root runs/bank --out out/bank_summary.md   # Markdown report
```

Parameters (tab:hparams) are the defaults of these scripts: alpha = 0.05, q = 0.05, batch of
16 images for growth decisions, 200 null draws with theta = 2 Q_0.99, held-out fraction 0.2,
maps at 112 x 112.

## Single continual detectors and router ablation

```bash
# PaDiM CL, PatchCore CL, CFA CL (full history / bounded), FastFlow and STFPM (naive / replay)
python scripts/run_continual_visual_ad_cl.py --model padim --strategy cl --benchmark mpdd \
    --backbone resnet18 --pretrained --batch-size 32 --epochs 50 --n-runs 1 --seed-offset 0 \
    --master-seed 123 --replay-buffer-fraction 0.2 --device cuda:0 --eval-level both \
    --pixel-threshold-mode train-quantile --pixel-threshold-quantile 0.95 \
    --output-dir runs/cl_baselines/mpdd/resnet18/padim_cl_buf0.2

# STFPM needs train_mode_on_fit; the tag _bnfix is the directory name that the table scripts read
python scripts/run_continual_visual_ad_cl.py --model stfpm --strategy naive --benchmark mpdd \
    --backbone resnet18 --pretrained --batch-size 32 --epochs 50 --n-runs 1 --seed-offset 0 \
    --master-seed 123 --replay-buffer-fraction 0.2 --device cuda:0 --eval-level both \
    --pixel-threshold-mode train-quantile --pixel-threshold-quantile 0.95 \
    --output-dir runs/cl_baselines/mpdd/resnet18/stfpm_naive_buf0.2_bnfix \
    --config-json '{"train_mode_on_fit": true}'

# UCAD and ReplayCAD (reduced protocol) as one-member pools that always update their member
BENCHES=mpdd SEEDS=0 bash scripts/reproduce.sh ucad
BENCHES=mpdd SEEDS=0 bash scripts/reproduce.sh replaycad

# router ablation (needs the ResNet-18 expert sets for image AUROC)
python scripts/run_router_ablation.py --benchmarks mpdd --seed-offset 0 --backbone resnet18 \
    --bank-root runs/bank --device cuda:0 --output runs/router_ablation/mpdd_resnet18_offset_0.json
```

`scripts/reproduce.sh` holds every configuration of the paper. `DRY_RUN=1` prints the exact
commands without running them.

## Tables and figures of the paper

The repository contains code only, no result file. The tables and figures are built from the
outputs of the runs above: the expert sets in `runs/bank`, the run directories of the single
continual detectors, UCAD, ReplayCAD and the router ablation in `runs/`, and the files that
`paper_numbers.py` and `halves_json.py` write to `out/`. All commands run from the repository
root.

```bash
mkdir -p out
python paper/paper_numbers.py runs/bank out/results 6
OUT=out/halves.json python paper/halves_json.py
python paper/gen_tables.py out/results out/halves.json out/tables.tex
python paper/extract_table.py out/tables.tex tab:routing        # print one table
python paper/bwt/compute_bwt.py --repo . --results out/results --out out/bwt
```

| Label | Command | Reads |
|---|---|---|
| tab:hparams | none (static table; the values are the script defaults listed above) | |
| tab:routing, tab:alarms, tab:masks, tab:contam, tab:growth, tab:cost | `gen_tables.py`, then `extract_table.py out/tables.tex <label>` | `out/results` |
| tab:halves | same | `out/halves.json` |
| tab:baselines, tab:backbone | same | `out/results`, `runs/` (single continual detectors, UCAD, ReplayCAD) |
| tab:bwt | `compute_bwt.py` as above, writes `out/bwt/table_bwt.tex` | `runs/bank`, `runs/` |
| GCR routing rule (router comparison) | `python paper/gcr_router/extract_features.py`, then `python paper/gcr_router/route_and_evaluate.py` | `runs/bank`, `runs/router_ablation`, the datasets in `data/` |
| fig:method | `python paper/figures/make_workflow.py --out out/workflow.pdf` | `runs/bank/mvtec/resnet18/padim/offset_0`, MVTec AD |
| fig:example (a) | `python paper/figures/make_example_image.py out` | MVTec AD |
| fig:example (b) | `python paper/figures/make_example_scores_v3.py out runs/bank/mvtec/resnet18` | `runs/bank` |

Notes:

- `out/tables.tex` also holds `tab:pools`, `tab:coreset` and `tab:router` (router ablation),
  whose numbers are quoted in the text of the paper.
- The tables use `\best{}` (bold) and `\pending{}` (gray, a cell with fewer than three
  completed seeds), e.g. `\newcommand{\best}[1]{\textbf{#1}}` and
  `\newcommand{\pending}[1]{\textcolor{gray}{#1}}`.
- `gen_tables.py` reads the run directories under `runs/` of the repository root; set
  `PYCLAD_REPO=DIR` to read them under `DIR/runs` instead.
- `compute_bwt.py` re-evaluates every pool after every learning step from the expert sets and
  checks the last step against `out/results`; `--article PATH` also checks the values of
  tab:baselines in a LaTeX file.
- `paper/gcr_router/` replaces the domain router by the routing rule of GCR (Chae et al.,
  arXiv:2601.01856) on the same frozen experts: K = 196 greedy k-center patch prototypes per
  product, M_r = 32 random routing tokens, summed squared distance to the nearest prototype.
  The tokens come from the ImageNet ResNet-18 of the experts (layer 2 averaged to the 14 x 14
  grid of layer 3, concatenated with layer 3) in place of GCR's OpenCLIP ViT-B/16. The docstring
  of `gcr_common.py` lists the details of the rule. `extract_features.py` caches tokens and
  prototype banks in `paper/gcr_router/cache` (about 1.4 GB for the five benchmarks);
  `route_and_evaluate.py` routes, evaluates, writes `paper/gcr_router/results*` and the LaTeX
  rows, and checks the centroid router against `runs/router_ablation`.
- `make_workflow.py` takes `--bank` and `--images` to point to other locations.
  `paper/figures/make_example_extract.py` copies the image scores that fig:example (b) needs
  from the expert sets.

## Expected runtime and hardware

| Step | Hardware | Time |
|---|---|---|
| One expert set | 1 GPU (NVIDIA L40 or H100), 4 CPU cores, 24 GB RAM | fitting and scoring take 1 to 20 min for most sets, 58 min for PatchCore on VisA and 96 min for PatchCore on DAGM (ResNet-18, first seed); peak GPU memory at most 3 GB |
| All expert sets of the paper | as above | about 300 jobs; up to 8 h wall time requested per job |
| Single continual detector, one seed | 1 GPU, 8 cores, 64 GB RAM | under 3 h on MVTec AD and VisA |
| UCAD or ReplayCAD, one seed | 1 GPU (L40 or H100), 64 GB RAM | ReplayCAD reduced on MVTec AD about 26 h on an L40; DAGM with an evaluation after every task 55 to 60 h |
| Router ablation, one job | 1 GPU, 16 GB RAM | 1 to 2 min per benchmark, 6 min for the joint stream (descriptors and linear classifiers only), plus image loading |
| `paper_numbers.py` | CPU | about 20 s for MPDD and BTech, one seed (2 workers); minutes per group on the larger benchmarks |
| Tables, BWT from JSON, fig:example | CPU | seconds |
| `compute_bwt.py`, `make_workflow.py` | CPU | about 10 s each, given the expert sets |

## Reproduce all experiments

`scripts/reproduce.sh` runs the experiments of the paper one after another on one machine:

```bash
export PYCLAD_VISUAL_DATASETS_ROOT=$PWD/data
DRY_RUN=1 bash scripts/reproduce.sh all      # print every command
bash scripts/reproduce.sh experts            # then coreset, halves, contamination, baselines,
                                             # ucad, replaycad, router, gcr, tables
```

The full set takes many GPU days. `BENCHES`, `FAMILIES`, `BACKBONES` and `SEEDS` select a part of
it, for example one expert set:

```bash
BENCHES=mpdd FAMILIES=padim BACKBONES=resnet18 SEEDS=0 bash scripts/reproduce.sh experts
```

`DEVICE` sets the device (default `cuda:0`), `PYTHON` the interpreter and `SAM_CKPT` the SAM
checkpoint. A run whose result already exists is skipped, so an interrupted call can be repeated.
To use a job scheduler, submit the commands that `DRY_RUN=1` prints.

## License

The code is released under the MIT License (`LICENSE`). Files adapted from other projects keep
their licenses; they are listed in `THIRD_PARTY_NOTICES.md`, with the license texts in
`LICENSES/` and the required notices in `NOTICE`. The vendored pyCLAD code keeps its original
copyright notice. The datasets and the pretrained
weights are not part of this repository and have their own licenses (see "Datasets" and
"Pretrained weights"); MVTec AD and MPDD, for example, may be used for non-commercial purposes
only.

## Citation

If you use this code, please cite the paper:

```bibtex
@unpublished{marcjan2026frostcad,
  title  = {{FrostCAD}: Frozen Expert Pools for Continual Industrial Anomaly Detection Without Task Labels},
  author = {Marcjan, {\L}ukasz and Wilk-Ko{\l}odziejczyk, Dorota and Corizzo, Roberto},
  year   = {2026},
  note   = {Manuscript}
}
```

and pyCLAD, the library it is built on:

```bibtex
@article{faber2025pyclad,
  title   = {{pyCLAD}: The universal framework for continual lifelong anomaly detection},
  author  = {Faber, Kamil and Sniezynski, Bartlomiej and Japkowicz, Nathalie and Corizzo, Roberto},
  journal = {SoftwareX},
  volume  = {29},
  pages   = {101994},
  year    = {2025},
  doi     = {10.1016/j.softx.2024.101994}
}
```
