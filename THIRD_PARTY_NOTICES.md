# Third-party code, methods, data and models

The code of this repository is under the MIT License (`LICENSE`), except the parts listed under
"Adapted code", which keep their original license. No dataset and no pretrained weight is
included; they are downloaded by the user under their own licenses (see `README.md`, "Datasets"
and "Pretrained weights").

## Models used in the paper

License of the public code of each method, and where the code in this repository comes from. A
public repository without a license file grants no right to reuse its code; no code was taken from
those repositories, nor from the GPL-licensed STFPM repository. Licenses were checked on
2026-12-23.

| Model | Role in the paper | Reference | Public code and its license | Code in this repository |
|---|---|---|---|---|
| PaDiM | expert, continual baseline | [Defard et al., ICPR Workshops 2021](https://arxiv.org/abs/2011.08785) | https://github.com/xiahaifeng1995/PaDiM-Anomaly-Detection-Localization-master (unofficial), Apache-2.0 | own implementation, MIT |
| PatchCore | expert, continual baseline, detector of ReplayCAD | [Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265) | https://github.com/amazon-science/patchcore-inspection, Apache-2.0 | adapted, Apache-2.0 |
| CFA | expert, continual baseline | [Lee et al., IEEE Access 2022](https://arxiv.org/abs/2206.04325) | https://github.com/sungwool/CFA_for_anomaly_localization, no license file | own implementation, MIT |
| FastFlow | expert, continual baseline | [Yu et al., arXiv:2111.07677](https://arxiv.org/abs/2111.07677) | anomalib and https://github.com/gathierry/FastFlow (unofficial), Apache-2.0; FrEIA, MIT | adapted, Apache-2.0; coupling block, MIT |
| STFPM | expert, continual baseline | [Wang et al., BMVC 2021](https://arxiv.org/abs/2103.04257) | https://github.com/gdwang08/STFPM, GPL-3.0 | own implementation, MIT |
| UCAD | baseline | [Liu et al., AAAI 2024](https://arxiv.org/abs/2401.01010) | https://github.com/jiaq-liu/UCAD, no license file | own implementation, MIT |
| ReplayCAD | baseline | [Hu et al., IJCAI 2025](https://arxiv.org/abs/2505.06603) | https://github.com/HULEI7/ReplayCAD, no license file | own implementation, MIT |
| GCR (routing rule only) | router comparison | [Chae et al., arXiv:2601.01856](https://arxiv.org/abs/2601.01856) | https://github.com/jw-chae/GCR, no license file | own implementation, MIT |

The pretrained networks (ResNet-18, EfficientNet-B0, ViT-B/16, SAM, latent diffusion and Stable
Diffusion v1.5) and their licenses are listed in `README.md`, "Pretrained weights".

Please cite the papers of the models you use.

## Adapted code (license obligations apply)

| File | Source | License |
|---|---|---|
| `src/pyclad/models/patchcore/patchcore.py` (feature aggregation, patching, greedy coreset sampler) | PatchCore, https://github.com/amazon-science/patchcore-inspection, Copyright Amazon.com, Inc. or its affiliates | Apache-2.0 (`LICENSES/Apache-2.0.txt`, `NOTICE`) |
| `src/pyclad/models/fastflow/architecture.py` (flow blocks, anomaly map, loss) | anomalib FastFlow, https://github.com/open-edge-platform/anomalib, Copyright (C) 2022-2025 Intel Corporation, based on https://github.com/gathierry/FastFlow, Copyright (c) 2022 @gathierry | Apache-2.0 (`LICENSES/Apache-2.0.txt`, `NOTICE`) |
| `src/pyclad/models/fastflow/standard/flow.py` (coupling block) | follows the AllInOneBlock of FrEIA, https://github.com/vislearn/FrEIA | MIT (`LICENSES/MIT-FrEIA.txt`) |

Each adapted file names its source and states that it was modified.

## Independent implementations of published methods (no code copied)

These files implement methods from their papers. Where the authors' public code fixes details
that the paper leaves open (constants, distance formulas), the implementation follows them, but
no code is copied. Please cite the papers when you use these baselines.

| File | Method | Reference |
|---|---|---|
| `src/pyclad/models/padim/` | PaDiM | Defard et al., ICPR Workshops 2021 |
| `src/pyclad/models/cfa/` | CFA | Lee et al., IEEE Access 2022; authors' code https://github.com/sungwool/CFA_for_anomaly_localization; `standard/coordconv.py` implements CoordConv ([Liu et al., NeurIPS 2018](https://arxiv.org/abs/1807.03247)) |
| `src/pyclad/models/stfpm/` | STFPM | Wang et al., BMVC 2021 |
| `src/pyclad/models/draem/simulator.py` | DRAEM anomaly simulator | [Zavrtanik et al., ICCV 2021](https://arxiv.org/abs/2108.07610); https://github.com/VitjanZ/DRAEM (MIT) |
| `src/pyclad/models/ucad/` | UCAD, including its structure contrastive loss written from the paper | Liu et al., AAAI 2024 |
| `src/pyclad/strategies/replaycad/` | ReplayCAD, built on Hugging Face Diffusers | Hu et al., IJCAI 2025 |
| `paper/gcr_router/` | routing rule of GCR, written from the method so that it reproduces the authors' public release | Chae et al., arXiv:2601.01856 |

## Libraries installed as dependencies

PyTorch, torchvision, NumPy, SciPy, scikit-learn, pydantic, Pillow, PyTorch Lightning and
matplotlib, plus timm, segment-anything, diffusers, transformers, accelerate and safetensors for
the UCAD and ReplayCAD baselines. They are installed by `pip` under their own licenses and are not
part of this repository.
