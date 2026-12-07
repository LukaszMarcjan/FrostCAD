# Third-party code, methods, data and models

The code of this repository is under the MIT License (`LICENSE`), except the parts listed under
"Adapted code", which keep their original license. No dataset and no pretrained weight is
included; they are downloaded by the user under their own licenses (see `README.md`, "Datasets"
and "Pretrained weights").

## Adapted code (license obligations apply)

| File | Source | License |
|---|---|---|
| `src/fepools/models/patchcore/patchcore.py` (feature aggregation, patching, greedy coreset sampler) | PatchCore, https://github.com/amazon-science/patchcore-inspection, Copyright Amazon.com, Inc. or its affiliates | Apache-2.0 (`LICENSES/Apache-2.0.txt`, `NOTICE`) |
| `src/fepools/models/fastflow/architecture.py` (flow blocks, anomaly map, loss) | anomalib FastFlow, https://github.com/open-edge-platform/anomalib, Copyright (C) 2022-2025 Intel Corporation, based on https://github.com/gathierry/FastFlow, Copyright (c) 2022 @gathierry | Apache-2.0 (`LICENSES/Apache-2.0.txt`, `NOTICE`) |
| `src/fepools/models/fastflow/standard/flow.py` (coupling block) | follows the AllInOneBlock of FrEIA, https://github.com/vislearn/FrEIA | MIT (`LICENSES/MIT-FrEIA.txt`) |

Each adapted file names its source and states that it was modified.

## Independent implementations of published methods (no code copied)

These files implement methods from their papers. Where the authors' public code fixes details
that the paper leaves open (constants, distance formulas), the implementation follows them, but
no code is copied. Please cite the papers when you use these baselines.

| File | Method | Reference |
|---|---|---|
| `src/fepools/models/padim/` | PaDiM | Defard et al., ICPR Workshops 2021 |
| `src/fepools/models/cfa/` | CFA | Lee et al., IEEE Access 2022; authors' code https://github.com/sungwool/CFA_for_anomaly_localization |
| `src/fepools/models/stfpm/` | STFPM | Wang et al., BMVC 2021 |
| `src/fepools/models/draem/simulator.py` | DRAEM anomaly simulator | Zavrtanik et al., ICCV 2021; https://github.com/VitjanZ/DRAEM (MIT) |
| `src/fepools/models/ucad/` | UCAD, including its structure contrastive loss written from the paper | Liu et al., AAAI 2024 |
| `src/fepools/strategies/replaycad/` | ReplayCAD, built on Hugging Face Diffusers | Hu et al., 2025 |
| `paper/gcr_router/` | routing rule of GCR, written from the method so that it reproduces the authors' public release | Chae et al., arXiv:2601.01856 |

## Libraries installed as dependencies

PyTorch, torchvision, NumPy, SciPy, scikit-learn, pydantic, Pillow, PyTorch Lightning and
matplotlib, plus timm, segment-anything, diffusers, transformers, accelerate and safetensors for
the UCAD and ReplayCAD baselines. They are installed by `pip` under their own licenses and are not
part of this repository.
