"""Deterministic synthetic-defect validation sets for modality-aware routing.

Wraps the Perlin defect simulator that already ships with DRAEM
(``fepools.models.draem.simulator.SyntheticAnomalyDataset``) and *materialises*
it into tensors, once per (task, seed).

Materialising is not an optimisation. The simulator advances a single
``np.random.Generator`` inside ``__getitem__``, so what it returns depends on
access order; two experts streaming it independently would be scored on
different defects, and the reliability ranking would measure the data loader
rather than the expert. Every expert must see byte-identical inputs.

The generator is a *measurement instrument*, not a tuned component: the same
settings and the same seed stream are used for every expert and every task
(design doc SS3.2). Severity sweeps and the alternative-generator check belong
in the ablation, not in the default path.

``perlin_threshold`` defaults to 0.8 here, not to DRAEM's 0.5. Measured over 30
images at 64x64, the threshold controls mask coverage as:

    threshold   median coverage   fraction <= 10 %
    0.5         0.501             0.00
    0.6         0.276             0.00
    0.7         0.138             0.07
    0.8         0.055             0.93

DRAEM's 0.5 is tuned for training augmentation, where a large corruption is
useful. It is wrong for measurement: the first real run drew a mask covering
50.7 % of the image, and at that size "localises the defect" and "responds
everywhere" score the same, while image-level detection saturates because such
a change is trivial to spot. Real MVTec/VisA defects are a few percent, which is
what 0.8 produces. ``coverage_range`` then enforces the band by rejection
sampling, so the instrument cannot silently drift back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch

from fepools.models.draem.simulator import SyntheticAnomalyDataset


@dataclass(frozen=True)
class SyntheticValidationSet:
    """Paired nominal and synthetically defective images with ground-truth masks."""

    clean: torch.Tensor  # (N, C, H, W), float in [0, 1]
    anomalous: torch.Tensor  # (N, C, H, W), float in [0, 1]
    masks: torch.Tensor  # (N, 1, H, W), binary
    seed: int
    generator: str
    #: Realised mask coverage per sample, so the instrument is auditable.
    coverage: tuple = ()
    coverage_range: tuple = (0.0, 1.0)
    #: Samples the builder could not place inside the band within its attempt budget.
    out_of_band: int = 0

    def __len__(self) -> int:
        return int(self.clean.shape[0])


def build_synthetic_validation_set(
    clean_images: torch.Tensor,
    *,
    seed: int,
    source_images: Sequence[torch.Tensor] = (),
    perlin_scale_min: int = 0,
    perlin_scale_max: int = 6,
    perlin_threshold: float = 0.8,
    anomaly_blend_range: tuple[float, float] = (0.2, 1.0),
    coverage_range: tuple[float, float] = (0.005, 0.10),
    max_attempts: int = 24,
    generator: str = "draem_perlin",
) -> SyntheticValidationSet:
    """Materialise a synthetic-defect validation set from nominal images.

    ``source_images`` empty selects the random-colour fallback, so the default
    path has no external data dependency. Pass DTD textures (via
    ``fepools.models.draem.simulator.load_source_images``) for the harder
    robustness arm.
    """
    if clean_images.ndim != 4:
        raise ValueError(f"Expected clean_images to be a 4D tensor, got {tuple(clean_images.shape)}")
    if clean_images.shape[0] == 0:
        raise ValueError("Expected at least one clean image")

    dataset = SyntheticAnomalyDataset(
        clean_images=clean_images,
        source_images=list(source_images),
        allow_random_color_fallback=True,
        texture_augmentation=False,
        texture_augmentation_count=0,
        perlin_scale_min=perlin_scale_min,
        perlin_scale_max=perlin_scale_max,
        perlin_threshold=perlin_threshold,
        anomaly_blend_range=anomaly_blend_range,
        anomaly_probability=1.0,
        rotation_degrees=0.0,
        rotation_probability=0.0,
        random_seed=seed,
    )

    cleans: List[torch.Tensor] = []
    anomalous: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    coverage: List[float] = []
    out_of_band = 0
    low, high = float(coverage_range[0]), float(coverage_range[1])

    # Rejection sampling on mask coverage. The DRAEM simulator accepts anything
    # between 1 % and 75 %, and the first real run drew 50.7 % - a "defect"
    # covering half the image makes localisation untestable (a map that responds
    # everywhere scores the same as one that localises) and makes image-level
    # detection saturate. Real MVTec/VisA defects are a few percent, so the band
    # is narrowed here rather than in the simulator, which DRAEM's own training
    # depends on.
    #
    # Sequential access, single process: this is what makes the result reproducible.
    for index in range(len(dataset)):
        best = None
        best_gap = float("inf")
        for attempt in range(max(1, int(max_attempts))):
            source = dataset if attempt == 0 else _retry_dataset(dataset, seed, index, attempt)
            clean_image, anomalous_image, mask = source[index]
            frac = float(mask.mean())
            if low <= frac <= high:
                best, best_gap = (clean_image, anomalous_image, mask, frac), 0.0
                break
            gap = (low - frac) if frac < low else (frac - high)
            if gap < best_gap:
                best, best_gap = (clean_image, anomalous_image, mask, frac), gap
        if best_gap > 0.0:
            out_of_band += 1
        clean_image, anomalous_image, mask, frac = best
        cleans.append(clean_image)
        anomalous.append(anomalous_image)
        masks.append(mask)
        coverage.append(frac)

    return SyntheticValidationSet(
        clean=torch.stack(cleans),
        anomalous=torch.stack(anomalous),
        masks=torch.stack(masks),
        seed=int(seed),
        generator=generator,
        coverage=tuple(coverage),
        coverage_range=(low, high),
        out_of_band=out_of_band,
    )


def _retry_dataset(template: SyntheticAnomalyDataset, seed: int, index: int, attempt: int):
    """A fresh simulator at a derived seed, for one more try at an in-band mask.

    A new instance rather than a re-draw from the same one: the simulator's RNG
    is shared across items, so re-drawing would shift every later sample and the
    result would stop being reproducible per index.
    """
    return SyntheticAnomalyDataset(
        clean_images=template.clean_images,
        source_images=template.source_images,
        allow_random_color_fallback=template.allow_random_color_fallback,
        texture_augmentation=template.texture_augmentation,
        texture_augmentation_count=template.texture_augmentation_count,
        perlin_scale_min=template.perlin_scale_min,
        perlin_scale_max=template.perlin_scale_max,
        perlin_threshold=template.perlin_threshold,
        anomaly_blend_range=template.anomaly_blend_range,
        anomaly_probability=template.anomaly_probability,
        rotation_degrees=template.rotation_degrees,
        rotation_probability=template.rotation_probability,
        random_seed=int(seed) * 1_000_003 + index * 9_176 + attempt,
    )


@dataclass(frozen=True)
class SyntheticValidationArrays:
    """Numpy form of :class:`SyntheticValidationSet`, in the caller's own value range."""

    clean: "np.ndarray"
    anomalous: "np.ndarray"
    masks: "np.ndarray"
    seed: int
    generator: str
    coverage: tuple = ()
    coverage_range: tuple = (0.0, 1.0)
    out_of_band: int = 0

    def __len__(self) -> int:
        return int(self.clean.shape[0])


def build_synthetic_validation_set_from_array(
    clean_images: "np.ndarray",
    *,
    seed: int,
    source_images: Sequence[torch.Tensor] = (),
    perlin_scale_min: int = 0,
    perlin_scale_max: int = 6,
    perlin_threshold: float = 0.8,
    anomaly_blend_range: tuple[float, float] = (0.2, 1.0),
    coverage_range: tuple[float, float] = (0.005, 0.10),
    max_attempts: int = 24,
    generator: str = "draem_perlin",
) -> SyntheticValidationArrays:
    """Numpy entry point that **preserves the caller's value range**.

    The simulator blends in [0,1] and clamps there, which is correct for the
    families that receive [0,1] inputs and destructive for the families that
    receive standardised ones — and in this pipeline both exist side by side
    (PaDiM and PatchCore were fed [0,1] while CFA, FastFlow and STFPM were fed
    standardised inputs). Scoring an expert on inputs outside its own
    distribution would measure the rescaling, not the expert.

    So: map the batch linearly onto [0,1], generate, then map back with the
    inverse. Masks are unaffected, and a constant batch is passed through
    unscaled rather than dividing by a zero range.
    """
    import numpy as np

    array = np.asarray(clean_images)
    if array.ndim != 4:
        raise ValueError(f"Expected a 4D array, got {array.shape}")

    # Layout detection. The arrays this pipeline hands to experts are
    # channels-LAST (N, H, W, C); assuming channel-first made the simulator read
    # the width from the channel axis and emit a (N, 1, H, C) mask, which then
    # failed the shape check against a (N, 1, H, W) anomaly map. Only a real run
    # surfaced that, so the layout is now detected rather than assumed.
    channels_last = False
    if array.shape[1] in (1, 3):
        channels_last = False
    elif array.shape[-1] in (1, 3):
        channels_last = True
    else:
        raise ValueError(
            f"Cannot determine the channel layout of an array with shape {array.shape}: "
            "neither axis 1 nor the last axis looks like a channel count (1 or 3)"
        )
    if channels_last:
        array = np.transpose(array, (0, 3, 1, 2))

    lo = float(np.min(array))
    hi = float(np.max(array))
    span = hi - lo
    rescaled = ((array - lo) / span) if span > 1e-8 else np.clip(array, 0.0, 1.0)

    produced = build_synthetic_validation_set(
        torch.as_tensor(np.ascontiguousarray(rescaled), dtype=torch.float32),
        seed=seed,
        source_images=source_images,
        perlin_scale_min=perlin_scale_min,
        perlin_scale_max=perlin_scale_max,
        perlin_threshold=perlin_threshold,
        anomaly_blend_range=anomaly_blend_range,
        coverage_range=coverage_range,
        max_attempts=max_attempts,
        generator=generator,
    )

    def back(tensor: torch.Tensor) -> "np.ndarray":
        values = tensor.detach().cpu().numpy()
        if span > 1e-8:
            values = values * span + lo
        if channels_last:
            values = np.transpose(values, (0, 2, 3, 1))
        return np.ascontiguousarray(values.astype(array.dtype, copy=False))

    return SyntheticValidationArrays(
        clean=back(produced.clean),
        anomalous=back(produced.anomalous),
        # Masks are deliberately left channel-first (N, 1, H, W) regardless of the
        # input layout, because that is the shape anomaly maps come back in.
        masks=produced.masks.detach().cpu().numpy(),
        seed=produced.seed,
        generator=produced.generator,
        coverage=produced.coverage,
        coverage_range=produced.coverage_range,
        out_of_band=produced.out_of_band,
    )


__all__: List[str] = [
    "SyntheticValidationSet",
    "SyntheticValidationArrays",
    "build_synthetic_validation_set",
    "build_synthetic_validation_set_from_array",
]
