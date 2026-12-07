"""Multi-expert continual visual AD runner — heterogeneous expert ensemble.

Derived from ``run_continual_visual_ad_step_schedule_v2.py``. Key differences:

* Builds a :class:`HeterogeneousExpertEnsemble` (one frozen expert per
  training step) instead of a single CL model.
* New CLI flags:
    - ``--expert-types padim,patchcore,cfa,fastflow,stfpm`` — comma list
      of model types; round-robin over training steps.
    - ``--router oracle|min_score|max_conf`` — routing strategy at
      inference; default ``min_score``.
* Adds :class:`RoutingAccuracyCallback` to log per-concept oracle vs
  router-chosen expert.
* Strategy is :class:`MultiExpertStrategy` — does not use ``--strategy``
  (it's its own strategy class).

Example
-------
Homogeneous 5×PatchCore + Oracle on MVTec 3×5 (sanity ceiling):

    python scripts/run_multi_expert_v2.py \\
        --expert-types patchcore --router oracle \\
        --benchmark mvtec --root /path/to/mvtec_ad \\
        --step-schedule 3x5 --eval-level both \\
        --n-runs 1 --master-seed 123

Heterogeneous round-robin (5 types) + unsupervised min_score on MVTec 10-1×5:

    python scripts/run_multi_expert_v2.py \\
        --expert-types padim,patchcore,cfa,fastflow,stfpm \\
        --router min_score \\
        --benchmark mvtec --root /path/to/mvtec_ad \\
        --step-schedule 10-1x5 --eval-level both
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import pathlib
import sys
import time
from typing import Any, Callable, List

from fepools.callbacks.callback import Callback
from fepools.callbacks.evaluation.memory_usage import MemoryUsageCallback
from fepools.callbacks.evaluation.rectangular_concept_metric_with_mask import (
    RectangularConceptMetricCallbackWithMask,
)
from fepools.callbacks.evaluation.routing_accuracy_callback import (
    RoutingAccuracyCallback,
)
from fepools.callbacks.evaluation.time_evaluation import TimeEvaluationCallback
from fepools.data.concept import Concept
from fepools.data.datasets.concepts_dataset import ConceptsDataset
from fepools.data.readers.visual_step_schedule import (
    apply_step_schedule,
    compute_first_seen_step,
    parse_step_schedule,
)
from fepools.metrics.base.average_precision import AveragePrecision
from fepools.metrics.base.f1_score import F1Score
from fepools.metrics.base.roc_auc import RocAuc
from fepools.metrics.continual.final_step_average import FinalStepAverage
from fepools.metrics.continual.rectangular_forgetting_measure import (
    RectangularForgettingMeasure,
)
from fepools.metrics.continual.rectangular_forward_transfer import (
    RectangularForwardTransfer,
)
from fepools.metrics.continual.rectangular_new_task_acquisition import (
    RectangularNewTaskAcquisition,
)
from fepools.models.model import Model
from fepools.models.vision.heterogeneous_expert_ensemble import (
    ExpertFactory,
    HeterogeneousExpertEnsemble,
)
from fepools.models.vision.config_scope import scope_config_json
from fepools.models.vision.routers import build_router
from fepools.output.output_writer import InfoProvider
from fepools.scenarios.concept_incremental import ConceptIncrementalScenario
from fepools.strategies.vision.multi_expert import MultiExpertStrategy

logger = logging.getLogger(__name__)


def _load_module(filename: str, alias: str):
    module_path = pathlib.Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


_LEVELS = _load_module("run_continual_visual_ad_levels.py", "fepools_visual_levels_runner_me")
_BASE = _LEVELS._BASE
_CL_FACTORY = _load_module("cl_factory.py", "fepools_visual_me_cl_factory")


_SUPPORTED_EXPERT_TYPES = sorted(_BASE.MODEL_SPECS.keys())
# Models that have dedicated CL strategies (use --strategy cl in cl_factory).
# Others (fastflow, stfpm, etc.) fall back to --strategy replay.
_CL_NATIVE_TYPES = {"padim", "patchcore", "cfa"}

# Allocation axis: pool-member names that denote a *continual method*
# rather than a detector family. ReplayCAD is a strategy over PatchCore, not a
# model, so a pool member maps to a (model, strategy) pair.
#
# These are only coherent on the EXTEND branch, where an expert receives further
# tasks through its own continual strategy. In a frozen per-task slot a replay
# method has nothing to replay and a prompt-pool method never sees a second
# task, so the run is refused rather than producing a number under a method name
# that did not actually run.
_CONTINUAL_EXPERT_TYPES = {
    "ucad": ("ucad", "ucad"),
    "replaycad": ("patchcore", "replaycad"),
}

# config-scope: added -- every name a per-type --config-json block may use.
_SCOPED_TYPES = frozenset(set(_SUPPORTED_EXPERT_TYPES) | set(_CONTINUAL_EXPERT_TYPES))


def parse_args() -> argparse.Namespace:
    help_requested = any(argument in {"-h", "--help"} for argument in sys.argv[1:])
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument(
        "--expert-types",
        type=str,
        required=not help_requested,
        help="Comma-separated list of model types for round-robin expert "
        "factories, e.g. 'padim,patchcore,cfa,fastflow,stfpm'. "
        "Pass a single name (e.g. 'patchcore') for a homogeneous ensemble.",
    )
    extra_parser.add_argument(
        "--router",
        type=str,
        choices=["oracle", "min_score", "max_conf"],
        default="min_score",
        help="Routing strategy at inference (default: min_score).",
    )
    extra_parser.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Skip the first N seeds of the master-seed stream. The stream is a "
        "prefix sequence, so --n-runs 3 --seed-offset 3 continues exactly where "
        "--n-runs 3 stopped, with no overlap and no re-derivation.",
    )
    extra_parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Pin cuDNN and the deterministic algorithm set. Off by default: "
        "deterministic kernels can produce different numbers from the ones the "
        "archive was computed with, which would break the run-0 regression "
        "check. Also export CUBLAS_WORKSPACE_CONFIG=:4096:8 before python.",
    )
    extra_parser.add_argument(
        "--corrections",
        type=str,
        # Note: original line kept for reference --
        # choices=["off", "v1"],
        choices=["off", "v1", "v1-legacy"],
        default="off",
        help="Which implementation to run. 'off' (default) is the published code "
        "path, unchanged. 'v1' rebinds the routing modules to the corrected "
        "versions documented in CORRECTIONS_v1.md. 'v1-legacy' uses the same "
        "corrected modules but sets every restore flag back to the original "
        "behaviour - that is the equivalence test, and it must reproduce "
        "an archived run exactly.",
    )
    extra_parser.add_argument(
        "--step-schedule",
        type=str,
        default=None,
        help="CDAD-style step schedule, e.g. '14-1', '10-5', '3x5', '10-1x5', '8-1x4'. "
             "If omitted, runs standard 1-task-per-category continual learning "
             "(square N x N matrix; rectangular metrics degenerate to classic FM/FWT).",
    )
    extra_parser.add_argument(
        "--continual-memory-bank-size",
        type=int,
        default=None,
        help="Unused by multi-expert (kept for CLI parity).",
    )
    extra_parser.add_argument(
        "--log-per-sample-routing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Persist per-sample chosen-expert + raw/normalized scores to a "
             ".routing.npz sidecar next to the JSON snapshot.",
    )
    extra_parser.add_argument(
        "--cumulative-cl",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Each new expert sees cumulative data (tasks 0..i) and is trained "
             "via the CL strategy native to its model type. For padim/patchcore/cfa: "
             "their dedicated CL variants (ContinualPaDiM/PatchCore/CFA + cl strategy). "
             "For fastflow/stfpm: base model + ReplayStrategy with buffer. "
             "Default: False (each expert trained naively on its own task only).",
    )
    extra_parser.add_argument(
        "--dynamic-growth",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Adaptive ensemble: per new task, decide build-vs-update based on "
             "existing experts' normalized anomaly scores on the new task. If the "
             "lowest normalized score ≤ --growth-threshold, UPDATE that expert via "
             "its retained CL strategy; otherwise BUILD a new one. Mutually "
             "exclusive with --cumulative-cl.",
    )
    extra_parser.add_argument(
        "--growth-threshold",
        type=float,
        default=0.0,
        help="Z-score threshold for dynamic_growth decision. 0.0 = update if new "
             "task looks at least as normal as expert's training mean. Lower "
             "(e.g. -0.5) = stricter: only very-normal-looking tasks merge. "
             "Higher (e.g. 0.5) = more permissive merging.",
    )
    extra_parser.add_argument(
        "--expert-assignment",
        choices=["round_robin", "best"],
        default="round_robin",
        help="How to assign a model type to each task (naive mode only). "
             "'round_robin' (default): task i -> expert_types[i %% len]. "
             "'best': train one candidate per type on a fit-split, pick the type "
             "that best separates the task from previously-seen tasks (AUROC "
             "proxy; tightest normal distribution for the first task), then "
             "retrain the winner on full data. Candidate pool = --expert-types.",
    )
    extra_parser.add_argument(
        "--assignment-val-fraction",
        type=float,
        default=0.2,
        help="Held-out fraction of each task's normals used to score candidate "
             "experts during --expert-assignment best (default 0.2).",
    )
    # mask-step-alias: added -- opt-in; without it ReplayCAD sees the same config as before.
    extra_parser.add_argument(
        "--replaycad-mask-keys-by-step",
        action="store_true",
        help="Make ReplayCAD's per-product mask policies (mask_modes, "
             "mask_target_area_fractions) also apply under the step names of a "
             "--step-schedule run (step_k -> its products). Off by default.",
    )
    # eval-final-only: added -- opt-in; without it every task is evaluated as before.
    extra_parser.add_argument(
        "--eval-final-only",
        action="store_true",
        help="Evaluate the test concepts only after the last training step "
             "(final row of the metric matrix only; per-step metrics such as "
             "forgetting are not computed). Needs --corrections v1 or v1-legacy. "
             "Off by default.",
    )

    extra_args, remaining = extra_parser.parse_known_args()
    if help_requested:
        print("Multi-expert (v2) options:")
        print("  --expert-types LIST                comma list, round-robin per training step")
        print("  --router {oracle,min_score,max_conf}")
        print("  --seed-offset N                    skip the first N seeds (resume after a wall kill)")
        print("  --deterministic                    pin cuDNN; changes numbers, off by default")
        print("  --corrections {off,v1,v1-legacy}   off = published code path (default);")
        print("                                     v1 = corrected modules, see CORRECTIONS_v1.md;")
        print("                                     v1-legacy = corrected modules, original behaviour")
        print("                                                 (the equivalence test)")
        print("  --step-schedule SPEC               CDAD-style schedule")
        print()

    # Validate --expert-types early so we can use the first type as a
    # placeholder for the downstream parser's required --model arg.
    if not help_requested and extra_args.expert_types is None:
        raise SystemExit("--expert-types is required (e.g. 'patchcore' or 'padim,patchcore,cfa,fastflow,stfpm').")
    expert_types = (
        [t.strip().lower() for t in extra_args.expert_types.split(",") if t.strip()]
        if extra_args.expert_types is not None
        else []
    )

    original_argv = sys.argv[:]
    try:
        # _LEVELS / _BASE parse_args require --model and --strategy from fixed
        # sets. Multi-expert doesn't use a single --model (it has --expert-types)
        # and ignores --strategy; inject harmless placeholders so the underlying
        # parser is happy. The placeholder --model uses the first expert type so
        # build_model_config() picks up a valid spec when called for config
        # construction downstream.
        if "--model" not in remaining and expert_types:
            remaining = remaining + ["--model", expert_types[0]]
        if "--strategy" not in remaining:
            remaining = remaining + ["--strategy", "naive"]
        sys.argv = [sys.argv[0], *remaining]
        args = _LEVELS.parse_args()
    finally:
        sys.argv = original_argv

    # --step-schedule is now optional: omitted → standard 1-task-per-category CL.
    if not expert_types:
        raise SystemExit("--expert-types parsed to an empty list.")
    # Note: original line kept for reference --
    # unknown = [t for t in expert_types if t not in _SUPPORTED_EXPERT_TYPES]
    unknown = [
        t for t in expert_types
        if t not in _SUPPORTED_EXPERT_TYPES and t not in _CONTINUAL_EXPERT_TYPES
    ]
    if unknown:
        raise SystemExit(
            # Note: original line kept for reference --
            # f"Unknown expert types {unknown}. Supported: {_SUPPORTED_EXPERT_TYPES}"
            f"Unknown expert types {unknown}. Supported: {_SUPPORTED_EXPERT_TYPES} "
            f"plus continual methods {sorted(_CONTINUAL_EXPERT_TYPES)}"
        )

    continual = [t for t in expert_types if t in _CONTINUAL_EXPERT_TYPES]
    if continual and not (extra_args.cumulative_cl or extra_args.dynamic_growth):
        raise SystemExit(
            f"Expert type(s) {continual} are continual methods and are only coherent "
            "with an extend policy (--dynamic-growth or --cumulative-cl). Under base "
            "banking each expert is frozen after a single task, where a replay method "
            "has nothing to replay and a prompt-pool method never sees a second task - "
            "the result would carry the method's name without being that method."
        )

    args.expert_types = expert_types
    args.router = extra_args.router
    args.deterministic = bool(extra_args.deterministic)
    args.seed_offset = int(extra_args.seed_offset)
    args.step_schedule = extra_args.step_schedule
    args.continual_memory_bank_size = extra_args.continual_memory_bank_size
    args.log_per_sample_routing = bool(extra_args.log_per_sample_routing)
    args.cumulative_cl = bool(extra_args.cumulative_cl)
    args.dynamic_growth = bool(extra_args.dynamic_growth)
    args.growth_threshold = float(extra_args.growth_threshold)
    args.expert_assignment = str(extra_args.expert_assignment)
    args.assignment_val_fraction = float(extra_args.assignment_val_fraction)
    # Note: extra_parser values only reach the run through this block; without
    # this line args.corrections does not exist and main() raises AttributeError.
    args.corrections = str(extra_args.corrections)
    # mask-step-alias / eval-final-only: added --
    args.replaycad_mask_keys_by_step = bool(extra_args.replaycad_mask_keys_by_step)
    args.eval_final_only = bool(extra_args.eval_final_only)
    # eval-final-only: added -- the final-only scenario subclasses the v1 scenario, so with
    # --corrections off it would silently switch scenario implementations; refuse instead.
    if args.eval_final_only and str(extra_args.corrections) == "off":
        raise SystemExit(
            "--eval-final-only builds on the v1 scenario; use it with --corrections v1 "
            "(or v1-legacy), not off"
        )
    if args.expert_assignment == "best" and (args.cumulative_cl or args.dynamic_growth):
        raise SystemExit(
            "--expert-assignment best is only supported in naive mode "
            "(not with --cumulative-cl / --dynamic-growth)"
        )
    if args.cumulative_cl and args.dynamic_growth:
        raise SystemExit(
            "--cumulative-cl and --dynamic-growth are mutually exclusive (pick one)"
        )
    args.strategy = "multi_expert"  # purely a label for output filenames

    if args.step_schedule is not None:
        try:
            parse_step_schedule(args.step_schedule)
        except ValueError as exc:
            raise SystemExit(f"Invalid --step-schedule {args.step_schedule!r}: {exc}") from exc

    return args


def build_expert_factory_for_type(model_name: str, args: argparse.Namespace, seed: int) -> ExpertFactory:
    """Return a zero-arg factory that builds a fresh instance of ``model_name``."""

    def factory() -> Model:
        original_model = args.model
        # config-scope: added -- one --config-json reaches every expert, and a
        # field one family needs (UCAD's structure_mode) crashes another's build.
        original_config = getattr(args, "config_json", None)
        try:
            args.model = model_name
            args.config_json = scope_config_json(original_config, model_name, _SCOPED_TYPES)
            config = _BASE.build_model_config(args, seed)
            spec = _BASE.MODEL_SPECS[model_name]
            model_cls = _BASE._load_attr(spec.model_module, spec.model_name)
            return model_cls(config)
        finally:
            args.model = original_model
            args.config_json = original_config

    return factory


# mask-step-alias: added --
def step_concepts_map(ordered_train_names, step_names, step_schedule):
    """Step name -> the ordered product names grouped into that step.

    Without a step schedule every train concept is one product and maps to itself.
    """
    ordered_train_names = [str(n) for n in ordered_train_names]
    step_names = [str(n) for n in step_names]
    if step_schedule is None:
        return {name: [name] for name in step_names}
    sizes = parse_step_schedule(step_schedule, total_categories=len(ordered_train_names))
    if len(sizes) != len(step_names):
        raise ValueError(
            f"step schedule {step_schedule!r} has {len(sizes)} steps but the dataset has "
            f"{len(step_names)} train concepts"
        )
    mapping, cursor = {}, 0
    for name, size in zip(step_names, sizes):
        mapping[name] = ordered_train_names[cursor:cursor + size]
        cursor += size
    return mapping


# Note: original line kept for reference --
# def build_cl_expert_factory(args: argparse.Namespace, seed: int, replay_buffer_size: int):
def build_cl_expert_factory(args: argparse.Namespace, seed: int, replay_buffer_size: int, output_path=None):
    """Return a callable ``(type_name) -> (model, strategy)`` for cumulative CL mode.

    Reuses :mod:`scripts/cl_factory` so each expert type gets the CL
    strategy native to its architecture:
      * padim/patchcore/cfa → ContinualPaDiM/PatchCore/CFA + dedicated CL strategy
      * fastflow/stfpm/...  → base model + ReplayStrategy with buffer
    """
    def factory(type_name: str):
        type_name = type_name.lower()
        original_model = args.model
        original_strategy = args.strategy
        original_config = getattr(args, "config_json", None)  # config-scope: added
        # config-scope: scoped by the POOL type name, not the underlying model --
        # replaycad is built as patchcore, and its block belongs to replaycad.
        args.config_json = scope_config_json(original_config, type_name, _SCOPED_TYPES)
        try:
            # Note: a continual method as a pool member maps to a (model,
            # strategy) pair and is built through the base runner, which knows
            # how to construct these strategies; cl_factory would hand PatchCore
            # back as ContinualPatchCore, which is not what ReplayCAD wraps.
            if type_name in _CONTINUAL_EXPERT_TYPES:
                model_name, strategy_name = _CONTINUAL_EXPERT_TYPES[type_name]
                args.model = model_name
                args.strategy = strategy_name
                # A continual method brings its own architecture: UCAD requires a
                # frozen ViT and rejects anything else outright. The run-level
                # --backbone describes the detector families in the pool, not a
                # method that is not one of them, so it is withheld here and the
                # method's own config defaults apply.
                original_backbone = getattr(args, "backbone", None)
                original_freeze = getattr(args, "freeze_backbone", None)
                args.backbone = None
                args.freeze_backbone = None
                try:
                    model, _config = _BASE.build_model(args, seed)
                finally:
                    args.backbone = original_backbone
                    args.freeze_backbone = original_freeze
                replaycad_config = None
                if strategy_name == "replaycad":
                    if output_path is None:
                        raise SystemExit(
                            "ReplayCAD as a pool member needs an output path for its "
                            "per-concept artifacts; build_cl_expert_factory was called "
                            "without one."
                        )
                    replaycad_config = _BASE.build_replaycad_config(
                        args=args, seed=seed, output_path=output_path
                    )
                    # mask-step-alias: added -- only with --replaycad-mask-keys-by-step.
                    step_concepts = getattr(args, "replaycad_step_concepts", None)
                    if replaycad_config is not None and step_concepts:
                        from fepools.strategies.replaycad.config import alias_mask_policy_to_steps

                        replaycad_config = alias_mask_policy_to_steps(replaycad_config, step_concepts)
                        logger.info(
                            "ReplayCAD mask policy by step: modes=%s fractions=%s",
                            replaycad_config.mask_modes,
                            replaycad_config.mask_target_area_fractions,
                        )
                strategy = _BASE.build_strategy(
                    strategy_name,
                    model,
                    lambda: _BASE.build_model(args, seed)[0],
                    replay_buffer_size,
                    replaycad_config,
                )
                return model, strategy

            args.model = type_name
            if type_name in _CL_NATIVE_TYPES:
                args.strategy = "cl"
            else:
                args.strategy = "replay"
            model, _config = _CL_FACTORY.build_model(_BASE, args, seed)
            strategy = _CL_FACTORY.build_strategy(
                _BASE,
                args,
                model,
                model_creation_fn=lambda: _CL_FACTORY.build_model(_BASE, args, seed)[0],
                replay_buffer_size=replay_buffer_size,
                run_dataset=None,
            )
            return model, strategy
        finally:
            args.model = original_model
            args.strategy = original_strategy
            args.config_json = original_config  # config-scope: added
    return factory


def build_ensemble(
    args: argparse.Namespace,
    seed: int,
    replay_buffer_size: int = 0,
    output_path=None,
) -> HeterogeneousExpertEnsemble:
    # A continual pool member has no standalone detector; in extend modes this
    # list is only used for its length and the type labels, so it is built from
    # the underlying model name.
    # Note: original line kept for reference --
    #     build_expert_factory_for_type(name, args, seed) for name in args.expert_types
    factories: List[ExpertFactory] = [
        build_expert_factory_for_type(_CONTINUAL_EXPERT_TYPES.get(name, (name,))[0], args, seed)
        for name in args.expert_types
    ]
    router = build_router(args.router)
    cl_expert_factory = None
    if args.cumulative_cl or args.dynamic_growth:
        # Note: original line kept for reference --
        # cl_expert_factory = build_cl_expert_factory(args, seed, replay_buffer_size)
        cl_expert_factory = build_cl_expert_factory(args, seed, replay_buffer_size, output_path)
    ensemble_kwargs = dict(
        expert_factories=factories,
        router=router,
        type_names=list(args.expert_types),
        cumulative_cl=bool(args.cumulative_cl),
        cl_expert_factory=cl_expert_factory,
        dynamic_growth=bool(args.dynamic_growth),
        growth_threshold=float(args.growth_threshold),
        expert_assignment=str(getattr(args, "expert_assignment", "round_robin")),
        assignment_val_fraction=float(getattr(args, "assignment_val_fraction", 0.2)),
        assignment_seed=int(seed),
        **_legacy_kwargs("ensemble"),  # Note: {} unless --corrections v1-legacy
    )
    return HeterogeneousExpertEnsemble(**ensemble_kwargs)


class _PendingConceptNameTracker(Callback):
    """Tiny callback that forwards train-concept names to the strategy."""

    def __init__(self, strategy: MultiExpertStrategy) -> None:
        self._strategy = strategy

    def before_concept_processing(self, concept: Concept) -> None:
        self._strategy.set_pending_concept_name(concept.name)


def build_callbacks(
    args: argparse.Namespace,
    dataset: ConceptsDataset,
    strategy: MultiExpertStrategy,
    dataset_root: pathlib.Path,
    first_seen_step: dict,
    per_sample_output_path: pathlib.Path | None = None,
) -> List[Callback]:
    legacy_metrics = [FinalStepAverage()]
    schedule_aware_metrics = [
        RectangularForgettingMeasure(),
        RectangularForwardTransfer(),
        RectangularNewTaskAcquisition(),
    ]
    # eval-final-only: added -- with only the last row evaluated, forgetting and forward
    # transfer would read 0.0 ("no forgetting") instead of "not measured", so these
    # per-step metrics are left out of such a run. Every other run keeps them.
    if getattr(args, "eval_final_only", False):
        schedule_aware_metrics = []

    callbacks: List[Callback] = [
        _BASE.ScenarioProgressCallback(dataset),
        _PendingConceptNameTracker(strategy),
    ]

    for base_metric in [RocAuc(), F1Score(), AveragePrecision()]:
        callbacks.append(
            RectangularConceptMetricCallbackWithMask(
                base_metric=base_metric,
                metrics=legacy_metrics,
                schedule_aware_metrics=schedule_aware_metrics,
                first_seen_step=first_seen_step,
            )
        )

    if args.eval_level in {"pixel", "both"}:
        from fepools.callbacks.evaluation.rectangular_visual_pixel_concept_metric_callback_with_mask import (
            RectangularVisualPixelConceptMetricCallbackWithMask,
        )
        from fepools.metrics.base.pixel_aupro import PixelAUPRO
        from fepools.metrics.base.pixel_average_precision import PixelAveragePrecision
        from fepools.metrics.base.pixel_dice_score import PixelDiceScore
        from fepools.metrics.base.pixel_f1_score import PixelF1Score
        from fepools.metrics.base.pixel_iou import PixelIoU
        from fepools.metrics.base.pixel_roc_auc import PixelRocAuc

        callbacks.append(
            RectangularVisualPixelConceptMetricCallbackWithMask(
                strategy=strategy,
                benchmark=args.benchmark,
                root=dataset_root,
                registry_path=args.registry_path,
                categories=args.categories,
                max_test_samples_per_category=args.max_test,
                base_metrics=[
                    PixelRocAuc(),
                    PixelAveragePrecision(),
                    PixelAUPRO(),
                    PixelF1Score(threshold=args.pixel_threshold),
                    PixelDiceScore(threshold=args.pixel_threshold),
                    PixelIoU(threshold=args.pixel_threshold),
                ],
                metrics=legacy_metrics,
                schedule_aware_metrics=schedule_aware_metrics,
                first_seen_step=first_seen_step,
                skip_missing_anomaly_masks=args.pixel_skip_missing_masks,
                threshold_mode=args.pixel_threshold_mode,
                fixed_threshold=args.pixel_threshold,
                threshold_quantile=args.pixel_threshold_quantile,
            )
        )

    callbacks.append(
        RoutingAccuracyCallback(
            strategy=strategy,
            first_seen_step=first_seen_step,
            log_per_sample=bool(getattr(args, "log_per_sample_routing", False)),
            per_sample_output_path=per_sample_output_path,
            **_legacy_kwargs("routing_callback"),  # Note: {} unless v1-legacy
        )
    )
    callbacks.extend([TimeEvaluationCallback(), MemoryUsageCallback()])
    return callbacks


def _schedule_output_suffix(args: argparse.Namespace) -> str:
    types_tag = "-".join(args.expert_types)
    if args.step_schedule is None:
        sched_tag = "noschd-1taskPerConcept"
    else:
        safe = args.step_schedule.replace("×", "x").replace("*", "x")
        sched_tag = f"schd-{safe}-perCat"
    if getattr(args, "dynamic_growth", False):
        thr = f"{args.growth_threshold:+.2f}".replace(".", "p")
        train_mode = f"dynGrow{thr}"
    elif getattr(args, "cumulative_cl", False):
        train_mode = "cumCL"
    else:
        train_mode = "naive"
    # Distinguish per-type "best" assignment from default round-robin so its
    # output files don't collide with existing round-robin runs.
    if getattr(args, "expert_assignment", "round_robin") == "best":
        train_mode = f"{train_mode}-asgnBest"
    router_tag = args.router
    # Note: original line kept for reference --
    # return f"_me-{types_tag}_router-{args.router}_{sched_tag}_train-{train_mode}-v2"
    return f"_me-{types_tag}_router-{router_tag}_{sched_tag}_train-{train_mode}-v2"


def run_single(
    args: argparse.Namespace,
    seed: int,
    run_index: int,
    total_runs: int,
    dataset: ConceptsDataset,
    output_dir: pathlib.Path,
    dataset_root: pathlib.Path,
) -> pathlib.Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ordering_suffix = _BASE.ordering_output_suffix(args)
    pixel_suffix = _LEVELS._pixel_output_suffix(args)
    schedule_suffix = _schedule_output_suffix(args)
    output_path = (
        output_dir
        / f"multi_expert_{args.eval_level}{pixel_suffix}{ordering_suffix}{schedule_suffix}_seed_{seed}.json"
    )
    log_path = output_path.with_suffix(".log")

    with _BASE.seed_log_handler(log_path):
        run_status = _BASE.RunStatusProvider(output_path=output_path, log_path=log_path)
        run_payload = _BASE.create_run_config_payload(
            args=args,
            seed=seed,
            output_path=output_path,
            log_path=log_path,
        )
        run_payload["eval_level"] = args.eval_level
        run_payload["pixel_skip_missing_masks"] = args.pixel_skip_missing_masks
        run_payload["pixel_threshold"] = args.pixel_threshold
        run_payload["pixel_threshold_mode"] = args.pixel_threshold_mode
        run_payload["pixel_threshold_quantile"] = args.pixel_threshold_quantile
        run_payload["step_schedule"] = args.step_schedule
        run_payload["step_schedule_parsed"] = (
            parse_step_schedule(args.step_schedule) if args.step_schedule is not None else None
        )
        run_payload["expert_types"] = args.expert_types
        run_payload["router"] = args.router
        run_payload["runner_variant"] = "multi_expert_v2"
        run_provider = _BASE.RunConfigProvider(run_payload)

        ensemble = None
        strategy = None
        run_dataset: ConceptsDataset | None = None
        callbacks: List[Callback] = []

        def write_snapshot() -> None:
            _BASE.write_result_snapshot(
                output_path=output_path,
                providers=_BASE.collect_result_providers(
                    model=ensemble,
                    run_dataset=run_dataset,
                    strategy=strategy,
                    callbacks=callbacks,
                    extra_providers=[run_provider, run_status],
                ),
                completed_concepts=run_status.completed_concepts(),
            )

        logger.info("═══ Run %d/%d  seed=%d ═══", run_index + 1, total_runs, seed)
        # determinism: original line kept for reference --
        # _BASE.set_global_seeds(seed)
        _BASE.set_global_seeds(seed, deterministic=bool(getattr(args, "deterministic", False)))

        try:
            logger.info("  [1/5] Resolving concept order and step schedule")
            fixed_order, ordering_metadata = _BASE.resolve_fixed_concept_order(args, dataset)
            if fixed_order is not None:
                ordered = _BASE.reorder_dataset(dataset, fixed_order)
            elif args.shuffle_concepts:
                ordered = _BASE.shuffle_dataset(dataset, seed)
                ordering_metadata = {"source": "shuffle", "seed": seed}
            else:
                ordered = dataset
                ordering_metadata = {"source": "dataset"}

            ordered_train_names = [c.name for c in ordered.train_concepts()]
            if args.step_schedule is not None:
                # Step-scheduled mode (rectangular T x N matrix).
                run_dataset = apply_step_schedule(
                    dataset=ordered,
                    schedule=args.step_schedule,
                    group_test=False,
                    name_mode="indexed",
                )
                first_seen_step = dict(
                    zip(
                        ordered_train_names,
                        compute_first_seen_step(ordered_train_names, args.step_schedule),
                    )
                )
                run_payload["schedule_metadata"] = {
                    "step_schedule": args.step_schedule,
                    "step_schedule_parsed": parse_step_schedule(args.step_schedule),
                    "train_steps": [c.name for c in run_dataset.train_concepts()],
                    "test_concepts": [c.name for c in run_dataset.test_concepts()],
                    "first_seen_step": first_seen_step,
                }
                mode_label = f"step-schedule={args.step_schedule}"
            else:
                # Standard 1-task-per-category CL (square N x N matrix).
                run_dataset = ordered
                first_seen_step = {
                    name: i for i, name in enumerate(ordered_train_names)
                }
                run_payload["schedule_metadata"] = {
                    "step_schedule": None,
                    "mode": "one_task_per_concept",
                    "train_steps": ordered_train_names,
                    "test_concepts": [c.name for c in run_dataset.test_concepts()],
                    "first_seen_step": first_seen_step,
                }
                mode_label = "1-task-per-concept (no step schedule)"
            run_status.set_total_concepts(len(run_dataset.train_concepts()))

            logger.info(
                "  Mode: %s  Train steps: %d  Test concepts: %d  expert_types: %s  router: %s",
                mode_label,
                len(run_dataset.train_concepts()),
                len(run_dataset.test_concepts()),
                args.expert_types,
                args.router,
            )

            logger.info("  [2/5] Building ensemble + strategy")
            # Compute replay buffer size (used in cumulative_cl / dynamic_growth
            # modes for FastFlow/STFPM experts that fall back to ReplayStrategy).
            replay_buffer_size = 0
            if args.cumulative_cl or args.dynamic_growth:
                replay_buffer_size = int(_BASE.resolve_replay_buffer_size(args, run_dataset))
                run_payload["replay_buffer_fraction"] = args.replay_buffer_fraction
                run_payload["replay_buffer_size"] = replay_buffer_size
            run_payload["cumulative_cl"] = bool(args.cumulative_cl)
            run_payload["dynamic_growth"] = bool(args.dynamic_growth)
            if args.dynamic_growth:
                run_payload["growth_threshold"] = float(args.growth_threshold)
            # mask-step-alias: added -- step name -> products of that step, read by
            # the expert factory when it builds a ReplayCAD config. None unless
            # --replaycad-mask-keys-by-step is given.
            args.replaycad_step_concepts = None
            if getattr(args, "replaycad_mask_keys_by_step", False):
                args.replaycad_step_concepts = step_concepts_map(
                    ordered_train_names,
                    [c.name for c in run_dataset.train_concepts()],
                    args.step_schedule,
                )
                run_payload["replaycad_mask_keys_by_step"] = True
                run_payload["replaycad_step_concepts"] = args.replaycad_step_concepts
            if getattr(args, "eval_final_only", False):
                run_payload["eval_final_only"] = True
            # Note: original line kept for reference --
            # ensemble = build_ensemble(args, seed, replay_buffer_size=replay_buffer_size)
            ensemble = build_ensemble(args, seed, replay_buffer_size=replay_buffer_size,
                                      output_path=output_path)
            # Note: original line kept for reference --
            # strategy = MultiExpertStrategy(ensemble)
            strategy = MultiExpertStrategy(ensemble, **_legacy_kwargs("strategy"))

            logger.info("  [3/5] Building callbacks")
            per_sample_path = (
                output_path.with_suffix(".routing.npz")
                if args.log_per_sample_routing
                else None
            )
            callbacks = build_callbacks(
                args=args,
                dataset=run_dataset,
                strategy=strategy,
                dataset_root=dataset_root,
                first_seen_step=first_seen_step,
                per_sample_output_path=per_sample_path,
            )
            callbacks.append(
                _BASE.JsonCheckpointCallback(
                    output_path=output_path,
                    run_status_provider=run_status,
                    write_snapshot=write_snapshot,
                )
            )

            # eval-final-only: original construction kept as the default branch --
            if getattr(args, "eval_final_only", False):
                from fepools.scenarios.final_eval_concept_incremental import (
                    FinalEvalConceptIncrementalScenario,
                )

                scenario = FinalEvalConceptIncrementalScenario(
                    dataset=run_dataset,
                    strategy=strategy,
                    callbacks=callbacks,
                )
            else:
                scenario = ConceptIncrementalScenario(
                    dataset=run_dataset,
                    strategy=strategy,
                    callbacks=callbacks,
                )

            logger.info("  [4/5] Running scenario")
            started_at = time.perf_counter()
            scenario.run()
            elapsed = time.perf_counter() - started_at
        except BaseException as exc:
            run_status.mark_failed(exc, _BASE.traceback.format_exc())
            logger.exception(
                "  Run did not finish cleanly; saving partial results to %s", output_path
            )
            try:
                write_snapshot()
            except Exception:
                logger.exception("  Failed to save partial results to %s", output_path)
            raise

        logger.info("  [5/5] Saving results")
        run_status.mark_completed(elapsed_seconds=elapsed)
        skipped_callbacks = [
            type(c).__name__ for c in callbacks if not isinstance(c, InfoProvider)
        ]
        if skipped_callbacks:
            logger.info("    Skipping non-serializable callbacks: %s", skipped_callbacks)
        write_snapshot()
        logger.info("    ✓ finished in %.1fs → %s", elapsed, output_path)

    return output_path


# ---------------------------------------------------------------------------
# Corrections switch.
#
# The module-level imports at the top of this file are deliberately left exactly
# as they were - nothing is deleted, and `--corrections off` (the default) runs
# the published code path byte for byte. `--corrections v1` rebinds four names
# to the corrected modules documented in CORRECTIONS_v1.md:
#
#     heterogeneous_expert_ensemble  -> v1_heterogeneous_expert_ensemble
#     multi_expert                   -> v1_multi_expert
#     concept_incremental            -> v1_concept_incremental
#     routing_accuracy_callback      -> v1_routing_accuracy_callback
#
# Rebinding rather than conditional importing keeps the original import block
# untouched, and works because every use site resolves these names at call time.
# ---------------------------------------------------------------------------

# Note: original line kept for reference --
# CORRECTION_MODES = ("off", "v1")
CORRECTION_MODES = ("off", "v1", "v1-legacy")

#: Restore flags that make the corrected modules behave like the published ones.
#: Every value here is a defect being switched back ON, deliberately, so that
#: the equivalence test can prove the refactor changed nothing else.
#: D6 (recalibration after an expert update) has no restore flag, so a legacy
#: reproduction is only exact for configurations that never update an expert -
#: i.e. cumulative_cl=False and dynamic_growth=False. The archive's six
#: replicated anchors all satisfy that.
_LEGACY_KWARGS = {
    "ensemble": {
        "score_space": "raw",              # D1 raw-vs-normalized gather
        "strict_oracle": False,            # D2 oracle never receives ground truth
        "threshold_mode": "test_quantile",  # D3 threshold from the test batch
        "retain_task_data": True,          # D4 raw training images retained
        "growth_statistic": "z_of_mean",   # D5 growth statistic
    },
    "strategy": {
        "forward_concept_id": False,
        "sticky_eval_concept_id": True,
    },
    "routing_callback": {
        "persist_labels": False,           # D9 routing archive discards labels
    },
}

#: Set by apply_corrections(); read by _legacy_kwargs().
_CORRECTIONS_MODE = "off"


def _legacy_kwargs(target: str) -> dict:
    """Restore-flag kwargs for one construction site, empty unless --corrections v1-legacy."""
    if _CORRECTIONS_MODE != "v1-legacy":
        return {}
    if target not in _LEGACY_KWARGS:
        raise KeyError(f"no legacy kwargs defined for {target!r}")
    return dict(_LEGACY_KWARGS[target])

_V1_MODULES = {
    "fepools.models.vision.v1_heterogeneous_expert_ensemble": (
        "ExpertFactory",
        "HeterogeneousExpertEnsemble",
    ),
    "fepools.strategies.vision.v1_multi_expert": ("MultiExpertStrategy",),
    "fepools.scenarios.v1_concept_incremental": ("ConceptIncrementalScenario",),
    "fepools.callbacks.evaluation.v1_routing_accuracy_callback": ("RoutingAccuracyCallback",),
}


def apply_corrections(mode: str) -> dict:
    """Rebind the routing modules per --corrections; return {symbol: module}."""
    global _CORRECTIONS_MODE
    if mode not in CORRECTION_MODES:
        raise SystemExit(f"--corrections must be one of {CORRECTION_MODES}, got {mode!r}")
    _CORRECTIONS_MODE = mode
    if mode == "off":
        return {}

    import importlib

    rebound: dict = {}
    for module_name, symbols in _V1_MODULES.items():
        module = importlib.import_module(module_name)
        for symbol in symbols:
            if not hasattr(module, symbol):
                raise SystemExit(
                    f"{module_name} does not export {symbol!r}; corrections cannot be applied"
                )
            globals()[symbol] = getattr(module, symbol)
            rebound[symbol] = module_name
    return rebound


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[logging.StreamHandler()],
    )
    logging.getLogger("fepools.scenarios.concept_incremental").setLevel(logging.WARNING)

    rebound = apply_corrections(args.corrections)
    if rebound:
        logger.info(
            "Corrections: v1 - rebound %d symbols (%s)",
            len(rebound), ", ".join(sorted(rebound)),
        )
    else:
        logger.info(
            "Corrections: off - running the published code path, which contains the "
            "defects listed in CORRECTIONS_v1.md. Use --corrections v1 for real runs; "
            "'off' exists to reproduce the archive."
        )

    output_dir = _BASE.resolve_output_dir(args)
    # seed-offset: original line kept for reference --
    # seeds = _BASE.generate_seeds(args.master_seed, args.n_runs)
    #
    # generate_seeds draws from one stream, so the first N are always the same N.
    # Drawing offset+n and keeping the tail continues the series exactly, which
    # is what lets a job killed at the wall be resumed without overlap.
    _offset = int(getattr(args, "seed_offset", 0))
    seeds = _BASE.generate_seeds(args.master_seed, _offset + args.n_runs)[_offset:]
    logger.info("Master seed: %d  →  per-run seeds: %s", args.master_seed, seeds)
    logger.info("Results directory: %s", output_dir)
    logger.info("Multi-expert: expert_types=%s router=%s schedule=%s",
                args.expert_types, args.router, args.step_schedule)

    # solo-replaycad: original line kept for reference --
    # spec = _BASE.MODEL_SPECS[args.expert_types[0]]
    # A pool that starts with replaycad has no MODEL_SPECS entry under that name:
    # replaycad is a strategy over PatchCore, so its preprocessing is PatchCore's.
    # Types that are models themselves (every other type, ucad and one_for_more
    # included) keep their own spec.
    _first_type = args.expert_types[0]
    if _first_type not in _BASE.MODEL_SPECS and _first_type in _CONTINUAL_EXPERT_TYPES:
        _first_type = _CONTINUAL_EXPERT_TYPES[_first_type][0]
    spec = _BASE.MODEL_SPECS[_first_type]
    resize = int(args.resize) if args.resize is not None else spec.default_resize
    resize_to = (resize, resize)
    dataset_root = _BASE.resolve_visual_benchmark_root(
        benchmark=args.benchmark,
        root=args.root,
        registry_path=args.registry_path,
    )
    logger.info("Dataset root: %s", dataset_root)
    dataset = _BASE.read_registered_visual_benchmark_dataset(
        benchmark=args.benchmark,
        root=dataset_root,
        registry_path=args.registry_path,
        categories=args.categories,
        data_mode="numpy",
        resize_to=resize_to,
        color_mode="rgb",
        max_train_samples_per_category=args.max_train,
        max_test_samples_per_category=args.max_test,
    )
    _BASE.log_dataset_overview(dataset, "Loaded dataset order:")

    saved: list[pathlib.Path] = []
    for run_index, seed in enumerate(seeds):
        path = run_single(
            args=args,
            seed=seed,
            run_index=run_index,
            total_runs=len(seeds),
            dataset=dataset,
            output_dir=output_dir,
            dataset_root=dataset_root,
        )
        saved.append(path)

    logger.info("All %d runs complete.", len(saved))
    for path in saved:
        logger.info("  %s", path)


if __name__ == "__main__":
    main()
