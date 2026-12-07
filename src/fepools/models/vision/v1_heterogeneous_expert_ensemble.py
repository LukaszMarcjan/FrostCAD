"""Meta-model: per-task frozen experts + router for continual AD (corrected v1).

Standalone corrected copy of ``heterogeneous_expert_ensemble.py``. The
original file is left byte-identical; this module carries fixes FIX-1
through FIX-6 (defects D1-D6). Every fix site is marked with a
``# FIX-<n> (...)`` comment. See CORRECTIONS_v1.md.

Every fix that changes numerical behaviour is guarded by a constructor
flag whose *default* is the corrected behaviour and whose alternative
value reproduces the original behaviour exactly, so a before/after
correction table can be produced from one code base:

===========================  ==========================  =====================
constructor flag             corrected default            original behaviour
===========================  ==========================  =====================
``score_space``              ``"normalized"``             ``"raw"``
``strict_oracle``            ``True``                     ``False``
``threshold_mode``           ``"train_quantile"``         ``"test_quantile"``
``retain_task_data``         ``None`` (auto by mode)      ``True``
``growth_statistic``         ``"mean_z"``                 ``"z_of_mean"``
===========================  ==========================  =====================

``growth_statistic`` carries a measured caveat: the router's normalization is
affine, so ``"mean_z"`` and ``"z_of_mean"`` are algebraically identical for the
MinAnomalyScore/MaxConfidence family (verified to 3e-15). The scale error the
defect describes is fixed by the third value ``"mean_z_se"``; see FIX-5.

FIX-6 (recalibration over all concepts owned by an updated expert) has no
"original" switch of its own: it is enabled by ``retain_task_data`` and
degrades loudly, with a logged limitation, when retention is disabled.

For each training step, fits a fresh expert on that step's data,
freezes it, and appends to an ordered list. At inference, all experts
score the input batch and a :class:`Router` selects, per sample, which
expert's score to use.

Supports two factory modes through ``expert_factories``:

* Homogeneous: a single-element list — every task gets a fresh instance
  of the same model class (e.g. ``[lambda: build_patchcore()]``).
* Heterogeneous round-robin: multiple factories — task ``i`` uses
  ``expert_factories[i % len(expert_factories)]`` (e.g. PatchCore →
  PaDiM → CFA → FastFlow → STFPM → PatchCore → ...).

The ensemble is itself a :class:`Model`, so it plugs into the existing
scenario / strategy / callback pipeline without changes. Pixel-level
evaluation works via :meth:`score_maps` which routes per sample on
image-level scores then returns the chosen expert's per-sample map.

Routing requires per-expert calibration on validation normals to avoid
score-scale dominance. The ensemble does this automatically inside
:meth:`fit_new_expert` by scoring the same training-normal batch with
the new expert (training normals are the only easy-to-get in-distribution
data inside a CL scenario). The same pass now also records each expert's
decision threshold (FIX-3).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from fepools.models.model import Model
from fepools.models.vision.routers import MinAnomalyScoreRouter, OracleRouter, Router

logger = logging.getLogger(__name__)


ExpertFactory = Callable[[], Model]

_SCORE_SPACES = {"normalized", "raw"}
_THRESHOLD_MODES = {"train_quantile", "test_quantile"}
_GROWTH_STATISTICS = {"mean_z", "z_of_mean", "mean_z_se"}


class HeterogeneousExpertEnsemble(Model):
    """Per-task frozen experts + router-based selection at inference.

    Two training modes:

    * ``cumulative_cl=False`` (default) — each new expert is built fresh and
      trained on its own task data only. Pure architectural CL: no
      forgetting because experts are independent.
    * ``cumulative_cl=True`` — each new expert is built fresh and then
      trained on the cumulative data of all tasks seen so far, using the
      CL strategy native to its model type (per-task Gaussians for PaDiM,
      per-task banks for PatchCore, per-task descriptors + replay for
      CFA, generic replay buffer for FastFlow/STFPM). This combines
      architectural CL with algorithmic CL: each expert is itself a CL
      learner trained on a progressively larger task history.

    The ``cl_expert_factory`` callable handles the CL-aware construction.
    It receives ``(type_name)`` and returns ``(model, strategy)`` — the
    strategy is fed historical task data sequentially, after which only
    the model is retained (with full CL state).

    Parameters new in v1
    --------------------
    score_space:
        ``"normalized"`` (default, FIX-1) returns the anomaly score in the
        same space the router compared in. ``"raw"`` reproduces the
        original gather-from-raw behaviour.
    strict_oracle:
        ``True`` (default, FIX-2) raises when an :class:`OracleRouter` is
        installed but no ``concept_id`` reaches inference. ``False``
        restores the original silent "everything goes to expert 0" path.
    threshold_mode:
        ``"train_quantile"`` (default, FIX-3) thresholds each sample with
        the operating point its scoring expert recorded on TRAINING
        normals. ``"test_quantile"`` restores the original test-batch
        quantile.
    threshold_quantile:
        Quantile used by both threshold modes (default ``0.95``).
    retain_task_data:
        ``None`` (default, FIX-4) retains raw task data only in the modes
        that actually read it. ``True``/``False`` force the decision.
    growth_statistic:
        ``"mean_z"`` (default, FIX-5) averages per-sample z-scores;
        ``"z_of_mean"`` restores the original statistic (numerically identical
        for affine routers — see FIX-5); ``"mean_z_se"`` additionally rescales
        by ``sqrt(n)`` so ``growth_threshold`` is read in true standard errors,
        which is the variant that actually changes growth decisions.
    """

    def __init__(
        self,
        expert_factories: List[ExpertFactory],
        router: Router,
        *,
        type_names: Optional[List[str]] = None,
        calibration_max_samples: int = 256,
        cumulative_cl: bool = False,
        cl_expert_factory: Optional[Callable[[str], "Tuple[Model, object]"]] = None,
        dynamic_growth: bool = False,
        growth_threshold: float = 0.0,
        dynamic_decision_subsample: int = 64,
        expert_assignment: str = "round_robin",
        assignment_val_fraction: float = 0.2,
        assignment_max_pseudo_anomalies: int = 256,
        assignment_seed: int = 0,
        # ── v1 correction flags ──────────────────────────────────────────
        score_space: str = "normalized",
        strict_oracle: bool = True,
        threshold_mode: str = "train_quantile",
        threshold_quantile: float = 0.95,
        retain_task_data: Optional[bool] = None,
        growth_statistic: str = "mean_z",
        # ── reliability probe (unused in this release) ───────────────────
        reliability_seed: int = 0,
        reliability_max_samples: int = 32,
    ) -> None:
        if not expert_factories:
            raise ValueError("expert_factories must contain at least one factory")
        self._expert_factories = list(expert_factories)
        self._router = router
        # Per-expert reliability estimates; always empty with the routers of this release.
        self._reliability_seed = int(reliability_seed)
        self._reliability_max_samples = int(reliability_max_samples)
        self._modality_reliability: Dict[int, Dict[str, Any]] = {}
        # Free-text labels for the JSON snapshot (defaults to generic names).
        self._type_names = list(type_names) if type_names is not None else [
            f"type_{i}" for i in range(len(expert_factories))
        ]
        if len(self._type_names) != len(expert_factories):
            raise ValueError(
                f"type_names has length {len(self._type_names)} but "
                f"expert_factories has length {len(expert_factories)}"
            )
        self._calibration_max_samples = int(calibration_max_samples)

        self._cumulative_cl = bool(cumulative_cl)
        self._dynamic_growth = bool(dynamic_growth)
        self._growth_threshold = float(growth_threshold)
        self._dynamic_decision_subsample = int(dynamic_decision_subsample)
        self._cl_expert_factory = cl_expert_factory

        # ── Per-type expert assignment (improvement #1) ──────────────────────
        # "round_robin": task i -> expert_factories[i % len(factories)] (default,
        #                reproduces the original heterogeneous behaviour).
        # "best":        for each task, train one candidate per factory on a
        #                fit-split of the task's normals, score a held-out
        #                val-split, and pick the type that best SEPARATES the
        #                task from previously-seen tasks (AUROC proxy); for the
        #                first task fall back to the tightest normal distribution
        #                (scale-invariant coefficient of variation). The winning
        #                type is then retrained on the FULL task data.
        assignment = str(expert_assignment).lower().strip()
        if assignment not in {"round_robin", "best"}:
            raise ValueError(
                f"expert_assignment must be 'round_robin' or 'best', got {expert_assignment!r}"
            )
        self._expert_assignment = assignment
        self._assignment_val_fraction = float(assignment_val_fraction)
        self._assignment_max_pseudo_anomalies = int(assignment_max_pseudo_anomalies)
        self._assignment_seed = int(assignment_seed)
        # Per-task assignment decisions (chosen type + candidate scores) for JSON.
        self._assignment_decisions: List[Dict[str, Any]] = []

        if self._cumulative_cl and self._dynamic_growth:
            raise ValueError(
                "cumulative_cl and dynamic_growth are mutually exclusive "
                "(both modes own task-history handling). Pick one."
            )
        if self._expert_assignment == "best" and (self._cumulative_cl or self._dynamic_growth):
            raise ValueError(
                "expert_assignment='best' is only supported in naive mode "
                "(cumulative_cl/dynamic_growth own their own per-expert training "
                "and candidate sweeping over CL histories is prohibitively costly)."
            )
        if (self._cumulative_cl or self._dynamic_growth) and self._cl_expert_factory is None:
            raise ValueError(
                "cumulative_cl=True or dynamic_growth=True requires "
                "cl_expert_factory to be provided"
            )

        # FIX-1 (score_space): the router selected on z-NORMALIZED per-expert
        # scores while the returned score was gathered from the RAW matrix, so
        # the output mostly encoded WHICH expert won (measured: 94.6 % of the
        # variance was between-expert) rather than how anomalous the sample was
        # -> the returned score is now gathered from the same space the router
        # compared in. See CORRECTIONS_v1.md
        space = str(score_space).lower().strip()
        if space not in _SCORE_SPACES:
            raise ValueError(
                f"score_space must be one of {sorted(_SCORE_SPACES)}, got {score_space!r}"
            )
        self._score_space = space

        # FIX-2 (strict_oracle): predict/score_data/score_maps never forwarded a
        # ground-truth expert index, so OracleRouter silently took its
        # "missing ground truth" branch and returned expert 0 for every sample
        # -> ground truth is now routed through, and a missing concept_id under
        # an OracleRouter is a loud error instead of a silent expert-0 run.
        # See CORRECTIONS_v1.md
        self._strict_oracle = bool(strict_oracle)

        # FIX-3 (train_quantile threshold): the decision threshold was
        # np.quantile(chosen_scores, 0.95) over the very batch being predicted,
        # a test-set statistic that also hard-codes a 5 % positive rate
        # -> each expert now records the q-quantile of its own TRAINING-normal
        # scores at calibration time and samples are thresholded with the
        # operating point of the expert that scored them. See CORRECTIONS_v1.md
        mode = str(threshold_mode).lower().strip()
        if mode not in _THRESHOLD_MODES:
            raise ValueError(
                f"threshold_mode must be one of {sorted(_THRESHOLD_MODES)}, "
                f"got {threshold_mode!r}"
            )
        self._threshold_mode = mode
        self._threshold_quantile = float(threshold_quantile)
        if not 0.0 < self._threshold_quantile < 1.0:
            raise ValueError(
                f"threshold_quantile must lie in (0, 1), got {threshold_quantile!r}"
            )
        # Per-expert operating points recorded on training normals, kept in both
        # spaces so the threshold always matches the active score_space.
        self._expert_threshold_raw: Dict[int, float] = {}
        self._expert_threshold_normalized: Dict[int, float] = {}

        # FIX-5 (growth_statistic): _choose_dynamic_action averaged the raw
        # scores of up to `dynamic_decision_subsample` samples and only then
        # applied the router's PER-SAMPLE (mu, sigma), so the decision statistic
        # and the threshold it is compared against lived on different scales
        # -> the statistic is now formed per sample and aggregated afterwards,
        # with an opt-in variant that puts it in true standard-error units.
        #
        # MEASURED CAVEAT, stated here because it changes what the correction
        # table can claim: the router's normalization is AFFINE, and for an
        # affine map mean_i((x_i - mu)/sigma) == (mean_i(x_i) - mu)/sigma
        # EXACTLY (verified to 3e-15 against MinAnomalyScoreRouter). So for the
        # MinAnomalyScore / MaxConfidence family "mean_z" and "z_of_mean" are
        # the same number and this flag alone cannot move any result. What is
        # genuinely wrong is the SCALE: the subsample mean has standard error
        # sigma/sqrt(n), so dividing it by the per-sample sigma yields a value
        # concentrated ~sqrt(n) = 8x (at n=64) more tightly than the per-sample
        # z-units in which the thresholds -0.5/0.0/+0.5/+1.0 were chosen. Those
        # thresholds therefore degenerate to sign(statistic) and show no
        # monotone structure (measured 1x15: 0.567/0.463/0.549/0.558 = noise).
        # "mean_z_se" multiplies by sqrt(n) to give the properly scaled z-score
        # of the mean (standard normal under the null), restoring the intended
        # "standard deviations from this expert's training mean" semantics.
        # See CORRECTIONS_v1.md
        statistic = str(growth_statistic).lower().strip()
        if statistic not in _GROWTH_STATISTICS:
            raise ValueError(
                f"growth_statistic must be one of {sorted(_GROWTH_STATISTICS)}, "
                f"got {growth_statistic!r}"
            )
        self._growth_statistic = statistic

        # FIX-4 (retain_task_data): _task_data_history was appended in EVERY
        # mode but is only read by cumulative_cl and by expert_assignment='best'
        # (and, since FIX-6, by dynamic_growth recalibration), leaving plain
        # naive mode with a dead unbounded raw-image buffer in a system
        # positioned as replay-free -> retention is now decided by the mode, or
        # forced explicitly. See CORRECTIONS_v1.md
        auto_retain = (
            self._cumulative_cl
            or self._dynamic_growth
            or self._expert_assignment == "best"
        )
        self._retain_task_data = (
            auto_retain if retain_task_data is None else bool(retain_task_data)
        )
        self._retain_task_data_auto = retain_task_data is None
        if self._cumulative_cl and not self._retain_task_data:
            raise ValueError(
                "retain_task_data=False is incompatible with cumulative_cl=True: "
                "the cumulative expert is trained by replaying _task_data_history, "
                "so disabling retention would silently train every expert on the "
                "current task only."
            )
        if self._expert_assignment == "best" and not self._retain_task_data:
            raise ValueError(
                "retain_task_data=False is incompatible with expert_assignment='best': "
                "past-task samples are used as pseudo-anomalies for type selection."
            )

        self._experts: List[Model] = []
        self._expert_type_for_task: List[str] = []
        self._concept_to_expert_idx: Dict[str, int] = {}
        self._pending_concept_name: Optional[str] = None
        # Cumulative CL needs the full task history to feed each new expert.
        self._task_data_history: List[np.ndarray] = []
        # Dynamic growth keeps the CL strategy beside each expert so we can
        # call strategy.learn(new_task_data) to update an existing expert.
        self._expert_strategies: List[Optional[object]] = []
        self._expert_task_concepts: List[List[str]] = []
        # FIX-6 (recalibration coverage): calibration data actually seen by each
        # expert, so an expert that comes to own several concepts can be
        # recalibrated over all of them instead of over the newest one alone.
        # Parallel to _experts; entries stay empty when retention is off.
        # See CORRECTIONS_v1.md
        self._expert_calibration_data: List[List[np.ndarray]] = []
        # Per-task dynamic decisions (build vs update) for the JSON snapshot.
        self._dynamic_decisions: List[Dict[str, Any]] = []

        # One-time warning latches (never warn per batch).
        self._warned_router_has_no_normalize = False
        self._warned_missing_threshold = False
        self._warned_unknown_concept = False
        # FIX-2b state: an OracleRouter has no unsupervised mode, so batches for
        # concepts that have no expert yet need a calibrated policy of their own.
        # This router is calibrated alongside the installed one and used only for
        # those batches; the counters make the substitution reportable instead of
        # invisible. See CORRECTIONS_v1.md
        self._oracle_fallback_router = MinAnomalyScoreRouter()
        self._oracle_fallback_concepts: set = set()
        self._oracle_fallback_batches = 0
        self._warned_unseen_concept = False

    # ── lifecycle hooks used by the strategy ──────────────────────────────
    def set_pending_concept_name(self, concept_name: str) -> None:
        """Called by the runner/callback before each :meth:`fit_new_expert`.

        Lets us record the GT concept→expert mapping without changing the
        scenario API.
        """
        self._pending_concept_name = concept_name

    def fit_new_expert(self, data: np.ndarray, concept_name: Optional[str] = None) -> None:
        """Dispatch to naive / cumulative_cl / dynamic_growth handler."""
        if concept_name is None:
            concept_name = self._pending_concept_name or f"task_{len(self._experts)}"
        self._pending_concept_name = None

        if self._dynamic_growth:
            self._fit_dynamic_growth(data, concept_name)
            return

        task_idx = len(self._experts)

        if self._cumulative_cl:
            # Append BEFORE building so the CL expert sees the current task too.
            # (Retention is mandatory in this mode — enforced in __init__.)
            self._remember_task_data(data)
            factory_idx = task_idx % len(self._expert_factories)
            type_name = self._type_names[factory_idx]
            logger.info(
                "MultiExpert[cumulative_cl]: fitting task %d (concept=%r) as expert type=%s "
                "on cumulative history (%d task(s))",
                task_idx, concept_name, type_name, len(self._task_data_history),
            )
            expert = self._fit_cumulative_cl_expert(type_name)
        elif self._expert_assignment == "best" and len(self._expert_factories) > 1:
            # Select the best-fitting type for this task using PAST tasks as
            # pseudo-anomalies (history at this point excludes the current task).
            expert, type_name, factory_idx, assign_meta = self._select_best_expert(
                data, task_idx, concept_name
            )
            self._assignment_decisions.append(assign_meta)
            self._remember_task_data(data)
        else:
            factory_idx = task_idx % len(self._expert_factories)
            type_name = self._type_names[factory_idx]
            logger.info(
                "MultiExpert: fitting task %d (concept=%r) as expert type=%s",
                task_idx, concept_name, type_name,
            )
            expert = self._expert_factories[factory_idx]()
            expert.fit(data)
            # FIX-4 (retain_task_data): unconditional append kept a raw-image
            # buffer alive in naive mode where nothing ever reads it -> the
            # append is now gated on the retention policy. See CORRECTIONS_v1.md
            self._remember_task_data(data)

        self._freeze_expert(expert)

        self._experts.append(expert)
        self._expert_strategies.append(None)  # not needed in naive/cumulative modes
        self._expert_task_concepts.append([concept_name])
        self._expert_calibration_data.append([])
        self._expert_type_for_task.append(type_name)
        self._concept_to_expert_idx[concept_name] = task_idx

        # Calibrate router on this expert's training-normal scores and record
        # its decision threshold (FIX-3).
        # In cumulative mode, calibration uses the current task's data
        # (consistent across modes — same notion of "this expert's normal").
        self._calibrate_expert(task_idx, data, type_name=type_name)

    def _fit_dynamic_growth(self, data: np.ndarray, concept_name: str) -> None:
        """Adaptive ensemble: decide build-vs-update from router confidence.

        Policy: score the new task's data with all existing experts, reduce
        each expert's per-sample normalized scores to a single statistic, and:
          * if the min statistic ≤ growth_threshold → UPDATE that expert
            (its CL strategy.learn(new_task_data) absorbs the new task);
          * else → BUILD a new expert (with the next round-robin type).

        Threshold semantics (z-score): 0.0 = "as normal as this expert's
        training mean"; negative = "more normal than mean"; positive = "less
        normal". Default 0.0 is conservative-toward-growth.
        """
        decision, target_idx, decision_meta = self._choose_dynamic_action(data)

        if decision == "update":
            assert target_idx is not None
            self._update_existing_expert(target_idx, data, concept_name)
        else:
            self._build_dynamic_expert(data, concept_name)

        decision_meta.update({
            "concept": concept_name,
            "decision": decision,
            "target_expert_idx": target_idx,
            "ensemble_size_after": len(self._experts),
        })
        self._dynamic_decisions.append(decision_meta)

    def _choose_dynamic_action(
        self, data: np.ndarray
    ) -> Tuple[str, Optional[int], Dict[str, Any]]:
        """Return (decision, target_expert_idx, meta) for the new task.

        FIX-5 (growth statistic): the original took the per-expert MEAN over a
        subsample of up to ``dynamic_decision_subsample`` samples and only then
        applied the router's PER-SAMPLE ``(mu, sigma)``. The mean of ``n``
        samples has standard error ``sigma / sqrt(n)``, so a value divided by
        ``sigma`` sits on a scale ``sqrt(n)`` (~8x at n=64) tighter than the
        per-sample z-units the growth thresholds were chosen in; the threshold
        therefore degenerated to ``sign(statistic)`` and showed no monotone
        structure across -0.5/0.0/+0.5/+1.0.

        Three statistics are available:

        * ``"z_of_mean"`` — the ORIGINAL: normalize an already-averaged value.
        * ``"mean_z"`` — the specified correction: normalize per sample, then
          average. NOTE, verified numerically: the router's normalization is
          affine, so this equals ``"z_of_mean"`` exactly for the
          MinAnomalyScore/MaxConfidence family. It is kept as the default
          because it is the correct *form* (and does differ for any future
          non-affine normalizer), but on its own it does not move results.
        * ``"mean_z_se"`` — the scale correction that actually bites: the same
          mean of per-sample z-scores multiplied by ``sqrt(n)``, i.e. the
          properly standardized z-score of the subsample mean, which is
          standard normal under the null and so restores the intended
          "standard deviations from this expert's training mean" reading of
          ``growth_threshold``.

        See CORRECTIONS_v1.md
        """
        if not self._experts:
            return "build", None, {"reason": "first_task"}

        sample = data[: min(self._dynamic_decision_subsample, len(data))]
        # (n_experts, n_sub) raw per-sample scores.
        per_expert_samples = np.stack(
            [self._score_safely(e, sample) for e in self._experts], axis=0
        ).astype(np.float64, copy=False)
        per_expert_mean = per_expert_samples.mean(axis=1)

        normalized_matrix = self._normalized_matrix(per_expert_samples)

        if self._growth_statistic == "z_of_mean":
            # ORIGINAL behaviour: normalize an already-averaged value.
            normalize_fn = getattr(self._router, "normalize_scores", None)
            if callable(normalize_fn):
                statistic = np.asarray(
                    normalize_fn(per_expert_mean[:, None]), dtype=np.float64
                )[:, 0]
            else:
                statistic = per_expert_mean.copy()
        else:
            # CORRECTED behaviour: normalize per sample, then aggregate.
            if normalized_matrix is None:
                statistic = per_expert_mean.copy()
            else:
                statistic = normalized_matrix.mean(axis=1)
            if self._growth_statistic == "mean_z_se":
                # Put the mean on its own sampling scale: se = sigma/sqrt(n).
                n_decision = max(1, int(per_expert_samples.shape[1]))
                statistic = statistic * np.sqrt(n_decision)

        argmin = int(np.argmin(statistic))
        min_normalized = float(statistic[argmin])

        meta: Dict[str, Any] = {
            "per_expert_mean_raw": per_expert_mean.tolist(),
            "per_expert_mean_normalized": statistic.tolist(),
            "argmin": argmin,
            "min_normalized": min_normalized,
            "threshold": self._growth_threshold,
            "growth_statistic": self._growth_statistic,
            "n_decision_samples": int(per_expert_samples.shape[1]),
        }

        if min_normalized <= self._growth_threshold:
            return "update", argmin, meta
        return "build", None, meta

    @staticmethod
    def _learn_with_identity(strategy: Any, data: np.ndarray, concept_name: Optional[str]) -> None:
        """Hand the task identity to the expert's own continual strategy.

        A continual method keyed on task identity - UCAD keys its prompt pool on
        ``concept_id``, ReplayCAD its per-concept artifacts - collapses to a
        single key when the identity is dropped. Calling ``learn(data=data)``
        alone therefore produced a silent degeneracy: the method ran, learned
        every task under ``concept_id=None``, and would have been reported under
        its own name while being nothing of the sort.

        Strategies written before this signature existed take ``learn(data)``
        only, so a ``TypeError`` mentioning the argument falls back once. The
        fallback is deliberately narrow: a ``TypeError`` raised *inside* learn is
        re-raised, because a blind retry would hide the real failure and run the
        task twice.
        """
        if concept_name is None:
            strategy.learn(data=data)
            return
        try:
            strategy.learn(data=data, concept_id=concept_name)
        except TypeError as exc:
            if "concept_id" not in str(exc):
                raise
            strategy.learn(data=data)

    def _build_dynamic_expert(self, data: np.ndarray, concept_name: str) -> None:
        """Add a brand-new CL-aware expert (keep its strategy for later updates)."""
        new_task_idx = len(self._experts)
        factory_idx = new_task_idx % len(self._expert_factories)
        type_name = self._type_names[factory_idx]

        logger.info(
            "MultiExpert[dynamic_growth]: BUILD expert %d (concept=%r, type=%s)",
            new_task_idx, concept_name, type_name,
        )

        model, strategy = self._cl_expert_factory(type_name)
        # Note: original line kept for reference --
        # strategy.learn(data=data)
        self._learn_with_identity(strategy, data, concept_name)
        self._freeze_expert(model)

        self._experts.append(model)
        self._expert_strategies.append(strategy)
        self._expert_task_concepts.append([concept_name])
        self._expert_calibration_data.append([])
        self._expert_type_for_task.append(type_name)
        self._concept_to_expert_idx[concept_name] = new_task_idx

        self._calibrate_expert(new_task_idx, data, type_name=type_name)

    def _update_existing_expert(
        self, target_idx: int, data: np.ndarray, concept_name: str
    ) -> None:
        """Update an existing expert with this task via its retained CL strategy."""
        if target_idx < 0 or target_idx >= len(self._experts):
            raise IndexError(f"Cannot update expert {target_idx}: only {len(self._experts)} present")
        strategy = self._expert_strategies[target_idx]
        if strategy is None:
            raise RuntimeError(
                f"Expert {target_idx} has no retained CL strategy — cannot update. "
                "(This expert was created outside dynamic_growth mode.)"
            )
        type_name = self._expert_type_for_task[target_idx]
        logger.info(
            "MultiExpert[dynamic_growth]: UPDATE expert %d (concept=%r, type=%s, "
            "tasks_already_seen=%d)",
            target_idx, concept_name, type_name, len(self._expert_task_concepts[target_idx]),
        )

        # Temporarily unfreeze torch params so Lightning-based experts can train again.
        self._unfreeze_expert(self._experts[target_idx])
        # Note: original line kept for reference --
        # strategy.learn(data=data)
        self._learn_with_identity(strategy, data, concept_name)
        self._freeze_expert(self._experts[target_idx])

        self._expert_task_concepts[target_idx].append(concept_name)
        self._concept_to_expert_idx[concept_name] = target_idx

        # FIX-6 (recalibration coverage): the router was re-calibrated on the
        # NEW task's data alone, so an expert that now owns two concepts carried
        # calibration (and, since FIX-3, an operating point) describing only the
        # newer one -> recalibration now spans the retained data of ALL concepts
        # the expert owns.
        #
        # Honest limitation: this is exact only while `retain_task_data` is on.
        # With retention disabled there is by construction no sample of the
        # earlier concepts left, so the recalibration falls back to the new task
        # alone — the ORIGINAL, biased behaviour — and says so in the log rather
        # than pretending the statistics cover both concepts.
        # See CORRECTIONS_v1.md
        history = list(self._expert_calibration_data[target_idx])
        if not history and len(self._expert_task_concepts[target_idx]) > 1:
            logger.warning(
                "MultiExpert[dynamic_growth]: expert %d now owns %d concepts (%s) but "
                "no earlier calibration data was retained (retain_task_data=False); "
                "recalibrating on the newest concept only — its (mean, std) and "
                "operating point describe %r alone, not the union.",
                target_idx,
                len(self._expert_task_concepts[target_idx]),
                ", ".join(self._expert_task_concepts[target_idx]),
                concept_name,
            )
        self._calibrate_expert(target_idx, data, type_name=type_name, history=history)

    def _fit_cumulative_cl_expert(self, type_name: str) -> Model:
        """Build a CL-aware expert and feed it the full task history."""
        model, strategy = self._cl_expert_factory(type_name)
        learn_fn = getattr(strategy, "learn", None)
        if not callable(learn_fn):
            raise AttributeError(
                f"CL strategy for type {type_name!r} ({type(strategy).__name__}) "
                "does not expose .learn(data)"
            )
        for past_task_data in self._task_data_history:
            learn_fn(data=past_task_data)
        return model

    # ── Per-type expert assignment (improvement #1) ───────────────────────
    def _select_best_expert(
        self, data: np.ndarray, task_idx: int, concept_name: str
    ) -> Tuple[Model, str, int, Dict[str, Any]]:
        """Pick the expert type that best fits this task, then retrain on full data.

        Procedure (naive mode only):
          1. Split the task's normals into fit / val (held-out, leak-free).
          2. Train one candidate per factory on the fit-split.
          3. Score the val-split with each candidate.
             * If previous tasks exist, use them as pseudo-anomalies and pick
               the type with the highest separability AUROC (val-normals=0,
               past-task samples=1). This directly rewards experts whose own
               task is distinguishable — exactly what the router needs.
             * Otherwise (first task) pick the tightest val-normal distribution
               (lowest coefficient of variation; scale-invariant across types).
          4. Retrain the winning type on the FULL task data and return it.

        Both criteria are scale-invariant, so comparison across heterogeneous
        model families (memory-bank vs flow vs reconstruction) is fair.
        """
        rng = np.random.default_rng(self._assignment_seed + task_idx)
        n = len(data)
        n_val = int(round(n * self._assignment_val_fraction)) if n > 1 else 0
        n_val = max(0, min(n_val, n - 1))  # always keep >=1 fit sample
        if n_val > 0:
            perm = rng.permutation(n)
            val_data = data[perm[:n_val]]
            fit_data = data[perm[n_val:]]
        else:
            val_data = data
            fit_data = data

        pseudo_anomalies = self._gather_pseudo_anomalies(rng)
        use_separability = pseudo_anomalies is not None and len(pseudo_anomalies) > 0
        criterion = "separability_auroc" if use_separability else "tightness"

        candidates: List[Dict[str, Any]] = []
        for fidx, factory in enumerate(self._expert_factories):
            type_name = self._type_names[fidx]
            try:
                cand = factory()
                cand.fit(fit_data)
                val_scores = self._score_safely(cand, val_data)
                if use_separability:
                    anom_scores = self._score_safely(cand, pseudo_anomalies)
                    score = self._separability_auroc(val_scores, anom_scores)
                else:
                    score = self._tightness_score(val_scores)
                ok = True
            except Exception:
                logger.exception(
                    "MultiExpert[assignment]: candidate type=%s failed on task %d; "
                    "excluding it from selection.",
                    type_name, task_idx,
                )
                score, ok = float("-inf"), False
            candidates.append({"type": type_name, "factory_idx": fidx, "score": score, "ok": ok})

        best = max(candidates, key=lambda c: c["score"])
        best_idx = int(best["factory_idx"])
        type_name = self._type_names[best_idx]

        logger.info(
            "MultiExpert[assignment]: task %d (concept=%r) -> type=%s "
            "(criterion=%s, score=%.4f); candidates: %s",
            task_idx, concept_name, type_name, criterion, float(best["score"]),
            ", ".join(f"{c['type']}={c['score']:.3f}" for c in candidates),
        )

        # Retrain the winner on the full task data for the actual frozen expert.
        expert = self._expert_factories[best_idx]()
        expert.fit(data)

        meta: Dict[str, Any] = {
            "task_idx": task_idx,
            "concept": concept_name,
            "criterion": criterion,
            "chosen_type": type_name,
            "chosen_factory_idx": best_idx,
            "n_fit": int(len(fit_data)),
            "n_val": int(len(val_data)),
            "n_pseudo_anomalies": int(len(pseudo_anomalies)) if use_separability else 0,
            "candidate_scores": {c["type"]: float(c["score"]) for c in candidates},
        }
        return expert, type_name, best_idx, meta

    def _gather_pseudo_anomalies(self, rng: np.random.Generator) -> Optional[np.ndarray]:
        """Pool samples from previously-seen tasks as out-of-distribution proxies.

        Returns ``None`` for the first task (no history yet). Subsamples to
        ``assignment_max_pseudo_anomalies`` for efficiency.
        """
        if not self._task_data_history:
            return None
        pool = np.concatenate(list(self._task_data_history), axis=0)
        cap = self._assignment_max_pseudo_anomalies
        if cap > 0 and len(pool) > cap:
            idx = rng.choice(len(pool), size=cap, replace=False)
            pool = pool[idx]
        return pool

    @staticmethod
    def _separability_auroc(normal_scores: np.ndarray, anomaly_scores: np.ndarray) -> float:
        """AUROC separating pseudo-anomalies (label 1) from own val-normals (0).

        Higher anomaly score is treated as more anomalous (the AD convention).
        Rank-based, hence invariant to per-type score scale. Returns 0.5 on
        degenerate input.
        """
        from sklearn.metrics import roc_auc_score

        normal = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
        anom = np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
        if normal.size == 0 or anom.size == 0:
            return 0.5
        y_true = np.concatenate([np.zeros(normal.size), np.ones(anom.size)])
        y_score = np.concatenate([normal, anom])
        if not np.isfinite(y_score).all() or len(np.unique(y_true)) < 2:
            return 0.5
        try:
            return float(roc_auc_score(y_true=y_true, y_score=y_score))
        except Exception:
            return 0.5

    @staticmethod
    def _tightness_score(normal_scores: np.ndarray) -> float:
        """Scale-invariant tightness of a normal score distribution.

        Returns negative coefficient of variation (std / |mean|) so that a
        higher value means a tighter, more consistent in-distribution model.
        """
        s = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
        if s.size == 0:
            return float("-inf")
        mean = float(np.mean(s))
        std = float(np.std(s))
        cv = std / (abs(mean) + 1e-8)
        return -cv

    # ── Model API ─────────────────────────────────────────────────────────
    def fit(self, data: np.ndarray) -> None:
        """Default fit path delegates to :meth:`fit_new_expert`.

        The strategy normally calls :meth:`fit_new_expert` directly so it
        can pass ``concept_name``; this fallback is kept so the ensemble
        is a drop-in :class:`Model`.
        """
        self.fit_new_expert(data)

    def predict(
        self, data: np.ndarray, concept_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Standard predict: router selects per sample, returns (y_pred, scores).

        ``concept_id`` (FIX-2) is the ground-truth concept of this batch. When
        supplied it is resolved to an expert index and forwarded to the router,
        which is what makes :class:`OracleRouter` actually behave as an oracle.
        Unsupervised routers ignore it.
        """
        if not self._experts:
            raise RuntimeError("HeterogeneousExpertEnsemble.predict called before any fit_new_expert")

        # FIX-2 (oracle routing): predict() called router.select() with no
        # gt_expert_idx, so OracleRouter fell back to expert 0 for every sample
        # (proven: all 81 oracle runs used only expert 0, routing accuracy 1/15)
        # -> ground truth is resolved here and, for an OracleRouter with a known
        # concept, the dedicated oracle path is taken. See CORRECTIONS_v1.md
        is_oracle, gt_expert_idx = self._resolve_routing(concept_id, caller="predict")
        if is_oracle and gt_expert_idx is not None:
            return self.predict_with_oracle(
                data, str(concept_id), ensemble_calibrated=True
            )

        per_expert_raw = self._score_all_experts(data)
        chosen = self._routing_router(gt_expert_idx).select(per_expert_raw, gt_expert_idx=gt_expert_idx)

        # FIX-1 (raw-vs-normalized gather): the score was gathered from
        # per_expert_raw while the router compared normalized scores -> gather
        # from the matrix the comparison actually happened in.
        # See CORRECTIONS_v1.md
        gather_matrix, space = self._gather_matrix(per_expert_raw)
        chosen_scores = self._gather_per_sample(gather_matrix, chosen)

        # FIX-3 (train-set threshold): np.quantile(chosen_scores, 0.95) over the
        # predicted batch is a test-set statistic that also pins the positive
        # rate at 5 % -> threshold per sample with the scoring expert's stored
        # training operating point. See CORRECTIONS_v1.md
        thresholds = self._thresholds_for(chosen, chosen_scores, space)
        y_pred = (chosen_scores > thresholds).astype(int)
        return y_pred, chosen_scores

    def predict_with_oracle(
        self,
        data: np.ndarray,
        gt_concept_name: str,
        *,
        ensemble_calibrated: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict using OracleRouter behaviour regardless of installed router.

        Bypasses self._router and uses the GT mapping directly so the
        oracle measurement is always available even when the production
        router is unsupervised.

        ``ensemble_calibrated=False`` (default) preserves the original
        behaviour exactly: the chosen expert's own ``predict`` is returned
        untouched. ``ensemble_calibrated=True`` — used by :meth:`predict` —
        additionally maps the score into the active ``score_space`` and applies
        the ensemble's threshold policy, so the oracle path and the routed path
        report scores and decisions on the same footing.
        """
        if gt_concept_name not in self._concept_to_expert_idx:
            raise KeyError(
                f"Oracle predict for concept {gt_concept_name!r} but no expert "
                "was trained on it (concept not in concept_to_expert_idx)."
            )
        expert_idx = self._concept_to_expert_idx[gt_concept_name]
        expert = self._experts[expert_idx]
        y_pred, scores = expert.predict(data)
        if not ensemble_calibrated:
            return y_pred, scores

        raw_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        chosen = np.full(raw_scores.shape[0], expert_idx, dtype=np.int64)
        space = "raw"
        chosen_scores = raw_scores
        if self._score_space == "normalized":
            normalized = self._normalize_single_expert(expert_idx, raw_scores)
            if normalized is not None:
                chosen_scores, space = normalized, "normalized"
        thresholds = self._thresholds_for(chosen, chosen_scores, space)
        return (chosen_scores > thresholds).astype(int), chosen_scores

    def score_data(self, data: np.ndarray, concept_id: Optional[str] = None) -> np.ndarray:
        """Return chosen-expert anomaly scores for routing-aware pipelines."""
        if not self._experts:
            return np.asarray([], dtype=np.float32)

        # FIX-2 (oracle routing): score_data() dropped the ground truth too.
        # See CORRECTIONS_v1.md
        _, gt_expert_idx = self._resolve_routing(concept_id, caller="score_data")
        per_expert_raw = self._score_all_experts(data)
        chosen = self._routing_router(gt_expert_idx).select(per_expert_raw, gt_expert_idx=gt_expert_idx)

        # FIX-1 (raw-vs-normalized gather): same defect as in predict() — the
        # returned score came from the raw matrix while selection used the
        # normalized one. See CORRECTIONS_v1.md
        gather_matrix, _space = self._gather_matrix(per_expert_raw)
        return self._gather_per_sample(gather_matrix, chosen)

    def score_maps(
        self,
        data: np.ndarray,
        resize_to_input: bool = True,
        concept_id: Optional[str] = None,
    ) -> np.ndarray:
        """Pixel-level maps from the router-selected expert per sample.

        Routes on image-level scores, then asks each chosen expert for the
        pixel map of its assigned samples. Output shape mirrors the score
        maps returned by each underlying model (``(N, H, W)``).

        FIX-1 note: only the ROUTING decision is affected here. The map values
        are produced by the expert itself and live in pixel space, so they are
        deliberately NOT passed through the router's image-level (mean, std) —
        that calibration describes image scores and has no meaning per pixel.
        See CORRECTIONS_v1.md
        """
        if not self._experts:
            return np.asarray([], dtype=np.float32)

        # FIX-2 (oracle routing): score_maps() dropped the ground truth too, so
        # every pixel map came from expert 0 under an OracleRouter.
        # See CORRECTIONS_v1.md
        _, gt_expert_idx = self._resolve_routing(concept_id, caller="score_maps")
        per_expert_scores = self._score_all_experts(data)
        router = self._routing_router(gt_expert_idx)
        # Note: original line kept for reference --
        # chosen = self._routing_router(gt_expert_idx).select(per_expert_scores, gt_expert_idx=gt_expert_idx)
        select_pixel = getattr(router, "select_pixel", None)
        if callable(select_pixel):
            chosen = select_pixel(per_expert_scores, gt_expert_idx=gt_expert_idx)
        else:
            chosen = router.select(per_expert_scores, gt_expert_idx=gt_expert_idx)
        return self._gather_maps_per_sample(data, chosen, resize_to_input=resize_to_input)

    def name(self) -> str:
        return "HeterogeneousExpertEnsemble"

    def additional_info(self) -> Dict[str, Any]:
        if self._dynamic_growth:
            mode = "dynamic_growth"
        elif self._cumulative_cl:
            mode = "cumulative_cl"
        else:
            mode = "naive"
        info: Dict[str, Any] = {
            "n_experts": len(self._experts),
            "router": {"name": self._router.name(), **self._router.additional_info()},
            "expert_types_by_task": list(self._expert_type_for_task),
            "concept_to_expert_idx": dict(self._concept_to_expert_idx),
            "expert_type_pool": list(self._type_names),
            "training_mode": mode,
            "tasks_in_history": len(self._task_data_history),
            "expert_assignment": self._expert_assignment,
            # FIX-2b: batches an OracleRouter could not route because their
            # concept had no expert yet, and which were therefore scored by the
            # unsupervised fallback router. A task-identity arm that silently
            # mixed in another policy would misreport what it measured, so the
            # substitution is recorded in the archive. `batches` counts calls,
            # not samples. See CORRECTIONS_v1.md
            "oracle_fallback": {
                "batches": self._oracle_fallback_batches,
                "concepts": sorted(self._oracle_fallback_concepts),
            },
            # v1 correction switches — recorded so a result archive states which
            # side of the before/after table it belongs to.
            "corrections_v1": {
                "score_space": self._score_space,
                "strict_oracle": self._strict_oracle,
                "threshold_mode": self._threshold_mode,
                "threshold_quantile": self._threshold_quantile,
                "retain_task_data": self._retain_task_data,
                "retain_task_data_auto": self._retain_task_data_auto,
                "growth_statistic": self._growth_statistic,
                "expert_thresholds_raw": {
                    str(k): v for k, v in sorted(self._expert_threshold_raw.items())
                },
                "expert_thresholds_normalized": {
                    str(k): v for k, v in sorted(self._expert_threshold_normalized.items())
                },
            },
        }
        if self._modality_reliability:
            info["modality_reliability"] = {
                str(k): v for k, v in sorted(self._modality_reliability.items())
            }
        if self._expert_assignment == "best":
            info["assignment_val_fraction"] = self._assignment_val_fraction
            info["assignment_decisions"] = list(self._assignment_decisions)
        if self._dynamic_growth:
            info["growth_threshold"] = self._growth_threshold
            info["expert_task_concepts"] = [list(c) for c in self._expert_task_concepts]
            info["dynamic_decisions"] = list(self._dynamic_decisions)
        return info

    # ── helpers used by pixel callbacks / routing-accuracy callback ───────
    @property
    def experts(self) -> List[Model]:
        return list(self._experts)

    @property
    def router(self) -> Router:
        return self._router

    @property
    def concept_to_expert_idx(self) -> Dict[str, int]:
        return dict(self._concept_to_expert_idx)

    def expert_type_for_task(self, task_idx: int) -> str:
        return self._expert_type_for_task[task_idx]

    def per_expert_scores(self, data: np.ndarray) -> np.ndarray:
        """Public accessor used by RoutingAccuracyCallback."""
        return self._score_all_experts(data)

    def expert_threshold(self, expert_idx: int, space: Optional[str] = None) -> Optional[float]:
        """Training-normal operating point of an expert (FIX-3), or ``None``.

        ``space`` defaults to the ensemble's active ``score_space``.
        """
        table = (
            self._expert_threshold_normalized
            if (space or self._score_space) == "normalized"
            else self._expert_threshold_raw
        )
        return table.get(int(expert_idx))

    # ── internals ─────────────────────────────────────────────────────────
    def _remember_task_data(self, data: np.ndarray) -> None:
        """FIX-4 (retain_task_data): gate the raw-image buffer on the policy.

        The original appended unconditionally, so naive mode — the replay-free
        configuration — carried an unbounded buffer of raw training images that
        nothing ever read. See CORRECTIONS_v1.md
        """
        if self._retain_task_data:
            self._task_data_history.append(data)


    def _routing_router(self, gt_expert_idx: Optional[int]) -> Router:
        """Router to use for this batch (FIX-2b).

        The installed router, except when an :class:`OracleRouter` is installed
        and this batch has no ground-truth expert because its concept has not
        been learned yet. ``OracleRouter`` has no unsupervised mode -- it would
        return expert 0 -- so those batches go to the fallback router, which is
        calibrated in step with the installed one. See CORRECTIONS_v1.md
        """
        if gt_expert_idx is None and isinstance(self._router, OracleRouter):
            return self._oracle_fallback_router
        return self._router

    def _resolve_routing(
        self, concept_id: Optional[str], *, caller: str
    ) -> Tuple[bool, Optional[int]]:
        """Resolve ``concept_id`` to a ground-truth expert index (FIX-2).

        Returns ``(router_is_oracle, gt_expert_idx)``. Raises when an
        :class:`OracleRouter` is installed, ``strict_oracle`` is on, and no
        usable ground truth reached inference — silence in exactly this spot is
        what produced 81 invalid oracle runs. See CORRECTIONS_v1.md
        """
        is_oracle = isinstance(self._router, OracleRouter)
        gt_expert_idx: Optional[int] = None

        if concept_id is not None:
            gt_expert_idx = self._concept_to_expert_idx.get(str(concept_id))
            if gt_expert_idx is None:
                if is_oracle:
                    # FIX-2b (unseen-concept-is-not-an-error): raising here was
                    # wrong. In a continual scenario every training step is
                    # evaluated against ALL test concepts, so concepts that have
                    # no expert yet are not a wiring bug -- they are the entire
                    # upper triangle of the metric matrix, and refusing to score
                    # them makes an oracle run impossible to complete. The two
                    # cases must be told apart: "no concept_id at all" is the
                    # original defect and still raises below; "concept_id given
                    # but not yet learned" is expected, so it falls back to
                    # unsupervised routing and is COUNTED, because a
                    # task-identity arm that silently mixes in another policy
                    # would misreport what it measured.
                    # See CORRECTIONS_v1.md
                    self._oracle_fallback_concepts.add(str(concept_id))
                    self._oracle_fallback_batches += 1
                    if not self._warned_unseen_concept:
                        logger.warning(
                            "%s: concept_id=%r has no trained expert yet "
                            "(known: %s); routing this batch with the "
                            "unsupervised fallback router. Such cells are "
                            "task-identity routing ONLY where an expert exists "
                            "-- see additional_info()['oracle_fallback'].",
                            caller, concept_id, sorted(self._concept_to_expert_idx),
                        )
                        self._warned_unseen_concept = True
                    return False, None
                if not self._warned_unknown_concept:
                    logger.warning(
                        "%s: concept_id=%r is not in concept_to_expert_idx; "
                        "continuing with unsupervised routing.",
                        caller, concept_id,
                    )
                    self._warned_unknown_concept = True

        if is_oracle and gt_expert_idx is None:
            if self._strict_oracle:
                raise RuntimeError(
                    f"{caller}: an OracleRouter is installed but no concept_id "
                    "reached inference, so the router would silently route every "
                    "sample to expert 0 (this invalidated 81 previous oracle runs). "
                    "Pass concept_id=<ground-truth concept>, or construct the "
                    "ensemble with strict_oracle=False to restore the old lenient "
                    "behaviour."
                )
            logger.warning(
                "%s: OracleRouter without concept_id and strict_oracle=False — "
                "falling back to the original expert-0 behaviour. Results from "
                "this configuration are NOT oracle results.",
                caller,
            )
        return is_oracle, gt_expert_idx

    def _normalized_matrix(self, per_expert_raw: np.ndarray) -> Optional[np.ndarray]:
        """Per-expert normalized scores, or ``None`` if the router cannot supply them.

        FIX-1 support: routers exposing ``normalize_scores`` (the
        MinAnomalyScore family) define the space selection happens in.
        :class:`OracleRouter` does not normalize at all, so callers fall back to
        raw — announced once through the module logger, never silently.
        See CORRECTIONS_v1.md
        """
        normalize_fn = getattr(self._router, "normalize_scores", None)
        if callable(normalize_fn):
            return np.asarray(normalize_fn(per_expert_raw), dtype=np.float64)
        if not self._warned_router_has_no_normalize:
            logger.warning(
                "Router %s does not expose normalize_scores(); score_space=%r cannot "
                "be honoured and RAW per-expert scores are returned instead. For a "
                "single-expert-per-batch router (e.g. OracleRouter) this is harmless, "
                "since no cross-expert comparison happens.",
                self._router.name(), self._score_space,
            )
            self._warned_router_has_no_normalize = True
        return None

    def _gather_matrix(self, per_expert_raw: np.ndarray) -> Tuple[np.ndarray, str]:
        """Return (matrix to gather the returned score from, its space name)."""
        if self._score_space == "raw":
            return per_expert_raw, "raw"
        normalized = self._normalized_matrix(per_expert_raw)
        if normalized is None:
            return per_expert_raw, "raw"
        return normalized, "normalized"

    def _normalize_single_expert(
        self, expert_idx: int, raw_scores: np.ndarray
    ) -> Optional[np.ndarray]:
        """Normalize one expert's score vector with its own router calibration.

        ``Router.normalize_scores`` is row-indexed by expert, so the vector is
        placed at its own row of a zero-padded matrix and read back out.
        Returns ``None`` when the router cannot normalize.
        """
        raw = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        if raw.size == 0:
            return raw
        matrix = np.zeros((int(expert_idx) + 1, raw.size), dtype=np.float64)
        matrix[int(expert_idx)] = raw
        normalized = self._normalized_matrix(matrix)
        if normalized is None:
            return None
        return normalized[int(expert_idx)]

    def _probe_modality_reliability(
        self,
        expert_idx: int,
        data: np.ndarray,
        *,
        type_name: str = "?",
    ) -> None:
        """No-op: the routers of this release use no reliability estimates."""
        return

    def _calibrate_expert(
        self,
        expert_idx: int,
        data: np.ndarray,
        *,
        type_name: str = "?",
        history: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Calibrate the router for one expert and record its operating point.

        ``history`` (FIX-6) carries calibration data from concepts this expert
        already owned; it is concatenated with the new task's data so the
        resulting statistics describe everything the expert is responsible for.
        See CORRECTIONS_v1.md
        """
        pieces = [d for d in (history or []) if d is not None and len(d) > 0]
        if data is not None and len(data) > 0:
            pieces.append(data)

        if not pieces:
            combined = data
        elif len(pieces) == 1:
            combined = pieces[0]
        else:
            try:
                combined = np.concatenate(pieces, axis=0)
            except ValueError:
                logger.exception(
                    "MultiExpert: could not concatenate calibration history for expert "
                    "%d (type=%s); calibrating on the newest task only.",
                    expert_idx, type_name,
                )
                combined = data

        calib_data = self._subsample_for_calibration(combined)
        try:
            normal_scores = self._score_safely(self._experts[expert_idx], calib_data)
            self._router.calibrate(expert_idx, normal_scores)
            # FIX-2b: keep the unsupervised fallback router calibrated in step,
            # so batches for not-yet-learned concepts are routed by a properly
            # calibrated policy rather than collapsing to expert 0.
            self._oracle_fallback_router.calibrate(expert_idx, normal_scores)
            # Note: same place, same data - estimate how well this expert
            # LOCALISES, which calibration says nothing about.
            self._probe_modality_reliability(expert_idx, calib_data, type_name=type_name)
        except Exception:
            logger.exception(
                "MultiExpert: router calibration failed for expert %d (type=%s); "
                "router will use uncalibrated scores for this expert.",
                expert_idx,
                type_name,
            )
            return

        # FIX-3 (train-set threshold): record the operating point on the very
        # same TRAINING normals, in both spaces, so predict() never has to look
        # at the test batch to decide a threshold. See CORRECTIONS_v1.md
        self._store_operating_point(expert_idx, normal_scores)

        # FIX-6 (recalibration coverage): keep this expert's calibration sample
        # so a later update can recalibrate across all concepts it owns. Stored
        # only when retention is allowed — this is a subsample capped at
        # `calibration_max_samples`, not the full task. See CORRECTIONS_v1.md
        if self._retain_task_data and calib_data is not None and len(calib_data) > 0:
            self._expert_calibration_data[expert_idx] = [np.asarray(calib_data)]

    def _store_operating_point(self, expert_idx: int, normal_scores: np.ndarray) -> None:
        """Store the q-quantile of an expert's training-normal scores (FIX-3)."""
        scores = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
        scores = scores[np.isfinite(scores)]
        if scores.size == 0:
            logger.warning(
                "MultiExpert: no finite training-normal scores for expert %d; "
                "no operating point stored (predict will fall back to a batch "
                "quantile for samples routed here).",
                expert_idx,
            )
            return
        self._expert_threshold_raw[int(expert_idx)] = float(
            np.quantile(scores, self._threshold_quantile)
        )
        normalized = self._normalize_single_expert(int(expert_idx), scores)
        if normalized is not None:
            self._expert_threshold_normalized[int(expert_idx)] = float(
                np.quantile(normalized, self._threshold_quantile)
            )

    def _thresholds_for(
        self, chosen: np.ndarray, chosen_scores: np.ndarray, space: str
    ) -> np.ndarray:
        """Per-sample decision thresholds (FIX-3).

        ``threshold_mode='test_quantile'`` restores the ORIGINAL behaviour: one
        quantile of the batch being predicted. ``'train_quantile'`` looks up the
        operating point of the expert that produced each sample's score, taken
        from that expert's training normals in the same space the score lives in.
        Experts with no stored operating point (calibration failed, or the
        router cannot normalize) fall back to the batch quantile and are
        reported once through the logger. See CORRECTIONS_v1.md
        """
        scores = np.asarray(chosen_scores, dtype=np.float64).reshape(-1)
        batch_threshold = (
            float(np.quantile(scores, self._threshold_quantile)) if scores.size > 0 else 0.0
        )
        if self._threshold_mode == "test_quantile" or scores.size == 0:
            return np.full(scores.shape, batch_threshold, dtype=np.float64)

        table = (
            self._expert_threshold_normalized
            if space == "normalized"
            else self._expert_threshold_raw
        )
        idx = np.asarray(chosen, dtype=np.int64).reshape(-1)
        thresholds = np.empty(scores.shape, dtype=np.float64)
        missing: List[int] = []
        for i, expert_idx in enumerate(idx):
            stored = table.get(int(expert_idx))
            if stored is None:
                thresholds[i] = batch_threshold
                missing.append(int(expert_idx))
            else:
                thresholds[i] = stored
        if missing and not self._warned_missing_threshold:
            logger.warning(
                "MultiExpert: no stored %s operating point for expert(s) %s; "
                "those samples fall back to the batch quantile (%.6g). This is the "
                "original test-set-statistic behaviour and is reported so it is not "
                "mistaken for a train-set threshold.",
                space, sorted(set(missing)), batch_threshold,
            )
            self._warned_missing_threshold = True
        return thresholds

    def _score_all_experts(self, data: np.ndarray) -> np.ndarray:
        rows = [self._score_safely(expert, data) for expert in self._experts]
        return np.stack(rows, axis=0)

    @staticmethod
    def _score_safely(expert: Model, data: np.ndarray) -> np.ndarray:
        score_fn = getattr(expert, "score_data", None)
        if callable(score_fn):
            return np.asarray(score_fn(data), dtype=np.float64)
        # Fallback via predict()
        _, scores = expert.predict(data)
        return np.asarray(scores, dtype=np.float64)

    @staticmethod
    def _gather_per_sample(per_expert: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        n_samples = per_expert.shape[1]
        idx_arr = np.asarray(chosen, dtype=np.int64).reshape(-1)
        if idx_arr.shape[0] != n_samples:
            raise ValueError(
                f"chosen length {idx_arr.shape[0]} != n_samples {n_samples}"
            )
        return per_expert[idx_arr, np.arange(n_samples)]

    def _gather_maps_per_sample(
        self,
        data: np.ndarray,
        chosen: np.ndarray,
        *,
        resize_to_input: bool,
    ) -> np.ndarray:
        """For each sample, ask its chosen expert for the pixel map.

        Groups samples by chosen expert and dispatches in batches so each
        expert is invoked at most once.
        """
        chosen = np.asarray(chosen, dtype=np.int64).reshape(-1)
        unique_experts = np.unique(chosen)
        outputs: Dict[int, np.ndarray] = {}
        for ei in unique_experts:
            mask = chosen == ei
            expert_data = data[mask]
            if len(expert_data) == 0:
                continue
            score_maps_fn = getattr(self._experts[int(ei)], "score_maps", None)
            if not callable(score_maps_fn):
                raise AttributeError(
                    f"Expert {ei} ({type(self._experts[int(ei)]).__name__}) does "
                    "not expose score_maps(); pixel-level eval unavailable for this "
                    "expert type."
                )
            outputs[int(ei)] = np.asarray(
                score_maps_fn(expert_data, resize_to_input=resize_to_input)
            )

        # Reassemble in original sample order.
        first = next(iter(outputs.values()))
        out_shape = (chosen.shape[0],) + first.shape[1:]
        result = np.empty(out_shape, dtype=first.dtype)
        cursors = {ei: 0 for ei in outputs}
        for i, ei in enumerate(chosen):
            ei = int(ei)
            result[i] = outputs[ei][cursors[ei]]
            cursors[ei] += 1
        return result

    @staticmethod
    def _freeze_expert(expert: Model) -> None:
        """Best-effort freeze for torch-based experts; no-op otherwise."""
        try:
            import torch.nn as nn  # type: ignore

            for attr_name in ("module", "model", "net", "teacher", "student", "encoder", "decoder"):
                obj = getattr(expert, attr_name, None)
                if isinstance(obj, nn.Module):
                    obj.eval()
                    for p in obj.parameters():
                        p.requires_grad_(False)
        except Exception:
            # If torch isn't available or the model isn't torch-based,
            # nothing to do — memory-bank models are inherently frozen.
            pass

    @staticmethod
    def _unfreeze_expert(expert: Model) -> None:
        """Inverse of _freeze_expert — used before strategy.learn() in dynamic mode."""
        try:
            import torch.nn as nn  # type: ignore

            for attr_name in ("module", "model", "net", "teacher", "student", "encoder", "decoder"):
                obj = getattr(expert, attr_name, None)
                if isinstance(obj, nn.Module):
                    obj.train()
                    for p in obj.parameters():
                        p.requires_grad_(True)
        except Exception:
            pass

    def _subsample_for_calibration(self, data: np.ndarray) -> np.ndarray:
        if data is None or len(data) == 0:
            return np.empty((0,) + (data.shape[1:] if data is not None and data.ndim > 1 else ()))
        if len(data) <= self._calibration_max_samples:
            return data
        idx = np.random.default_rng(seed=0).choice(
            len(data), size=self._calibration_max_samples, replace=False
        )
        return data[idx]


__all__ = ["HeterogeneousExpertEnsemble", "ExpertFactory"]
