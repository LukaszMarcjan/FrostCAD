"""Track per-sample routing decisions of a HeterogeneousExpertEnsemble.

Corrected (v1) copy of ``routing_accuracy_callback.py``. See
``CORRECTIONS_v1.md`` for the full defect list; this module carries
**FIX-9 (D9: routing archive discards labels)**.

For each evaluated concept, computes:

* the fraction of samples that the production router sent to the
  *correct* expert (i.e. the one trained on this concept), called
  ``routing_accuracy``;
* the same accuracy **split by ground-truth sample label** (normal vs
  anomalous), which is what makes the paper's central claim — "the gate
  defects on anomalies" — testable from the JSON snapshot alone;
* a per-concept distribution over chosen experts (``routing_distribution``),
  also available split by label (``chosen_counts_by_label``);
* a full confusion matrix
  ``routing_confusion[true_expert_idx][chosen_expert_idx]``, plus one
  confusion matrix per label;
* the **oracle ceiling** — what the chosen-expert score would have been
  had the router picked the GT expert (just for diagnostic logging via
  the routing distribution; the ensemble's
  :meth:`predict_with_oracle` is the canonical oracle path).

Without this callback you cannot disentangle "the experts are good" from
"the router is good" in the multi-expert experiments, which is the
single most common reviewer complaint.

This callback is **only** useful when the underlying strategy wraps a
:class:`HeterogeneousExpertEnsemble`; for other strategies it remains
silent and emits an empty payload.

Scope note
----------
This module measures the *production* routing path, and must keep
mirroring it so that the archive and the deployed ensemble never silently
disagree. An earlier draft read that principle as "never pass
``gt_expert_idx``" — which was right only while the ensemble itself did
not pass one. Once FIX-2 made the ensemble resolve ground truth and hand
it to the router, mirroring requires doing the same here: otherwise this
callback would keep recording expert-0 routing for an oracle run that the
ensemble had in fact routed by task identity, reproducing D2 inside the
very measurement meant to expose it. Hence **FIX-14**, which forwards the
ground-truth expert this callback already resolves. Unsupervised routers
ignore the argument, so the mirrored path is unchanged for them.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from fepools.callbacks.callback import Callback
from fepools.data.concept import Concept
from fepools.output.output_writer import InfoProvider

logger = logging.getLogger(__name__)


# FIX-9 (routing-label-archive): the archive dropped y_true entirely, so no
# analysis could ask whether routing behaves differently on normal vs
# anomalous samples -> labels are now persisted and summarised, and these
# alias sets let string-valued labels ("good"/"defect") be bucketed into the
# normal/anomalous split alongside the usual 0/1. See CORRECTIONS_v1.md
_NORMAL_LABEL_ALIASES = frozenset({"0", "normal", "good", "ok", "nominal", "false"})
_ANOMALOUS_LABEL_ALIASES = frozenset({"1", "anomaly", "anomalous", "defect", "bad", "true"})


class RoutingAccuracyCallback(Callback, InfoProvider):
    """Per-concept routing accuracy + confusion matrix for the ensemble.

    Set ``log_per_sample=True`` and pass ``per_sample_output_path`` to also
    persist a ``.npz`` archive containing, for every (train_step,
    eval_concept) pair:

    * ``<train_key>/<concept>/chosen``           — int (N,) chosen expert per sample
    * ``<train_key>/<concept>/raw_scores``       — float (K, N) per-expert raw scores
    * ``<train_key>/<concept>/normalized_scores``— float (K, N) post-calibration
    * ``<train_key>/<concept>/true_expert``      — int scalar, -1 when unknown
    * ``<train_key>/<concept>/y_true``           — (N,) ground-truth sample labels,
      **present only when the evaluated concept carried labels** (FIX-9)

    plus top-level metadata arrays ``train_order`` and ``test_order``.

    Parameters
    ----------
    persist_labels:
        FIX-9 switch. ``True`` (default, corrected behaviour) stores the
        per-sample ``y_true`` array in the ``.npz`` and adds the by-label
        routing-accuracy breakdown to the JSON snapshot. ``False``
        restores the exact pre-correction output (schema version 1, no
        label-derived fields anywhere) so a before/after table can be
        produced from the same code path.
    """

    def __init__(
        self,
        strategy: Any,
        *,
        first_seen_step: Optional[Mapping[str, int]] = None,
        log_per_sample: bool = False,
        per_sample_output_path: Optional[Path] = None,
        persist_labels: bool = True,
    ) -> None:
        """Parameters
        ----------
        strategy:
            The strategy whose ``_model`` is the
            :class:`HeterogeneousExpertEnsemble`.
        first_seen_step:
            Optional map ``concept_name -> training_step_idx``. When the
            scenario uses a step schedule that groups multiple concepts
            into one training step, the "GT expert" for a test concept is
            the expert that handled its first-seen step (not necessarily
            an expert trained on that concept individually).
        log_per_sample:
            If True, accumulate per-sample (chosen, raw, normalized) and
            write a .npz archive when the scenario completes. Requires
            ``per_sample_output_path``.
        per_sample_output_path:
            Where to write the .npz; if log_per_sample=True this must be
            set. Conventionally derived from the JSON snapshot path by
            replacing ``.json`` with ``.routing.npz``.
        persist_labels:
            See the class docstring (FIX-9). Default True = corrected.
        """
        self._strategy = strategy
        self._first_seen_step = dict(first_seen_step or {})
        self._log_per_sample = bool(log_per_sample)
        self._per_sample_output_path = (
            Path(per_sample_output_path) if per_sample_output_path is not None else None
        )
        # FIX-9 (routing-label-archive): no way to disable/enable label capture
        # existed -> a constructor flag now selects corrected (True) vs original
        # (False) archive/JSON content. See CORRECTIONS_v1.md
        self._persist_labels = bool(persist_labels)
        if self._log_per_sample and self._per_sample_output_path is None:
            raise ValueError(
                "log_per_sample=True requires per_sample_output_path to be set."
            )

        # Per learned-train-concept-key, per evaluated concept, list of dicts:
        #   {'true_expert': int|None, 'chosen': np.ndarray, 'n_samples': int, 'accuracy': float}
        self._records: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        # Per-sample buffer (only used when log_per_sample=True).
        #   self._per_sample[train_key][concept] = {'chosen': arr, 'raw_scores': arr, 'normalized_scores': arr}
        self._per_sample: Dict[str, Dict[str, Dict[str, np.ndarray]]] = defaultdict(dict)
        self._per_sample_written: bool = False
        self._train_order: List[str] = []
        self._test_order: List[str] = []
        # FIX-9 (routing-label-archive): labels were never retained anywhere, so
        # the by-label split could not be computed -> a one-time note is emitted
        # when an evaluated concept arrives without usable labels, instead of
        # silently producing an unlabelled archive. See CORRECTIONS_v1.md
        self._missing_label_warned: bool = False

    # ── lifecycle hooks ───────────────────────────────────────────────────
    def after_training(self, learned_concept: Concept) -> None:
        self._train_order.append(learned_concept.name)

    def after_evaluation(
        self,
        evaluated_concept: Concept,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        anomaly_scores: np.ndarray,
        *args,
        **kwargs,
    ) -> None:
        ensemble = self._extract_ensemble()
        if ensemble is None:
            return

        train_key = self._train_order[-1] if self._train_order else "<unknown>"
        if evaluated_concept.name not in self._test_order:
            self._test_order.append(evaluated_concept.name)

        per_expert_scores = ensemble.per_expert_scores(evaluated_concept.data)

        true_expert = self._gt_expert_idx(ensemble, evaluated_concept.name)
        # FIX-14 (gt-expert-to-router): select() was called without
        # ``gt_expert_idx``, so an OracleRouter took its missing-ground-truth
        # branch and recorded expert 0 for every sample -- this callback
        # reproduced in its own measurements the very defect FIX-2 removes from
        # the ensemble, which is why a corrected ensemble could not be
        # validated through the archive it writes -> the ground-truth expert,
        # already resolved on the line above, is now handed to the router.
        # Unsupervised routers ignore the argument (MinAnomalyScoreRouter.select
        # accepts and discards it), so this is safe for every router in the
        # pool; a third-party router with a narrower signature degrades to the
        # original call. See CORRECTIONS_v1.md
        # affinity: originals kept for reference --
        # try:
        #     chosen = ensemble.router.select(per_expert_scores, gt_expert_idx=true_expert)
        # except TypeError:
        #     chosen = ensemble.router.select(per_expert_scores)
        #
        # Recomputing the choice here assumes the ensemble routes on the score
        # matrix. An affinity-routed ensemble does not, so the archive recorded
        # a decision the ensemble never took, under a run labelled with the new
        # router -- the same silent mismatch as D2 and D9. Ask the ensemble for
        # its own decision whenever it can give one.
        decisions_fn = getattr(ensemble, "routing_decisions", None)
        if callable(decisions_fn):
            chosen, chosen_pix = decisions_fn(evaluated_concept.data)
            chosen = np.asarray(chosen, dtype=np.int64)
            chosen_pix = np.asarray(chosen_pix, dtype=np.int64)
        else:
            chosen_pix = None
            try:
                chosen = ensemble.router.select(per_expert_scores, gt_expert_idx=true_expert)
            except TypeError:
                chosen = ensemble.router.select(per_expert_scores)
        accuracy = (
            float(np.mean(chosen == true_expert)) if true_expert is not None else float("nan")
        )

        record: Dict[str, Any] = {
            "true_expert": true_expert,
            "chosen_counts": _bincount_to_dict(chosen, ensemble_size=len(ensemble.experts)),
            "n_samples": int(chosen.size),
            "accuracy": accuracy,
        }

        # affinity: added -- the pixel decision is a separate output of the
        # method, so recording only the image one makes the modality claim
        # unmeasurable. At c=1 the two coincide and the disagreement rate is 0,
        # which is itself the control for the candidate-width sweep.
        if chosen_pix is not None:
            record["chosen_pix_counts"] = _bincount_to_dict(
                chosen_pix, ensemble_size=len(ensemble.experts)
            )
            record["modality_disagreement_rate"] = float(np.mean(chosen_pix != chosen))
            if true_expert is not None:
                record["accuracy_pix"] = float(np.mean(chosen_pix == true_expert))

        # FIX-9 (routing-label-archive): after_evaluation received y_true and
        # threw it away, so "does the gate defect on anomalies?" was
        # unanswerable -> labels are coerced once here and reused for both the
        # JSON breakdown and the .npz archive. See CORRECTIONS_v1.md
        labels = (
            self._coerce_labels(y_true, n_expected=int(chosen.size),
                                concept_name=evaluated_concept.name)
            if self._persist_labels
            else None
        )
        if self._persist_labels:
            record.update(
                self._label_breakdown(
                    chosen=chosen,
                    labels=labels,
                    true_expert=true_expert,
                    ensemble_size=len(ensemble.experts),
                )
            )

        self._records[train_key][evaluated_concept.name] = record

        if self._log_per_sample:
            normalize_fn = getattr(ensemble.router, "normalize_scores", None)
            normalized = (
                np.asarray(normalize_fn(per_expert_scores), dtype=np.float32)
                if callable(normalize_fn)
                else np.asarray(per_expert_scores, dtype=np.float32)
            )
            payload: Dict[str, np.ndarray] = {
                "chosen": np.asarray(chosen, dtype=np.int32),
                "raw_scores": np.asarray(per_expert_scores, dtype=np.float32),
                "normalized_scores": normalized,
                "true_expert": np.asarray(
                    -1 if true_expert is None else int(true_expert), dtype=np.int32
                ),
            }
            # FIX-9 (routing-label-archive): the npz schema had no label field
            # -> y_true is now written as an (N,) array, and simply omitted
            # (never a crash, never a fabricated placeholder) for evaluation
            # concepts that carry no labels. See CORRECTIONS_v1.md
            if self._persist_labels and labels is not None:
                payload["y_true"] = labels
            # affinity: added -- per-sample pixel decision, omitted entirely for
            # routers that take only one decision, so old archives keep their shape.
            if chosen_pix is not None:
                payload["chosen_pix"] = np.asarray(chosen_pix, dtype=np.int32)
            self._per_sample[train_key][evaluated_concept.name] = payload

    def after_scenario(self) -> None:
        """Flush per-sample buffer to .npz when the scenario finishes."""
        if not self._log_per_sample or self._per_sample_written:
            return
        self._write_per_sample()
        self._per_sample_written = True

    def _write_per_sample(self) -> None:
        if self._per_sample_output_path is None:
            return
        if not self._per_sample:
            logger.info("RoutingAccuracyCallback: nothing to write to %s (no per-sample data)",
                        self._per_sample_output_path)
            return
        self._per_sample_output_path.parent.mkdir(parents=True, exist_ok=True)
        flat: Dict[str, np.ndarray] = {}
        for train_key, per_concept in self._per_sample.items():
            for concept, payload in per_concept.items():
                safe_train = _safe_npz_key(train_key)
                safe_concept = _safe_npz_key(concept)
                prefix = f"{safe_train}__{safe_concept}"
                for field, arr in payload.items():
                    flat[f"{prefix}__{field}"] = arr
        flat["__train_order"] = np.asarray(self._train_order, dtype=object)
        flat["__test_order"] = np.asarray(self._test_order, dtype=object)
        # FIX-9 (routing-label-archive): schema version stayed at 1 while the
        # key set was incomplete -> version 2 now marks archives whose entries
        # may carry the optional y_true field (version 1 is still emitted when
        # persist_labels=False, i.e. original behaviour). See CORRECTIONS_v1.md
        flat["__schema_version"] = np.asarray(
            [2 if self._persist_labels else 1], dtype=np.int32
        )
        np.savez_compressed(self._per_sample_output_path, **flat)
        logger.info("RoutingAccuracyCallback: per-sample routing data → %s",
                    self._per_sample_output_path)

    # ── snapshot ──────────────────────────────────────────────────────────
    def info(self) -> Dict[str, Any]:
        if not self._records:
            return {"routing_accuracy_callback": {"records": {}}}

        # Build overall confusion matrix + global accuracy at final step.
        ensemble = self._extract_ensemble()
        n_experts = len(ensemble.experts) if ensemble is not None else 0

        final_train_key = self._train_order[-1] if self._train_order else None
        final_records = self._records.get(final_train_key, {}) if final_train_key else {}
        confusion = (
            _build_confusion_matrix(records=final_records, n_experts=n_experts)
            if final_train_key is not None
            else []
        )
        overall_accuracy = _overall_accuracy(final_records)

        payload = {
            "routing_accuracy_callback": {
                "router": (
                    ensemble.router.name() if ensemble is not None else "<no-ensemble>"
                ),
                "n_experts": n_experts,
                "final_step": final_train_key,
                "overall_accuracy_at_final_step": overall_accuracy,
                "confusion_matrix_at_final_step": confusion,
                "train_order": list(self._train_order),
                "test_order": list(self._test_order),
                "records": {
                    train_key: dict(per_test)
                    for train_key, per_test in self._records.items()
                },
            }
        }

        # FIX-9 (routing-label-archive): the snapshot exposed only
        # label-blind aggregates -> the final step now also reports routing
        # accuracy and confusion per ground-truth label, plus the explicit
        # normal-minus-anomalous gap that answers the paper's motivating
        # question without opening the npz. See CORRECTIONS_v1.md
        if self._persist_labels:
            by_label_acc = _overall_accuracy_by_label(final_records)
            payload["routing_accuracy_callback"].update(
                {
                    "labels_available": any(
                        bool(rec.get("labels_available")) for rec in final_records.values()
                    ),
                    "overall_accuracy_by_label_at_final_step": by_label_acc,
                    "confusion_matrix_by_label_at_final_step": _build_confusion_by_label(
                        records=final_records, n_experts=n_experts
                    ),
                    "routing_accuracy_gap_normal_minus_anomalous_at_final_step": (
                        _normal_minus_anomalous(by_label_acc)
                    ),
                }
            )

        if self._log_per_sample and self._per_sample_output_path is not None:
            payload["routing_accuracy_callback"]["per_sample_archive"] = str(
                self._per_sample_output_path
            )
            # FIX-9 (routing-label-archive): the documented schema string listed
            # only {chosen,raw_scores,normalized_scores,true_expert} -> it now
            # documents the optional y_true field and the version bump so a
            # reader knows the key may or may not be present.
            # See CORRECTIONS_v1.md
            payload["routing_accuracy_callback"]["per_sample_archive_schema"] = (
                (
                    "keys: <train_step>__<concept>__"
                    "{chosen,raw_scores,normalized_scores,true_expert,y_true}; "
                    "shapes: chosen (N,), raw/normalized (K, N), true_expert scalar, "
                    "y_true (N,). y_true is OPTIONAL: it is written only for "
                    "evaluated concepts that carried ground-truth labels of "
                    "matching length — readers must test for key presence. "
                    "Metadata: __train_order, __test_order, __schema_version (=2). "
                    "Concept/step names are safe-encoded (non-alnum → '_'); see reader."
                )
                if self._persist_labels
                else (
                    # Byte-identical to the original string when
                    # persist_labels=False, so legacy runs stay comparable.
                    "keys: <train_step>__<concept>__{chosen,raw_scores,normalized_scores,true_expert}; "
                    "shapes: chosen (N,), raw/normalized (K, N), true_expert scalar. "
                    "Metadata: __train_order, __test_order, __schema_version. "
                    "Concept/step names are safe-encoded (non-alnum → '_'); see reader."
                )
            )
        return payload

    # ── internals ─────────────────────────────────────────────────────────
    def _extract_ensemble(self):
        from fepools.models.vision.heterogeneous_expert_ensemble import (
            HeterogeneousExpertEnsemble,
        )

        model = getattr(self._strategy, "_model", None)
        if isinstance(model, HeterogeneousExpertEnsemble):
            return model
        # FIX-9 (routing-label-archive): the ensemble lookup accepted only the
        # original class, so a corrected standalone ensemble copy would make
        # this callback silently emit an empty payload -> the check now falls
        # back to duck typing on the accessors this callback actually uses.
        # See CORRECTIONS_v1.md
        if model is not None and _looks_like_ensemble(model):
            return model
        return None

    def _gt_expert_idx(self, ensemble, concept_name: str) -> Optional[int]:
        # Preferred path: schedule-aware first_seen_step (handles grouped CL).
        if concept_name in self._first_seen_step:
            return int(self._first_seen_step[concept_name])
        # Fallback: ensemble has a direct concept→expert mapping, but in
        # step-schedule mode concept_to_expert_idx is keyed by *training*
        # group name (e.g. ``step_0``), not by original category name.
        mapping = ensemble.concept_to_expert_idx
        if concept_name in mapping:
            return int(mapping[concept_name])
        return None

    def _coerce_labels(
        self,
        y_true: Any,
        *,
        n_expected: int,
        concept_name: str,
    ) -> Optional[np.ndarray]:
        """Normalise ``y_true`` into an npz-safe (N,) array, or None.

        Returns None (never raises) when labels are absent, mis-shaped or of
        a dtype that would require ``allow_pickle`` — an unlabelled
        evaluation concept must not break the run.
        """
        if y_true is None:
            self._note_missing_labels(concept_name, "no labels on the evaluated concept")
            return None
        try:
            arr = np.asarray(y_true)
        except Exception:
            self._note_missing_labels(concept_name, "labels could not be converted to an array")
            return None
        if arr.ndim == 0:
            self._note_missing_labels(concept_name, "labels are scalar, expected one per sample")
            return None
        arr = arr.reshape(-1)
        if arr.size != n_expected:
            self._note_missing_labels(
                concept_name,
                f"label count {arr.size} != sample count {n_expected}",
            )
            return None
        kind = arr.dtype.kind
        if kind == "b":
            return arr.astype(np.int8)
        if kind in ("i", "u"):
            return arr.astype(np.int64)
        if kind == "f":
            finite = np.isfinite(arr)
            if finite.all() and np.all(arr == np.rint(arr)):
                return arr.astype(np.int64)
            return arr.astype(np.float64)
        if kind in ("U", "S"):
            return arr.astype(np.str_)
        if kind == "O":
            # Object arrays need allow_pickle on load; stringify instead so the
            # archive stays pickle-free.
            try:
                return arr.astype(np.str_)
            except Exception:
                self._note_missing_labels(concept_name, "object labels are not stringifiable")
                return None
        self._note_missing_labels(concept_name, f"unsupported label dtype {arr.dtype!r}")
        return None

    def _note_missing_labels(self, concept_name: str, reason: str) -> None:
        if self._missing_label_warned:
            return
        self._missing_label_warned = True
        logger.info(
            "RoutingAccuracyCallback: label-split routing analysis unavailable for "
            "concept %r (%s); per-sample archive will omit y_true for such concepts.",
            concept_name,
            reason,
        )

    @staticmethod
    def _label_breakdown(
        *,
        chosen: np.ndarray,
        labels: Optional[np.ndarray],
        true_expert: Optional[int],
        ensemble_size: int,
    ) -> Dict[str, Any]:
        """Per-label routing accuracy / chosen-expert counts for one record."""
        if labels is None:
            return {
                "labels_available": False,
                "n_samples_by_label": {},
                "accuracy_by_label": {},
                "chosen_counts_by_label": {},
                "routing_accuracy_gap_normal_minus_anomalous": float("nan"),
            }

        chosen_arr = np.asarray(chosen, dtype=np.int64).reshape(-1)
        n_by_label: Dict[str, int] = {}
        acc_by_label: Dict[str, float] = {}
        counts_by_label: Dict[str, Dict[str, int]] = {}
        for value in np.unique(labels):
            key = _label_key(value)
            mask = labels == value
            subset = chosen_arr[mask]
            n_by_label[key] = int(subset.size)
            counts_by_label[key] = _bincount_to_dict(subset, ensemble_size=ensemble_size)
            acc_by_label[key] = (
                float(np.mean(subset == true_expert))
                if true_expert is not None and subset.size > 0
                else float("nan")
            )
        return {
            "labels_available": True,
            "n_samples_by_label": n_by_label,
            "accuracy_by_label": acc_by_label,
            "chosen_counts_by_label": counts_by_label,
            "routing_accuracy_gap_normal_minus_anomalous": _normal_minus_anomalous(acc_by_label),
        }


def _looks_like_ensemble(model: Any) -> bool:
    """Duck-type test for the ensemble accessors this callback relies on."""
    return (
        callable(getattr(model, "per_expert_scores", None))
        and getattr(model, "router", None) is not None
        and getattr(model, "experts", None) is not None
        and getattr(model, "concept_to_expert_idx", None) is not None
    )


def _label_key(value: Any) -> str:
    """JSON-safe dict key for a label value (ints stay bare: 0, 1)."""
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return str(int(f)) if f == int(f) else repr(f)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _normal_minus_anomalous(accuracy_by_label: Mapping[str, float]) -> float:
    """``accuracy(normal) - accuracy(anomalous)``; NaN if either is missing.

    A large positive value is the signature of D9's motivating claim: the
    gate routes normals to the right expert but defects on anomalies.
    """
    normal: Optional[float] = None
    anomalous: Optional[float] = None
    for key, value in accuracy_by_label.items():
        low = str(key).strip().lower()
        if low in _NORMAL_LABEL_ALIASES and normal is None:
            normal = float(value)
        elif low in _ANOMALOUS_LABEL_ALIASES and anomalous is None:
            anomalous = float(value)
    if normal is None or anomalous is None:
        return float("nan")
    return float(normal - anomalous)


def _bincount_to_dict(chosen: np.ndarray, ensemble_size: int) -> Dict[str, int]:
    counts = np.bincount(np.asarray(chosen, dtype=np.int64), minlength=ensemble_size)
    return {str(i): int(c) for i, c in enumerate(counts)}


def _build_confusion_matrix(
    records: Mapping[str, Mapping[str, Any]],
    n_experts: int,
    counts_field: str = "chosen_counts",
) -> List[List[int]]:
    if n_experts == 0:
        return []
    cm = np.zeros((n_experts, n_experts), dtype=np.int64)
    for _concept_name, rec in records.items():
        true = rec.get("true_expert")
        if true is None or true < 0 or true >= n_experts:
            continue
        for chosen_idx_str, count in rec.get(counts_field, {}).items():
            try:
                ci = int(chosen_idx_str)
            except (TypeError, ValueError):
                continue
            if 0 <= ci < n_experts:
                cm[true][ci] += int(count)
    return cm.tolist()


def _build_confusion_by_label(
    records: Mapping[str, Mapping[str, Any]],
    n_experts: int,
) -> Dict[str, List[List[int]]]:
    """One confusion matrix per ground-truth label (FIX-9)."""
    if n_experts == 0:
        return {}
    labels: List[str] = []
    for rec in records.values():
        for key in rec.get("chosen_counts_by_label", {}):
            if key not in labels:
                labels.append(key)
    out: Dict[str, List[List[int]]] = {}
    for label in labels:
        cm = np.zeros((n_experts, n_experts), dtype=np.int64)
        for rec in records.values():
            true = rec.get("true_expert")
            if true is None or true < 0 or true >= n_experts:
                continue
            for chosen_idx_str, count in rec.get("chosen_counts_by_label", {}).get(label, {}).items():
                try:
                    ci = int(chosen_idx_str)
                except (TypeError, ValueError):
                    continue
                if 0 <= ci < n_experts:
                    cm[true][ci] += int(count)
        out[label] = cm.tolist()
    return out


def _overall_accuracy(records: Mapping[str, Mapping[str, Any]]) -> float:
    total = 0
    correct = 0
    for rec in records.values():
        true = rec.get("true_expert")
        if true is None:
            continue
        counts = rec.get("chosen_counts", {})
        total += int(rec.get("n_samples", 0))
        correct += int(counts.get(str(true), 0))
    return float(correct / total) if total > 0 else float("nan")


def _overall_accuracy_by_label(
    records: Mapping[str, Mapping[str, Any]],
) -> Dict[str, float]:
    """Sample-weighted routing accuracy per label across concepts (FIX-9)."""
    totals: Dict[str, int] = {}
    corrects: Dict[str, int] = {}
    for rec in records.values():
        true = rec.get("true_expert")
        if true is None:
            continue
        by_label = rec.get("chosen_counts_by_label", {})
        n_by_label = rec.get("n_samples_by_label", {})
        for label, counts in by_label.items():
            totals[label] = totals.get(label, 0) + int(n_by_label.get(label, sum(counts.values())))
            corrects[label] = corrects.get(label, 0) + int(counts.get(str(true), 0))
    return {
        label: (float(corrects[label] / totals[label]) if totals[label] > 0 else float("nan"))
        for label in sorted(totals)
    }


def _safe_npz_key(name: str) -> str:
    """Make a name safe for use as a .npz key segment.

    .npz keys must be valid filenames inside a zip; we replace anything
    non-alphanumeric (besides ``_`` and ``-``) with ``_`` and store the
    original mapping via ``__train_order``/``__test_order`` arrays so a
    reader can recover the originals if needed.
    """
    out_chars = []
    for ch in str(name):
        if ch.isalnum() or ch in ("_", "-"):
            out_chars.append(ch)
        else:
            out_chars.append("_")
    return "".join(out_chars)


# Explicit alias so callers can import the corrected class under a
# disambiguated name when both versions are wired into one script.
V1RoutingAccuracyCallback = RoutingAccuracyCallback

__all__ = ["RoutingAccuracyCallback", "V1RoutingAccuracyCallback"]
