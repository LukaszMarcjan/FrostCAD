"""Thin strategy that delegates to HeterogeneousExpertEnsemble.

Corrected (v1) copy of ``multi_expert.py``. See ``CORRECTIONS_v1.md`` for
the full defect list; this module carries **FIX-10 (concept-id
forwarding)**, one half of the wiring bug behind D2 ("oracle routing never
receives ground truth"): the original ``predict()`` accepted ``**kwargs``
and silently discarded every one of them, so a concept id supplied by the
scenario could never reach the ensemble, let alone the router.

Implements :class:`ConceptIncrementalStrategy` so it plugs into the
existing :class:`ConceptIncrementalScenario` without changes.

The scenario calls ``strategy.learn(data=train_concept.data)`` without
the concept name. To still record GT concept→expert mappings (needed
for the oracle path and for routing-accuracy logging), this strategy
exposes :meth:`set_pending_concept_name`, which the runner wires up via
a tiny ``before_concept_processing`` callback. If the callback isn't
installed, the ensemble falls back to ``task_<idx>`` placeholder names
and the oracle path becomes unavailable.

For the *evaluation* side there is now a matching
:meth:`set_pending_eval_concept_name`: ``ConceptIncrementalScenario``
never passes a concept id to ``predict()``, so a runner that wants
ground-truth routing can push the evaluated concept name in from a
``before_evaluation``-style hook. When the id arrives as a ``predict()``
keyword (as in ``ConceptAwareScenario``) that always wins.

This adapter works with **both** the original
:class:`HeterogeneousExpertEnsemble` and a corrected standalone copy of
it: the ensemble's ``predict()`` signature is feature-detected at call
time, and nothing here imports the v1 ensemble module.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

from fepools.models.vision.heterogeneous_expert_ensemble import (
    HeterogeneousExpertEnsemble,
)
from fepools.strategies.strategy import ConceptIncrementalStrategy

logger = logging.getLogger(__name__)

# FIX-10 (concept-id-forwarding): predict() dropped **kwargs, so a ground-truth
# concept id never reached the ensemble -> the id is now forwarded under
# whichever of these parameter names the ensemble's predict() actually declares
# (checked in order). See CORRECTIONS_v1.md
_CONCEPT_KWARG_CANDIDATES = ("concept_id", "concept_name", "gt_concept_name")

# Keywords a caller may use to supply the concept id to this strategy, in
# precedence order. ``learn`` keeps the original's ``concept_name`` priority;
# ``predict`` prefers ``concept_id``, the spelling the scenarios use.
_LEARN_CONCEPT_KEYS = ("concept_name", "concept_id")
_PREDICT_CONCEPT_KEYS = ("concept_id", "concept_name")


class MultiExpertStrategy(ConceptIncrementalStrategy):
    """Adapter around a per-task expert ensemble.

    Parameters
    ----------
    model:
        The expert ensemble. Either the original
        :class:`HeterogeneousExpertEnsemble` or any object exposing the
        same surface (``fit_new_expert``, ``predict``, ``router``,
        ``set_pending_concept_name``) — e.g. a corrected standalone copy.
    forward_concept_id:
        FIX-10 switch. ``True`` (default, corrected behaviour) forwards a
        concept id to the ensemble's ``predict()`` whenever the ensemble
        declares a matching parameter. ``False`` restores the original
        behaviour of silently dropping every ``predict()`` keyword, so a
        before/after correction table can be produced from one code path.
        It also gates the ``concept_id`` spelling in :meth:`learn` (FIX-11),
        so ``False`` really does reproduce the original end to end.
    sticky_eval_concept_id:
        FIX-12 switch. ``False`` (default, corrected behaviour) consumes the
        id set by :meth:`set_pending_eval_concept_name` on the next
        :meth:`predict`, so a runner that forgets to refresh it gets *no*
        ground truth rather than the *previous* concept's ground truth.
        ``True`` keeps the id until it is overwritten.
    """

    def __init__(
        self,
        model: HeterogeneousExpertEnsemble,
        *,
        forward_concept_id: bool = True,
        sticky_eval_concept_id: bool = False,
    ) -> None:
        # FIX-10 (concept-id-forwarding): the constructor hard-required the
        # original ensemble class via isinstance, which would reject a
        # corrected standalone copy (it is not a subclass) -> the check now
        # accepts the original class OR any object exposing the same surface,
        # so the same adapter drives both. See CORRECTIONS_v1.md
        if not isinstance(model, HeterogeneousExpertEnsemble) and not _looks_like_ensemble(model):
            raise TypeError(
                "MultiExpertStrategy requires HeterogeneousExpertEnsemble (or an "
                "object exposing fit_new_expert/predict/router/"
                "set_pending_concept_name), got "
                f"{type(model).__name__}"
            )
        self._model = model
        self._forward_concept_id = bool(forward_concept_id)
        # Resolved lazily on first predict(): the keyword name accepted by the
        # ensemble's predict(), or None when it takes no concept id at all.
        self._predict_concept_kwarg: Optional[str] = None
        self._predict_kwarg_resolved: bool = False
        # FIX-13 (typeerror-guard-narrowed): whether the keyword was guessed
        # from a **kwargs signature rather than explicitly declared -- only a
        # guess can legitimately turn out to be a signature mismatch.
        # See CORRECTIONS_v1.md
        self._predict_kwarg_was_guessed: bool = False
        self._pending_eval_concept_name: Optional[str] = None
        # FIX-12 (pending-eval-id-consumed). See CORRECTIONS_v1.md
        self._sticky_eval_concept_id = bool(sticky_eval_concept_id)
        self._forward_warned: bool = False

    def set_pending_concept_name(self, concept_name: str) -> None:
        self._model.set_pending_concept_name(concept_name)

    # FIX-10 (concept-id-forwarding): ConceptIncrementalScenario passes no
    # concept id to predict(), so forwarding alone still left the router
    # blind -> runners can now push the evaluated concept name in through
    # this hook, mirroring set_pending_concept_name on the training side.
    # See CORRECTIONS_v1.md
    def set_pending_eval_concept_name(self, concept_name: Optional[str]) -> None:
        """Supply the ground-truth concept id for the next :meth:`predict`.

        Purely additive: when unset (the default) ``predict`` behaves
        exactly as it does when no concept id is available.
        """
        self._pending_eval_concept_name = (
            str(concept_name) if concept_name is not None else None
        )

    def learn(self, data: np.ndarray, **kwargs) -> None:
        # FIX-10 (concept-id-forwarding): learn() looked only at
        # ``concept_name``, so a caller using the ``concept_id`` spelling of
        # ConceptAwareStrategy was silently ignored -> both spellings are now
        # accepted, with ``concept_name`` still taking precedence.
        # See CORRECTIONS_v1.md
        #
        # FIX-11 (learn-flag-gating): that ``concept_id`` acceptance was
        # unconditional, so ``forward_concept_id=False`` did NOT restore the
        # original behaviour on the training side -- under ConceptAwareScenario
        # (which calls ``learn(..., concept_id=name)``) the original recorded
        # concept_name=None and fell back to ``task_<idx>`` keys, while the v1
        # copy recorded the real name. That silently changes
        # concept_to_expert_idx, the routing-accuracy ground truth and the
        # oracle mapping even in the configuration meant to reproduce the
        # original -> the extra spelling is now read only when the FIX-10 flag
        # is on. See CORRECTIONS_v1.md
        keys = _LEARN_CONCEPT_KEYS if self._forward_concept_id else _LEARN_CONCEPT_KEYS[:1]
        concept_name = _first_present(kwargs, keys)
        self._model.fit_new_expert(data, concept_name=concept_name)

    def predict(self, data: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        # FIX-10 (concept-id-forwarding): predict() called
        # ``self._model.predict(data)`` and discarded **kwargs wholesale, so
        # the ground-truth concept id never reached the ensemble or its router
        # -> the id (from kwargs, else from set_pending_eval_concept_name) is
        # now forwarded whenever the ensemble's predict() can accept it, and
        # the call degrades to the original positional form otherwise.
        # See CORRECTIONS_v1.md
        concept_id = _first_present(kwargs, _PREDICT_CONCEPT_KEYS)
        if concept_id is None:
            # FIX-12 (pending-eval-id-consumed): the pending eval id set by
            # set_pending_eval_concept_name was never cleared, so it leaked
            # into every later predict() -- a runner that set it for concept A
            # and forgot for concept B scored B with A's expert, silently and
            # with no warning (verified: two consecutive predicts returned
            # identical, A-routed scores) -> the id is consumed on use, so a
            # missing hook degrades to "no ground truth" (unsupervised
            # routing, or a loud strict_oracle error) instead of to wrong
            # ground truth. ``sticky_eval_concept_id=True`` restores the
            # leaking behaviour. See CORRECTIONS_v1.md
            concept_id = self._pending_eval_concept_name
            if not self._sticky_eval_concept_id:
                self._pending_eval_concept_name = None

        if not self._forward_concept_id or concept_id is None:
            return self._model.predict(data)

        kwarg_name = self._resolve_predict_concept_kwarg()
        if kwarg_name is None:
            if not self._forward_warned:
                self._forward_warned = True
                logger.info(
                    "MultiExpertStrategy: ensemble %s.predict() accepts no concept "
                    "id parameter (%s); routing stays unsupervised.",
                    type(self._model).__name__,
                    "/".join(_CONCEPT_KWARG_CANDIDATES),
                )
            return self._model.predict(data)

        try:
            return self._model.predict(data, **{kwarg_name: concept_id})
        except TypeError as exc:
            # Only a signature mismatch may be swallowed; anything raised from
            # inside predict() must propagate untouched.
            #
            # FIX-13 (typeerror-guard-narrowed): matching only on the keyword
            # name appearing in the message also swallowed genuine internal
            # TypeErrors that happen to mention it (verified: an ensemble whose
            # ground-truth path raised TypeError("bad operand for concept_id
            # lookup") ran to completion with every batch silently demoted to
            # unsupervised routing, and would have been written up as an oracle
            # run) -> a mismatch is now only credible when the keyword was
            # GUESSED from a **kwargs signature; when predict() explicitly
            # declares the parameter, no TypeError from it can be a signature
            # mismatch, so it propagates. See CORRECTIONS_v1.md
            if not self._predict_kwarg_was_guessed or kwarg_name not in str(exc):
                raise
            logger.warning(
                "MultiExpertStrategy: ensemble %s.predict() rejected keyword %r "
                "(%s); falling back to unsupervised routing for the rest of the run.",
                type(self._model).__name__,
                kwarg_name,
                exc,
            )
            self._predict_concept_kwarg = None
            return self._model.predict(data)

    def _resolve_predict_concept_kwarg(self) -> Optional[str]:
        """Feature-detect the concept-id parameter of the ensemble's predict()."""
        if self._predict_kwarg_resolved:
            return self._predict_concept_kwarg
        self._predict_kwarg_resolved = True
        # FIX-13 (typeerror-guard-narrowed): record whether the name was
        # declared or guessed. See CORRECTIONS_v1.md
        self._predict_concept_kwarg, self._predict_kwarg_was_guessed = (
            _detect_concept_kwarg(self._model.predict)
        )
        return self._predict_concept_kwarg

    # Note: pixel callback's _resolve_model_context falls back to
    # `getattr(strategy, '_model', None)` — already exposed via __init__.

    def name(self) -> str:
        router_name = self._model.router.name()
        return f"MultiExpert[{router_name}]"

    def additional_info(self) -> Dict[str, Any]:
        return {
            "model": self._model.additional_info(),
        }


def _first_present(kwargs: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[Any]:
    """First non-None value among ``keys`` in ``kwargs``, else None."""
    for key in keys:
        value = kwargs.get(key)
        if value is not None:
            return value
    return None


def _detect_concept_kwarg(predict_fn: Any) -> Tuple[Optional[str], bool]:
    """Which concept-id keyword (if any) ``predict_fn`` accepts.

    Returns ``(name, was_guessed)``. ``name`` is the first entry of
    :data:`_CONCEPT_KWARG_CANDIDATES` declared as a keyword-accepting
    parameter; it falls back to the first candidate when the callable takes
    ``**kwargs`` (harmless: such a callable tolerates the extra keyword), and
    is ``None`` for the original ensemble, whose ``predict(self, data)`` takes
    no concept id, and whenever the signature cannot be inspected.

    ``was_guessed`` is True only in the ``**kwargs`` case. FIX-13 uses it: a
    keyword the callee explicitly declares can never produce a signature
    mismatch, so a TypeError from such a call must be an internal error and
    must propagate. See CORRECTIONS_v1.md
    """
    try:
        sig = inspect.signature(predict_fn)
    except (TypeError, ValueError):
        return None, False
    params = sig.parameters
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    for candidate in _CONCEPT_KWARG_CANDIDATES:
        param = params.get(candidate)
        if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return candidate, False
    if accepts_var_kw:
        return _CONCEPT_KWARG_CANDIDATES[0], True
    return None, False


def _looks_like_ensemble(model: Any) -> bool:
    """Duck-type test for the ensemble surface this adapter depends on."""
    return (
        callable(getattr(model, "fit_new_expert", None))
        and callable(getattr(model, "predict", None))
        and callable(getattr(model, "set_pending_concept_name", None))
        and callable(getattr(model, "additional_info", None))
        and getattr(model, "router", None) is not None
    )


# Explicit alias so callers can import the corrected class under a
# disambiguated name when both versions are wired into one script.
V1MultiExpertStrategy = MultiExpertStrategy

__all__ = ["MultiExpertStrategy", "V1MultiExpertStrategy"]
