"""Corrected concept-incremental scenario (v1).

A standalone copy of :mod:`fepools.scenarios.concept_incremental` carrying the
fixes listed below. The original module is untouched; import this one
explicitly to opt in. See ``CORRECTIONS_v1.md`` at the repository root.

Why this file has to exist at all
---------------------------------
FIX-2 in ``v1_heterogeneous_expert_ensemble`` made ground-truth routing
*reachable*: the ensemble's ``predict`` now accepts a ``concept_id`` and passes
the resolved expert index to the router. FIX-10 in ``v1_multi_expert`` made the
strategy *forward* such an id instead of swallowing it. Neither is sufficient on
its own, because the original scenario never tells anyone which test concept is
being evaluated:

* ``predict(data=test_concept.data)`` is called positionally, with no id;
* ``before_evaluation()`` is invoked with **no arguments**, and
  ``CallbackComposite.before_evaluation(*args, **kwargs)`` forwards nothing, so
  no hook can learn the upcoming test concept either.

The consequence is the defect that invalidated 81 archived runs: an
``OracleRouter`` never received ground truth, silently took its fallback branch
and routed every sample to expert 0. This scenario closes that loop.
"""

import inspect
import logging
from typing import List

from fepools.callbacks.callback import Callback
from fepools.callbacks.composite_callback import CallbackComposite
from fepools.data.datasets.concepts_dataset import ConceptsDataset
from fepools.strategies.strategy import ConceptIncrementalStrategy

logger = logging.getLogger(__name__)


def _accepts_keyword(fn, keyword: str) -> bool:
    """True when ``fn`` can receive ``keyword`` as a keyword argument.

    Most strategies declare ``predict(self, data, **kwargs)`` and therefore
    accept anything; a few declare only ``predict(self, data)``. Passing the id
    blindly would raise ``TypeError`` on the latter, so the capability is probed
    rather than assumed.
    """
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # builtins / C-implemented callables
        return False
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == keyword:
            return True
    return False


class ConceptIncrementalScenario:
    """Concept-incremental scenario that propagates the evaluated concept id.

    Behaviourally identical to the original except that the identity of the test
    concept now reaches the strategy. Strategies that cannot accept it are called
    exactly as before, so this class remains a drop-in replacement for every
    existing strategy.

    Args:
        propagate_concept_id: when False, restores the original behaviour of
            evaluating without any concept identity. Kept so the pre-fix
            configuration can be reproduced for a before/after comparison.
    """

    def __init__(
        self,
        dataset: ConceptsDataset,
        strategy: ConceptIncrementalStrategy,
        callbacks: List[Callback],
        *,
        propagate_concept_id: bool = True,
    ):
        self._dataset = dataset
        self._strategy = strategy
        self._callbacks = callbacks
        self._propagate_concept_id = bool(propagate_concept_id)

    def run(self):
        callback_composite = CallbackComposite(self._callbacks)
        callback_composite.before_scenario()

        for train_concept in self._dataset.train_concepts():
            logger.info(f"Starting training on concept {train_concept.name}")
            callback_composite.before_concept_processing(concept=train_concept)
            callback_composite.before_training()

            # FIX-17 (train-concept-id): the scenario called ``learn(data=...)``
            # with no concept name, so a strategy keeping one expert per concept
            # registered them under placeholder ids (``task_0``, ``task_1``,
            # ...). Those never match the evaluated concept names, so even a
            # correctly wired oracle could not resolve a ground-truth expert --
            # the concept->expert map was keyed on names that no evaluation
            # would ever ask for. The original runner patched around this with
            # an external ``before_concept_processing`` hook calling
            # ``set_pending_concept_name``; a scenario that owns the concept
            # loop should not require one -> the real name is announced here,
            # guarded so strategies that do not want it are called as before.
            # See CORRECTIONS_v1.md
            self._announce_train_concept(train_concept.name)
            self._learn(train_concept)

            callback_composite.after_training(learned_concept=train_concept)

            for test_concept in self._dataset.test_concepts():
                # FIX-16 (eval-log-concept): the original logged
                # ``train_concept.name`` while evaluating ``test_concept``, so
                # every evaluation line in every run log named the wrong concept
                # -> the evaluated concept is now logged.
                # See CORRECTIONS_v1.md
                logger.info(f"Starting evaluation of concept {test_concept.name}")

                # FIX-15 (eval-concept-id): the evaluated concept's identity
                # never left this loop -- ``before_evaluation()`` took no
                # arguments and ``predict`` was called without an id, so an
                # OracleRouter could not receive ground truth and silently
                # routed everything to expert 0 -> the id is now offered to the
                # callbacks and to the strategy, each guarded so that consumers
                # which cannot accept it behave exactly as before.
                # See CORRECTIONS_v1.md
                try:
                    callback_composite.before_evaluation(evaluated_concept=test_concept)
                except TypeError:
                    callback_composite.before_evaluation()

                self._announce_eval_concept(test_concept.name)
                y_predicted, anomaly_scores = self._predict(test_concept)

                callback_composite.after_evaluation(
                    evaluated_concept=test_concept,
                    y_true=test_concept.labels,
                    y_pred=y_predicted,
                    anomaly_scores=anomaly_scores,
                )

            callback_composite.after_concept_processing(concept=train_concept)

        callback_composite.after_scenario()

    def _announce_train_concept(self, concept_name: str) -> None:
        """Tell the strategy which concept is about to be learned, if it cares."""
        if not self._propagate_concept_id:
            return
        setter = getattr(self._strategy, "set_pending_concept_name", None)
        if callable(setter):
            setter(concept_name)

    def _learn(self, train_concept):
        """Learn one concept, passing its name when the strategy accepts one."""
        if self._propagate_concept_id and _accepts_keyword(self._strategy.learn, "concept_name"):
            return self._strategy.learn(data=train_concept.data, concept_name=train_concept.name)
        return self._strategy.learn(data=train_concept.data)

    def _announce_eval_concept(self, concept_name: str) -> None:
        """Tell the strategy which concept is about to be evaluated, if it cares.

        Secondary channel for strategies that expose a setter rather than a
        ``predict`` keyword. ``v1_multi_expert.MultiExpertStrategy`` consumes the
        pending id on use, so setting it per evaluation is correct and cannot
        leak into a later concept.
        """
        if not self._propagate_concept_id:
            return
        setter = getattr(self._strategy, "set_pending_eval_concept_name", None)
        if callable(setter):
            setter(concept_name)

    def _predict(self, test_concept):
        if self._propagate_concept_id and _accepts_keyword(self._strategy.predict, "concept_id"):
            return self._strategy.predict(data=test_concept.data, concept_id=test_concept.name)
        return self._strategy.predict(data=test_concept.data)
