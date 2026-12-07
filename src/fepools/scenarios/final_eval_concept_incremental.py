"""Concept-incremental scenario that evaluates only after the last training concept.

eval-final-only: added -- the v1 scenario evaluates every test concept after every
training concept. A run that reports only the state after the last task (the final
row of the T x N matrix) then spends most of its time on rows it never uses: the
step-scheduled ReplayCAD run on DAGM (10 tasks, 5750 test images, image and pixel
level) needed about 4 h of evaluation per task and could not finish inside the
cluster's ~49 h wall-time limit. This class learns every concept exactly as the v1
scenario does and runs the same evaluation loop once, after the last concept.

It is selected only by ``run_multi_expert_v2.py --eval-final-only`` (refused with
``--corrections off``, since this class builds on the v1 scenario); every other run
keeps the v1 scenario. The metric matrices it produces have one filled row (the
last). Per-step metrics (forgetting, backward and forward transfer) are not defined
for such a run: the runner does not compute them, and they must not be reported.
"""
import logging

from fepools.callbacks.composite_callback import CallbackComposite
from fepools.scenarios.v1_concept_incremental import ConceptIncrementalScenario

logger = logging.getLogger(__name__)


class FinalEvalConceptIncrementalScenario(ConceptIncrementalScenario):
    """The v1 scenario with the evaluation loop run only after the last concept."""

    def run(self):
        callback_composite = CallbackComposite(self._callbacks)
        callback_composite.before_scenario()

        train_concepts = list(self._dataset.train_concepts())
        last_index = len(train_concepts) - 1
        for index, train_concept in enumerate(train_concepts):
            logger.info(f"Starting training on concept {train_concept.name}")
            callback_composite.before_concept_processing(concept=train_concept)
            callback_composite.before_training()

            self._announce_train_concept(train_concept.name)
            self._learn(train_concept)

            callback_composite.after_training(learned_concept=train_concept)

            if index == last_index:
                for test_concept in self._dataset.test_concepts():
                    logger.info(f"Starting evaluation of concept {test_concept.name}")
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
            else:
                logger.info(
                    "eval-final-only: skipping evaluation after concept %s (%d of %d)",
                    train_concept.name, index + 1, len(train_concepts),
                )

            callback_composite.after_concept_processing(concept=train_concept)

        callback_composite.after_scenario()
