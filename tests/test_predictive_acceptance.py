from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from active_hypothesis import ActiveHypothesisLearner, HypothesisStatus, teacher_from_expression
from open_world_synthesis import Expr, SynthesisExample, evaluate
from predictive_acceptance import (
    FutureInputGenerator,
    PredictiveAcceptanceSession,
    PredictiveRunStatus,
    promote_if_verified,
)


FORWARD = Expr("map_binary", ("sub", Expr("pairwise", (Expr("input"),))))


def _provisional():
    return ActiveHypothesisLearner().run(
        (
            SynthesisExample((1, 4, 9), (3, 5)),
            SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
        ),
        teacher_from_expression(FORWARD),
        max_tests=6,
    )


def test_predictive_acceptance_promotes_only_after_freeze_and_reveal():
    result = _provisional()
    assert result.status is HypothesisStatus.PROVISIONAL_ACCEPT
    batch = FutureInputGenerator(seed=41).generate(4)
    session = PredictiveAcceptanceSession(
        [case.input_values for case in result.observations],
        [proposal.input_values for proposal in result.proposed_tests],
    )
    ready = session.freeze(result.hypothesis, batch, result.hypothesis.run)
    assert ready.status is PredictiveRunStatus.READY
    assert ready.events == ("freeze",)
    outputs = [evaluate(FORWARD, values) for values in batch.inputs]
    checked = session.reveal(outputs)
    assert checked.accepted
    assert checked.status is PredictiveRunStatus.VERIFIED_ACCEPT
    assert checked.events == ("freeze", "reveal")
    promoted = promote_if_verified(result, checked)
    assert promoted.status is HypothesisStatus.VERIFIED_ACCEPT


def test_fixed_future_generator_does_not_catch_out_of_support_sentinel():
    result = _provisional()

    def hidden_world(values):
        if 99 in values:
            return tuple(reversed(values))
        return evaluate(FORWARD, values)

    batch = FutureInputGenerator(seed=41).generate(4)
    session = PredictiveAcceptanceSession(
        [case.input_values for case in result.observations],
        [proposal.input_values for proposal in result.proposed_tests],
    )
    session.freeze(result.hypothesis, batch, result.hypothesis.run)
    checked = session.reveal(hidden_world(values) for values in batch.inputs)
    assert checked.accepted
    assert result.hypothesis.run((99, 1, 2)) != hidden_world((99, 1, 2))


def test_freeze_before_reveal_disjointness_and_no_reselection_are_enforced():
    result = _provisional()
    batch = FutureInputGenerator(seed=9).generate(2)
    session = PredictiveAcceptanceSession(
        [case.input_values for case in result.observations],
        [proposal.input_values for proposal in result.proposed_tests],
    )
    invalid = session.reveal([(1,), (2,)])
    assert invalid.status is PredictiveRunStatus.INVALID_RUN
    assert invalid.failed

    overlap = PredictiveAcceptanceSession([batch.inputs[0]], [])
    bad_freeze = overlap.freeze(result.hypothesis, batch, result.hypothesis.run)
    assert bad_freeze.status is PredictiveRunStatus.INVALID_RUN

    mismatch_session = PredictiveAcceptanceSession([], [])
    mismatch_session.freeze(result.hypothesis, batch, result.hypothesis.run)
    mismatch = mismatch_session.reveal([(999,), (999,)])
    assert mismatch.status is PredictiveRunStatus.MISMATCH
    assert mismatch.failed
    again = mismatch_session.freeze(result.hypothesis, FutureInputGenerator(4).generate(1), result.hypothesis.run)
    assert again.status is PredictiveRunStatus.INVALID_RUN