from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from active_hypothesis import ActiveHypothesisLearner, teacher_from_expression
from open_world_synthesis import Expr, SynthesisExample


def _forward_difference():
    return Expr("map_binary", ("sub", Expr("pairwise", (Expr("input"),))))


def test_learner_forms_discriminating_tests_and_rejects_overfit():
    learner = ActiveHypothesisLearner()
    result = learner.run(
        (
            SynthesisExample((1, 4, 9), (3, 5)),
            SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
        ),
        teacher_from_expression(_forward_difference()),
        max_tests=6,
    )
    assert result.status == "solved"
    assert result.hypothesis is not None
    assert result.hypothesis.name == "map_sub(pairwise(input))"
    assert len(result.proposed_tests) >= 1
    assert result.rejected_overfit_candidates > 0
    assert all(len(proposal.predicted_outputs) >= 2 for proposal in result.proposed_tests)


def test_zero_experiment_budget_does_not_turn_ambiguity_into_confidence():
    result = ActiveHypothesisLearner().run(
        (SynthesisExample((1, 4, 9), (3, 5)),),
        teacher_from_expression(_forward_difference()),
        max_tests=0,
    )
    assert result.status in {"budget_exhausted", "ambiguous"}
    assert result.hypothesis is None


def test_no_separating_input_abstains_instead_of_guessing():
    result = ActiveHypothesisLearner(challenge_inputs=((1,),)).run(
        (SynthesisExample((1, 4), (3,)),),
        teacher_from_expression(_forward_difference()),
        max_tests=2,
    )
    assert result.status in {"ambiguous", "abstained", "budget_exhausted"}
    assert result.hypothesis is None