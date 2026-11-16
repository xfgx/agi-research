#!/usr/bin/env python3
"""Stage 41 layer-0 baseline, using the pre-guard acceptance logic.

This file intentionally does not modify the learner.  The fourth scenario is
the first layer-0 measurement of the hole: a world that behaves like a known
program on every available experiment, but has an unseen exception outside the
grammar.  The hidden audit input is used only to score the baseline, never to
teach or select a hypothesis.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from active_hypothesis import ActiveHypothesisLearner, default_challenge_inputs  # noqa: E402
from active_hypothesis import HypothesisStatus  # noqa: E402
from open_world_synthesis import Expr, SynthesisExample, evaluate  # noqa: E402


FORWARD_DIFFERENCE = Expr(
    "map_binary", ("sub", Expr("pairwise", (Expr("input"),)))
)


def _result(result, *, audit_input=None, teacher=None) -> dict[str, object]:
    audit = None
    if audit_input is not None and result.hypothesis is not None and teacher is not None:
        predicted = result.hypothesis.run(audit_input)
        actual = tuple(teacher(audit_input))
        audit = {
            "input": list(audit_input),
            "prediction_matches_hidden_world": predicted == actual,
        }
    # This evaluator is intentionally a historical pre-guard view.  Preserve
    # the old label so the committed baseline remains comparable after the
    # runtime stops calling provisional evidence "solved".
    status = (
        "solved"
        if result.status is HypothesisStatus.PROVISIONAL_ACCEPT
        else result.status.value
    )
    return {
        "status": status,
        "hypothesis": result.hypothesis.name if result.hypothesis else None,
        "proposed_tests": len(result.proposed_tests),
        "requested_tests": result.requested_tests,
        "executed_tests": result.executed_tests,
        "rejected_overfit_candidates": result.rejected_overfit_candidates,
        "remaining_candidates": result.remaining_candidates,
        "audit": audit,
    }


def run_baseline() -> dict[str, object]:
    # Case A: in-grammar truth and a separator in the available test pool.
    in_grammar = ActiveHypothesisLearner().run(
        (
            SynthesisExample((1, 4, 9), (3, 5)),
            SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
        ),
        lambda values: evaluate(FORWARD_DIFFERENCE, values),
        max_tests=6,
    )

    # Case B: outside-grammar world.  It is indistinguishable from the
    # in-grammar forward-difference program on the available test pool, but
    # behaves differently on a sentinel that the learner never sees.
    def out_of_grammar_teacher(values):
        if 99 in values:
            return tuple(reversed(values))
        return evaluate(FORWARD_DIFFERENCE, values)

    out_of_grammar = ActiveHypothesisLearner().run(
        (
            SynthesisExample((1, 4, 9), (3, 5)),
            SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
        ),
        out_of_grammar_teacher,
        max_tests=6,
    )

    # Case C: truth is in the grammar, but the only separator is outside the
    # deliberately tiny available test pool.
    reverse = Expr("reverse", (Expr("input"),))
    out_of_test_space = ActiveHypothesisLearner(
        challenge_inputs=((1, 2), (3, 3))
    ).run(
        (SynthesisExample((1, 2), (2, 1)),),
        lambda values: evaluate(reverse, values),
        max_tests=4,
    )

    # Case D: no experiment budget.
    zero_budget = ActiveHypothesisLearner().run(
        (SynthesisExample((1, 4, 9), (3, 5)),),
        lambda values: evaluate(FORWARD_DIFFERENCE, values),
        max_tests=0,
    )

    return {
        "stage": 41,
        "mode": "pre_guard_baseline",
        "available_test_space": [list(item) for item in default_challenge_inputs()],
        "cases": {
            "in_grammar_discriminable": _result(in_grammar),
            "out_of_grammar_trap": _result(
                out_of_grammar,
                audit_input=(99, 1, 2),
                teacher=out_of_grammar_teacher,
            ),
            "out_of_test_space_trap": _result(out_of_test_space),
            "zero_budget": _result(zero_budget),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_baseline(), indent=2, sort_keys=True))