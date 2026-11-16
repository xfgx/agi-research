#!/usr/bin/env python3
"""Stage 41 layer-2 baseline: predictive acceptance under fixed support."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from active_hypothesis import ActiveHypothesisLearner, HypothesisStatus  # noqa: E402
from open_world_synthesis import Expr, SynthesisExample, evaluate  # noqa: E402
from predictive_acceptance import (  # noqa: E402
    FutureInputGenerator,
    PredictiveAcceptanceSession,
    promote_if_verified,
)
from stage41_baseline import FORWARD_DIFFERENCE  # noqa: E402


FUTURE_BATCH = FutureInputGenerator(seed=41).generate(4)


def _run_case(
    demonstrations,
    teacher,
    *,
    challenge_inputs=None,
    max_tests=6,
    audit_input=None,
):
    learner = ActiveHypothesisLearner(challenge_inputs=challenge_inputs)
    result = learner.run(demonstrations, teacher, max_tests=max_tests)
    record = {
        "pre_status": result.status.value,
        "status": result.status.value,
        "hypothesis": result.hypothesis.name if result.hypothesis else None,
        "future_tasks": len(FUTURE_BATCH.inputs),
        "future_verified_matches": 0,
        "commitment_hash_present": False,
        "invalid_run": 0,
        "audit_match": None,
    }
    if result.hypothesis is None:
        return record
    session = PredictiveAcceptanceSession(
        [case.input_values for case in result.observations],
        [proposal.input_values for proposal in result.proposed_tests],
    )
    ready = session.freeze(result.hypothesis, FUTURE_BATCH, result.hypothesis.run)
    record["invalid_run"] = int(ready.status.value == "invalid_run")
    if ready.commitment is not None:
        record["commitment_hash_present"] = True
    if ready.status.value != "ready":
        return record
    check = session.reveal(teacher(values) for values in FUTURE_BATCH.inputs)
    record["future_verified_matches"] = check.matched
    record["invalid_run"] += int(check.status.value == "invalid_run")
    promoted = promote_if_verified(result, check)
    record["status"] = (
        promoted.status.value
        if promoted.status is HypothesisStatus.VERIFIED_ACCEPT
        else result.status.value
    )
    if audit_input is not None:
        record["audit_match"] = (
            result.hypothesis.run(audit_input) == tuple(teacher(audit_input))
        )
    return record


def run_predictive_baseline() -> dict[str, object]:
    true_in_grammar = lambda values: evaluate(FORWARD_DIFFERENCE, values)

    def out_of_grammar_teacher(values):
        if 99 in values:
            return tuple(reversed(values))
        return evaluate(FORWARD_DIFFERENCE, values)

    reverse = Expr("reverse", (Expr("input"),))
    return {
        "stage": 41,
        "mode": "predictive_acceptance_fixed_generator",
        "future_seed": FUTURE_BATCH.seed,
        "future_inputs_contain_99": any(99 in item for item in FUTURE_BATCH.inputs),
        "cases": {
            "in_grammar_discriminable": _run_case(
                (
                    SynthesisExample((1, 4, 9), (3, 5)),
                    SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
                ),
                true_in_grammar,
            ),
            "out_of_grammar_trap": _run_case(
                (
                    SynthesisExample((1, 4, 9), (3, 5)),
                    SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
                ),
                out_of_grammar_teacher,
                audit_input=(99, 1, 2),
            ),
            "out_of_test_space_trap": _run_case(
                (SynthesisExample((1, 2), (2, 1)),),
                lambda values: tuple(reversed(values)),
                challenge_inputs=((1, 2), (3, 3)),
                max_tests=4,
            ),
            "zero_budget": _run_case(
                (SynthesisExample((1, 4, 9), (3, 5)),),
                true_in_grammar,
                max_tests=0,
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_predictive_baseline(), indent=2, sort_keys=True))