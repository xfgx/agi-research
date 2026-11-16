from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_world_synthesis import (
    Expr,
    IndependentSynthVerifier,
    ProgramSynthesizer,
    SynthesisExample,
    SynthesizedProgram,
    evaluate,
    permutation_invariant,
)


def test_synthesizes_new_pairwise_difference_capability():
    # There is no registry entry called "adjacent_difference".  The learner
    # must discover a generic pairwise + map(sub) program from examples.
    train = (
        SynthesisExample((1, 4, 9), (3, 5)),
        SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
    )
    candidate = ProgramSynthesizer(max_depth=3).synthesize(train)
    assert candidate is not None
    assert candidate.name == "map_sub(pairwise(input))"
    assert candidate.run((7, 8, 12)) == (1, 4)


def test_held_out_and_property_evidence_are_independent():
    candidate = SynthesizedProgram(
        Expr("unique", (Expr("sort", (Expr("input"),)),)),
        training_cases=2,
        search_depth=2,
    )
    held_out = (SynthesisExample((5, 1, 5, 2), (1, 2, 5)),)
    evidence = IndependentSynthVerifier().verify(
        candidate, held_out, (permutation_invariant,)
    )
    assert evidence.accepted
    assert evidence.exact_passed == 1
    assert evidence.property_passed == 1


def test_properties_cannot_replace_exact_oracle():
    candidate = SynthesizedProgram(
        Expr("reverse", (Expr("input"),)),
        training_cases=1,
        search_depth=1,
    )
    evidence = IndependentSynthVerifier().verify(
        candidate, (), (lambda program: program.run((1, 2)) == (2, 1),)
    )
    assert not evidence.accepted
    assert evidence.reason == "no exact held-out cases"


def test_type_checker_rejects_invalid_program():
    try:
        evaluate(Expr("map_binary", ("sub", Expr("input"))), (1, 2))
    except ValueError as exc:
        assert "pairs" in str(exc)
    else:
        raise AssertionError("invalid typed program was accepted")