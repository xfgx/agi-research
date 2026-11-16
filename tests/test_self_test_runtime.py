from __future__ import annotations

from open_world_synthesis import SynthesisExample
from self_test_runtime import HypothesisTask, SelfTestProposal, SelfTestRuntime


def _task() -> HypothesisTask:
    return HypothesisTask(
        "delta",
        (SynthesisExample((1, 4, 9), (3, 5)), SynthesisExample((2, 5, 10, 11), (3, 5, 1))),
        (SynthesisExample((7, 8, 12), (1, 4)),),
        (-2, 3, 9),
        (5, 6),
    )


def test_admits_hypothesis_with_falsification_tests():
    result = SelfTestRuntime().admit(_task(), SelfTestProposal("map_sub(pairwise(input))", ((9, 1, 4), (0, 5, 2))))
    assert result.accepted is True
    assert result.tests_used == 2
    assert result.alternatives_separated > 0


def test_rejects_missing_or_invalid_self_tests():
    result = SelfTestRuntime().admit(_task(), SelfTestProposal("map_sub(pairwise(input))", ()))
    assert result.accepted is False
    assert result.reason == "tests_out_of_bounds"
