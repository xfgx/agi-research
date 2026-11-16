import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from family_question_policy import FamilyQuestionPolicy  # noqa: E402
from family_space import FamilyVersionSpace  # noqa: E402


def test_list_family_asks_then_learns_sorting():
    space = FamilyVersionSpace()
    for value in ([1, 2, 3], [2, 3, 4]):
        space.observe("list_order", value, sorted(value))
    policy = FamilyQuestionPolicy(space)
    decision = policy.decide("list_order", [3, 1, 2])
    assert decision.kind == "ask_probe"
    assert decision.probe is not None
    answer = sorted(decision.probe.value)
    assert policy.apply_verified_probe(decision.probe, answer)
    assert policy.decide("list_order", [3, 1, 2]).value == [1, 2, 3]


def test_string_family_handles_reverse_without_arithmetic():
    space = FamilyVersionSpace()
    for value in ("aba", "level"):
        space.observe("string_transform", value, value[::-1])
    policy = FamilyQuestionPolicy(space)
    decision = policy.decide("string_transform", "cab")
    assert decision.kind == "ask_probe"
    assert decision.probe is not None
    assert policy.apply_verified_probe(
        decision.probe, decision.probe.value[::-1]
    )
    assert policy.decide("string_transform", "drawer").value == "reward"


def test_unknown_family_abstains():
    decision = FamilyQuestionPolicy(FamilyVersionSpace()).decide(
        "unknown", "x"
    )
    assert decision.kind == "abstain"


def test_stale_family_probe_is_rejected():
    space = FamilyVersionSpace()
    space.observe("list_order", [1, 2, 3], [1, 2, 3])
    space.observe("list_order", [2, 3, 4], [2, 3, 4])
    policy = FamilyQuestionPolicy(space)
    decision = policy.decide("list_order", [3, 1, 2])
    assert decision.probe is not None
    space.observe("list_order", [4, 5, 6], [4, 5, 6])
    assert policy.apply_verified_probe(decision.probe, [1, 2, 3]) is False