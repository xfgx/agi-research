import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from question_policy import QuestionPolicy  # noqa: E402
from version_space import VersionSpace  # noqa: E402


def alias_gate() -> VersionSpace:
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    return gate


def test_policy_asks_instead_of_guessing_on_aliased_hypotheses():
    decision = QuestionPolicy(alias_gate(), probe_domain=range(0, 4)).decide(
        "17 * 23"
    )
    assert decision.kind == "ask_probe"
    assert decision.value is None
    assert decision.probe is not None


def test_verified_probe_turns_uncertainty_into_an_answer():
    policy = QuestionPolicy(
        alias_gate(),
        probe_domain=range(0, 4),
        probe_answer=lambda probe: probe.operands[0] * probe.operands[1],
    )
    decision = policy.run_with_local_probe("17 * 23")
    assert decision.kind == "answer"
    assert decision.value == 391


def test_unknown_operator_abstains_without_inventing_a_question():
    decision = QuestionPolicy(alias_gate()).decide("17 / 23")
    assert decision.kind == "abstain"


def test_no_observable_probe_abstains_instead_of_looping():
    # The allowed domain contains only equal operands, so it cannot split the
    # aliased hypotheses. The user task remains ambiguous.
    decision = QuestionPolicy(
        alias_gate(), probe_domain=range(0, 1)
    ).decide("17 * 23")
    assert decision.kind == "abstain"
    assert "observable" in decision.reason


def test_stale_model_probe_is_not_applied():
    policy = QuestionPolicy(alias_gate(), probe_domain=range(0, 4))
    first = policy.decide("17 * 23")
    assert first.probe is not None
    policy.gate.observe("3 * 7", "3*7", 21)
    assert policy.apply_verified_probe(first.probe, 2) is False