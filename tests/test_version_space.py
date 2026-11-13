import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from version_space import VersionSpace  # noqa: E402


def trained() -> VersionSpace:
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    gate.observe("3 * 7", "3*7", 21)
    return gate


def test_same_operator_is_accepted_after_identifying_trace():
    result = trained().predict("17 * 23")
    assert result.value == 391
    assert result.reason == "unanimous scoped hypothesis"


def test_symbolic_new_operator_abstains():
    result = trained().predict("17 + 23")
    assert result.value is None
    assert result.reason == "operator has no surviving hypotheses"


def test_worded_new_operator_abstains():
    result = trained().predict("add 17 and 23")
    assert result.value is None


def test_unknown_operator_abstains_instead_of_assuming_scope():
    result = trained().predict("calculate 17 by 23")
    assert result.value is None
    assert result.reason == "operator not recognized"


def test_aliased_prefix_abstains_before_identifying_trace():
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    result = gate.predict("17 * 23")
    assert result.value is None
    assert result.reason == "surviving hypotheses disagree"
