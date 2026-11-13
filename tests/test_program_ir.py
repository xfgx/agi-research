import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program_ir import StructuredSkillGate, expression_program, task_program  # noqa: E402


def trained():
    gate = StructuredSkillGate()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    gate.observe("3 * 7", "3*7", 21)
    return gate


def test_same_structure_survives_paraphrase():
    value, reason = trained().predict("compute 4 times 11")
    assert value == 44
    assert reason == "observed program structure"


def test_composition_is_not_same_program():
    value, reason = trained().predict("compute 4 times 11 then halve it")
    assert value is None
    assert reason == "program structure not observed"


def test_squared_is_not_same_program():
    value, _ = trained().predict("compute 4 times 11 squared")
    assert value is None


def test_cross_domain_is_not_same_program():
    value, _ = trained().predict("add 17 and 23")
    assert value is None


def test_expression_binding_is_positional_for_equal_literals():
    assert expression_program("5*5").render() == "mul(p0,p1)"


def test_unknown_language_abstains():
    assert task_program("calculate 17 by 23") is None


def test_range_policy_abstains_outside_observed_numeric_domain():
    gate = StructuredSkillGate(policy="structure_plus_range")
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    gate.observe("3 * 7", "3*7", 21)
    assert gate.predict("7 * 8")[0] == 56
    value, reason = gate.predict("17 * 23")
    assert value is None
    assert reason == "numeric coverage outside observed range"


def test_unknown_coverage_policy_fails_at_construction():
    try:
        StructuredSkillGate(policy="permissive_guessing")
    except ValueError as exc:
        assert "unknown coverage policy" in str(exc)
    else:
        raise AssertionError("unknown coverage policy was accepted")


def test_fractional_division_does_not_crash_or_truncate():
    gate = StructuredSkillGate()
    gate.observe("5 / 2", "5/2", "2.5")
    value, reason = gate.predict("10 / 4")
    assert value == 2.5
    assert reason == "observed program structure"
