import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from active_evidence import probe_entropy, select_probe  # noqa: E402
from version_space import VersionSpace  # noqa: E402


def test_selector_finds_a_probe_that_breaks_aliased_prefix():
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)

    probe = select_probe(gate, "*", operand_domain=range(0, 4))

    assert probe is not None
    assert probe.disagreement >= 3
    assert probe.expected_remaining < 4
    assert probe_entropy(probe) > 1.0
    assert probe.operands[0] != probe.operands[1]


def test_selector_does_not_chase_unobservable_commutativity():
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    gate.observe("3 * 7", "3*7", 21)

    assert select_probe(gate, "*", operand_domain=range(-3, 4)) is None


def test_selector_abstains_for_unknown_operator_or_empty_space():
    gate = VersionSpace()
    assert select_probe(gate, "+") is None


def test_probe_outcomes_are_sufficient_to_update_the_gate():
    gate = VersionSpace()
    gate.observe("5 * 5", "5*5", 25)
    gate.observe("9 * 9", "9*9", 81)
    probe = select_probe(gate, "*", operand_domain=range(0, 4))
    assert probe is not None

    # Ask the selected question in the local arithmetic world.  The answer
    # represents an observed trace and is fed through the same update path.
    answer = probe.operands[0] * probe.operands[1]
    gate.observe(probe.task, probe.task.replace(" ", ""), answer)
    assert len(gate.spaces["*"]) < 4