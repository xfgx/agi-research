import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from prior_budget import run  # noqa: E402


def test_operator_only_gate_is_vulnerable_to_composition():
    result = run("minimal")
    assert result["false_admissions"] > 0


def test_residue_aware_gate_rejects_unseen_composition():
    result = run("full")
    assert result["false_admissions"] == 0
    assert result["saved"] > 0
    assert result["abstentions"] > 0


def test_prior_budget_is_explicit():
    assert run("none")["prior_chars"] == 0
    assert run("minimal")["prior_chars"] > 0
