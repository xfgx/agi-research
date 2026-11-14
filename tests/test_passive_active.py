import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from passive_active import one_trial, run  # noqa: E402


def test_active_arm_beats_aliased_passive_arm_at_equal_budget():
    result = one_trial()
    assert result["budget_each"] == 3
    assert result["passive"]["correct"] == 0
    assert result["passive"]["abstentions"] == result["passive"]["cases"]
    assert result["passive"]["false_accepts"] == 0
    assert result["active"]["correct"] == result["active"]["cases"] - 1
    assert result["active"]["false_accepts"] == 0


def test_repeated_comparison_is_deterministic_and_fail_closed():
    result = run(repetitions=10, seed=3)
    assert result["budget_each"] == 3
    assert result["active"]["false_accepts"] == 0
    assert result["passive"]["false_accepts"] == 0
    assert result["active"]["correct"] == 120
    assert result["passive"]["correct"] == 0