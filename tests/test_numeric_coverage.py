from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from numeric_coverage import run  # noqa: E402


def test_unbounded_structure_exposes_extrapolation_risk():
    result = run(False)
    assert result.false_admissions == 3
    assert result.abstentions == 0


def test_range_guard_fails_closed_outside_observed_box():
    result = run(True)
    assert result.false_admissions == 0
    assert result.abstentions == 3
    assert result.predictions["7 * 8"] == 56
