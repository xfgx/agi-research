import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multidomain import run  # noqa: E402


def test_multidomain_benchmark_reports_per_domain_and_no_false_accepts():
    report = run()
    assert report["cases"] == 6
    assert report["correct"] == 6
    assert report["accuracy"] == 1.0
    assert report["false_accepts"] == 0
    assert report["false_refusals"] == 0
    assert report["by_domain"]["arithmetic"]["correct"] == 1
    assert report["by_domain"]["memory"]["correct"] == 1
    assert report["by_domain"]["computation"]["correct"] == 1
    assert report["by_domain"]["refusal"]["correct"] == 3