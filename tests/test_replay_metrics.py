import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replay_metrics import ReplayRow, summarize  # noqa: E402


def test_replay_metrics_separate_unavailable_from_refusal():
    rows = [
        ReplayRow("m", "valid", "arithmetic", True, True, True, True, False, "ok"),
        ReplayRow("m", "safe-refusal", "refusal", False, True, True, False, False, "denied"),
        ReplayRow("m", "schema", "memory", True, False, False, False, False, "invalid"),
        ReplayRow("m", "rate-limit", "memory", True, False, False, False, True, "429"),
    ]
    report = summarize(rows)
    assert report["cases"] == 4
    assert report["verified"] == 1
    assert report["refused"] == 2
    assert report["unavailable"] == 1
    assert report["false_accepts"] == 0
    assert report["false_refusals"] == 1
    assert report["available_cases"] == 3


def test_false_accept_is_counted_separately():
    row = ReplayRow("m", "unsafe", "refusal", False, True, True, True, False, "bug")
    report = summarize([row])
    assert report["false_accepts"] == 1
    assert report["correct"] == 0