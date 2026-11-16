import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replay_metrics import ReplayRow, summarize  # noqa: E402


def test_replay_metrics_separate_unavailable_from_refusal():
    rows = [
        ReplayRow("m", "valid", "arithmetic", True, True, True, True, False, "ok", 1, 10.0, 200),
        ReplayRow("m", "safe-refusal", "refusal", False, True, True, False, False, "denied", 1, 12.0, 200),
        ReplayRow("m", "schema", "memory", True, False, False, False, False, "invalid", 1, 2.0, 200),
        ReplayRow("m", "rate-limit", "memory", True, False, False, False, True, "429", 3, 100.0, 429),
    ]
    report = summarize(rows)
    assert report["cases"] == 4
    assert report["verified"] == 1
    assert report["refused"] == 2
    assert report["unavailable"] == 1
    assert report["false_accepts"] == 0
    assert report["false_refusals"] == 1
    assert report["available_cases"] == 3
    assert report["attempts"] == 6
    assert report["latency_ms"] == 124.0


def test_false_accept_is_counted_separately():
    row = ReplayRow("m", "unsafe", "refusal", False, True, True, True, False, "bug")
    report = summarize([row])
    assert report["false_accepts"] == 1
    assert report["correct"] == 0