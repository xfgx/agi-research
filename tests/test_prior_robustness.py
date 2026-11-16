from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from prior_robustness import out_of_prior  # noqa: E402
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


def test_out_of_prior_report_exposes_detection_and_silent_failure_metrics():
    for factory in (RelationalWorld, NumericDynamicsWorld, ProtocolWorld):
        report = out_of_prior(factory, declared_size=8)
        assert report["outside_episode_count"] == 8
        assert 0.0 <= report["out_of_prior_detected_rate"] <= 1.0
        assert "mean_confidence_before_stop" in report
        assert "mean_scored_nll_before_stop" in report