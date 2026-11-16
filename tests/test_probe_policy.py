from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from phase1_probe_policy import run_probe_policy


def test_structured_collection_is_measured_separately_from_random_collection():
    report = run_probe_policy()
    assert set(report["worlds"]) == {"relational", "numeric_dynamics", "protocol"}
    # The structured collection is a diagnostic, not a capability claim. Its
    # result remains empirical and is not assumed to pass in any world.
    assert isinstance(
        report["worlds"]["numeric_dynamics"]["history_beats_action_only"], bool
    )
    assert isinstance(report["worlds"]["protocol"]["history_beats_action_only"], bool)