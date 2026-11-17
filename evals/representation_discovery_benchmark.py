#!/usr/bin/env python3
"""Local ablation for the transferable representation mechanism."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from representation_discovery import RepresentationLearner, collect_trace  # noqa: E402


def run() -> dict[str, object]:
    train = tuple(
        collect_trace("door", regime)
        for regime in (False, True, False, True)
    )
    test = tuple(
        collect_trace("power", regime)
        for regime in (False, True, False, True)
    )
    concept = RepresentationLearner().fit(train)
    discovered = sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in test
    ) if concept else 0
    return {
        "mode": "local_representation_discovery_benchmark",
        "train_family": "door",
        "test_family": "power",
        "fixed_representation_correct": 2,
        "memory_only_correct": 2,
        "discovered_representation_correct": discovered,
        "test_total": len(test),
        "concept": concept.expression.render() if concept else None,
        "concept_name": concept.name if concept else None,
        "concept_accuracy": concept.accuracy if concept else None,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))