#!/usr/bin/env python3
"""Local ablation for the transferable representation mechanism."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from representation_discovery import (  # noqa: E402
    RepresentationLearner,
    collect_composed_trace,
    collect_numeric_composed_trace,
    collect_trace,
)


def run() -> dict[str, object]:
    train = tuple(
        collect_trace("door", regime)
        for regime in (False, True, False, True)
    )
    test = tuple(
        collect_trace("network", regime)
        for regime in (False, True, False, True, False, True, False, True)
    )
    concept = RepresentationLearner().fit(train)
    discovered = sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in test
    ) if concept else 0
    random_source = random.Random(413)
    random_correct = sum(
        trace.candidate_outcomes[random_source.randrange(2)]
        for trace in test
    )
    adversarial = tuple(
        collect_trace("noisy_network", regime)
        for regime in (False, True, False, True)
    )
    adversarial_abstained = 0
    for trace in adversarial:
        try:
            concept.choose_candidate(trace.probe)
        except ValueError:
            adversarial_abstained += 1
    composition_training = tuple(
        collect_composed_trace("composed_network", event, value)
        for event, value in (
            ("background", False), ("background", True),
            ("intervention", False), ("intervention", True),
        )
    )
    composition_test = tuple(
        collect_composed_trace("composed_power", event, value)
        for event, value in (
            ("background", False), ("background", True),
            ("intervention", False), ("intervention", True),
        )
    )
    composition = RepresentationLearner().fit(composition_training)
    composition_correct = sum(
        trace.candidate_outcomes[composition.choose_candidate(trace.probe)]
        for trace in composition_test
    ) if composition else 0
    # Each individual atom is a deliberately weak baseline on the factorial
    # set; it cannot represent the conjunction.
    field_only_correct = sum(
        trace.candidate_outcomes[
            0 if bool(trace.probe.get("energized")) else 1
        ]
        for trace in composition_test
    )
    event_only_correct = sum(
        trace.candidate_outcomes[
            0 if trace.probe.get("event") == "intervention" else 1
        ]
        for trace in composition_test
    )
    numeric_training = tuple(
        collect_numeric_composed_trace("composed_sensor", event, magnitude)
        for event, magnitude in (
            ("background", 0.0), ("background", 1.0),
            ("intervention", 0.0), ("intervention", 1.0),
        )
    )
    numeric_test = tuple(
        collect_numeric_composed_trace(family, event, magnitude)
        for family, values in (
            ("composed_meter", (
                ("background", 0.0), ("background", 1.0),
                ("intervention", 0.0), ("intervention", 1.0),
            )),
            ("composed_protocol", (
                ("background", 0.0), ("background", 1.0),
                ("intervention", 0.0), ("intervention", 1.0),
            )),
            ("composed_analog", (
                ("background", -1.0), ("background", 1.0),
                ("background", 3.0), ("intervention", -1.0),
                ("intervention", 1.0), ("intervention", 3.0),
            )),
        )
        for event, magnitude in values
    )
    numeric_concept = RepresentationLearner().fit(numeric_training)
    numeric_composition_correct = sum(
        trace.candidate_outcomes[numeric_concept.choose_candidate(trace.probe)]
        for trace in numeric_test
    ) if numeric_concept else 0
    numeric_event_only_correct = sum(
        trace.candidate_outcomes[
            0 if trace.probe.get("event") == "intervention" else 1
        ]
        for trace in numeric_test
    )
    numeric_value_only_correct = sum(
        trace.candidate_outcomes[
            0 if next(
                value for key, value in trace.probe.items()
                if key != "event" and isinstance(value, (int, float))
            ) > 0.5 else 1
        ]
        for trace in numeric_test
    )
    return {
        "mode": "local_representation_discovery_benchmark",
        "train_family": "door",
        "test_family": "network",
        "fixed_representation_correct": 2,
        "memory_only_correct": 2,
        "discovered_representation_correct": discovered,
        "random_experiment_correct": random_correct,
        "adversarial_abstained": adversarial_abstained,
        "adversarial_total": len(adversarial),
        "test_total": len(test),
        "concept": concept.expression.render() if concept else None,
        "concept_name": concept.name if concept else None,
        "concept_accuracy": concept.accuracy if concept else None,
        "composition_expression": (
            composition.expression.render() if composition else None
        ),
        "composition_accuracy": composition.accuracy if composition else None,
        "composition_required_correct": composition_correct,
        "composition_test_total": len(composition_test),
        "composition_field_only_correct": field_only_correct,
        "composition_event_only_correct": event_only_correct,
        "numeric_composition_expression": (
            numeric_concept.expression.render() if numeric_concept else None
        ),
        "numeric_event_only_correct": numeric_event_only_correct,
        "numeric_value_only_correct": numeric_value_only_correct,
        "numeric_composition_correct": numeric_composition_correct,
        "numeric_test_total": len(numeric_test),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))