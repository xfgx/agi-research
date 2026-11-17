from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from representation_discovery import (  # noqa: E402
    RepresentationLearner,
    collect_composed_trace,
    collect_numeric_composed_trace,
    collect_trace,
    parse_concept,
    select_distinguishing_probe,
)


def test_discovered_regime_transfers_across_surface_families():
    train = tuple(
        collect_trace("door", regime)
        for regime in (False, True, False, True)
    )
    concept = RepresentationLearner().fit(train)
    assert concept is not None
    assert concept.name == "probe_outcome_regime"
    assert concept.accuracy == 1.0
    assert concept.choose_candidate(collect_trace("power", False).probe) == 1
    assert concept.choose_candidate(collect_trace("power", True).probe) == 0
    assert concept.choose_candidate(collect_trace("network", False).probe) == 1
    assert concept.choose_candidate(collect_trace("network", True).probe) == 0
    try:
        concept.choose_candidate(collect_trace("noisy_network", False).probe)
    except ValueError as exc:
        assert "ambiguous" in str(exc)
    else:
        raise AssertionError("ambiguous generic observation was accepted")


def test_fixed_surface_representation_does_not_transfer():
    train = tuple(collect_trace("door", regime) for regime in (False, True))
    concept = RepresentationLearner().fit(train)
    assert concept is not None
    # The discovered generic variable still transfers; a field-specific
    # lookup is deliberately not the selected minimum-complexity concept.
    assert concept.expression.kind == "any_boolean"


def test_distinguishing_probe_requires_disagreement():
    hypotheses = {
        "held": {"intervene": "blocked", "wait": "drift"},
        "free": {"intervene": "moved", "wait": "drift"},
    }
    assert select_distinguishing_probe(hypotheses) == "intervene"


def test_no_probe_is_reported_as_underdetermined():
    hypotheses = {
        "h1": {"intervene": "same"},
        "h2": {"intervene": "same"},
    }
    try:
        select_distinguishing_probe(hypotheses)
    except ValueError as exc:
        assert "distinguishing" in str(exc)
    else:
        raise AssertionError("underdetermined hypotheses were accepted")


def test_safe_parser_supports_bounded_composition_without_python_execution():
    expression = parse_concept(
        "and(event_is(probe, 'intervention'), last_boolean_value(probe))"
    )
    assert expression.render() == (
        "and(event_is(probe, 'intervention'), last_boolean_value(probe))"
    )
    assert expression.evaluate({"event": "intervention", "linked": True})
    assert not expression.evaluate({"event": "background", "linked": True})
    assert not expression.evaluate({"event": "intervention", "linked": False})
    try:
        parse_concept("__import__('os')")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported syntax was accepted")


def test_composed_concept_is_required_and_transfers_after_field_rename():
    training = tuple(
        collect_composed_trace("composed_network", event, value)
        for event, value in (
            ("background", False), ("background", True),
            ("intervention", False), ("intervention", True),
        )
    )
    concept = RepresentationLearner().fit(training)
    assert concept is not None
    assert concept.expression.kind == "and"
    assert concept.accuracy == 1.0
    test = tuple(
        collect_composed_trace("composed_power", event, value)
        for event, value in (
            ("background", False), ("background", True),
            ("intervention", False), ("intervention", True),
        )
    )
    assert sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in test
    ) == len(test)
def test_numeric_semantic_node_composes_and_transfers_after_field_rename():
    training = tuple(
        collect_numeric_composed_trace("composed_sensor", event, magnitude)
        for event, magnitude in (
            ("background", 0.0), ("background", 1.0),
            ("intervention", 0.0), ("intervention", 1.0),
        )
    )
    concept = RepresentationLearner().fit(training)
    assert concept is not None
    assert concept.expression.kind == "and"
    assert concept.accuracy == 1.0
    test = tuple(
        collect_numeric_composed_trace("composed_meter", event, magnitude)
        for event, magnitude in (
            ("background", 0.0), ("background", 1.0),
            ("intervention", 0.0), ("intervention", 1.0),
        )
    )
    assert sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in test
    ) == len(test)
    protocol_test = tuple(
        collect_numeric_composed_trace("composed_protocol", event, magnitude)
        for event, magnitude in (
            ("background", 0.0), ("background", 1.0),
            ("intervention", 0.0), ("intervention", 1.0),
        )
    )
    assert sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in protocol_test
    ) == len(protocol_test)
    analog_test = tuple(
        collect_numeric_composed_trace("composed_analog", event, magnitude)
        for event in ("background", "intervention")
        for magnitude in (-1.0, 1.0, 3.0)
    )
    assert sum(
        trace.candidate_outcomes[concept.choose_candidate(trace.probe)]
        for trace in analog_test
    ) == len(analog_test)


def test_numeric_parser_rejects_unbounded_or_non_numeric_syntax():
    expression = parse_concept(
        "and(event_is(probe, 'intervention'), last_number_gt(probe, 0.5))"
    )
    assert expression.evaluate({"event": "intervention", "level": 1.0})
    assert not expression.evaluate({"event": "background", "level": 1.0})
    for invalid in (
        "last_number_gt(probe, nan)",
        "last_number_gt(probe, 1e999)",
        "last_number_gt(probe, 0.5) trailing",
    ):
        try:
            parse_concept(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid numeric syntax was accepted")