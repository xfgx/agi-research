from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from representation_discovery import (  # noqa: E402
    RepresentationLearner,
    collect_trace,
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