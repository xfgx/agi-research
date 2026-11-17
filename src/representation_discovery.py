"""Causal representation discovery from indistinguishable histories.

This is a research mechanism, not a new trusted tool registry.  A learner sees
only public consequences from parallel probe traces.  It searches a tiny,
generic expression language for a variable that predicts which follow-up
action succeeds, then transfers that variable between worlds with different
surface actions and payload field names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ProbeTrace:
    """Public evidence from one probe and two observable follow-up attempts."""

    family: str
    initial: Mapping[str, object]
    probe: Mapping[str, object]
    candidate_outcomes: tuple[bool, bool]

    def __post_init__(self) -> None:
        if len(self.candidate_outcomes) != 2:
            raise ValueError("exactly two candidate outcomes are required")


@dataclass(frozen=True)
class ConceptExpr:
    """A small data-only representation language for newly discovered state."""

    kind: str
    field: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"any_boolean", "boolean_field"}:
            raise ValueError("unsupported concept expression")
        if self.kind == "boolean_field" and not self.field:
            raise ValueError("boolean_field requires a field")

    def render(self) -> str:
        if self.kind == "any_boolean":
            return "last_boolean_value(probe)"
        return f"last_boolean_field(probe, {self.field!r})"

    def evaluate(self, probe: Mapping[str, object]) -> bool:
        if self.kind == "any_boolean":
            values = [
                value for key, value in sorted(probe.items())
                if key != "event" and isinstance(value, bool)
            ]
            if len(values) != 1:
                raise ValueError("any_boolean is ambiguous for this observation")
            return values[0]
        value = probe.get(self.field)
        if not isinstance(value, bool):
            raise ValueError("concept field is not a boolean")
        return value


@dataclass(frozen=True)
class DiscoveredConcept:
    """A candidate variable and the learned action branch it controls."""

    expression: ConceptExpr
    true_candidate: int
    accuracy: float
    training_traces: int

    @property
    def name(self) -> str:
        return "probe_outcome_regime"

    def choose_candidate(self, probe: Mapping[str, object]) -> int:
        value = self.expression.evaluate(probe)
        return self.true_candidate if value else 1 - self.true_candidate


class RepresentationLearner:
    """Enumerate safe generic variables and retain only predictive ones."""

    def fit(self, traces: tuple[ProbeTrace, ...]) -> DiscoveredConcept | None:
        if not traces:
            raise ValueError("at least one trace is required")
        fields = sorted({
            key
            for trace in traces
            for key, value in trace.probe.items()
            if key != "event" and isinstance(value, bool)
        })
        expressions = [ConceptExpr("any_boolean")]
        expressions.extend(ConceptExpr("boolean_field", field) for field in fields)
        best: tuple[float, int, ConceptExpr] | None = None
        for expression in expressions:
            for true_candidate in (0, 1):
                correct = 0
                total = 0
                for trace in traces:
                    try:
                        value = expression.evaluate(trace.probe)
                    except ValueError:
                        continue
                    chosen = true_candidate if value else 1 - true_candidate
                    correct += int(trace.candidate_outcomes[chosen])
                    total += 1
                if total != len(traces):
                    continue
                score = correct / total
                # Prefer the generic expression on ties: it is the candidate
                # most likely to survive a surface-field rename.
                complexity = 0 if expression.kind == "any_boolean" else 1
                rank = (score, -complexity, -true_candidate)
                if best is None or rank > (best[0], -(
                    0 if best[2].kind == "any_boolean" else 1
                ), -best[1]):
                    best = (score, true_candidate, expression)
        if best is None:
            return None
        return DiscoveredConcept(
            expression=best[2],
            true_candidate=best[1],
            accuracy=best[0],
            training_traces=len(traces),
        )


@dataclass(frozen=True)
class HiddenRegimeWorld:
    """Two surface families sharing one hidden causal relation.

    Within a family both regimes expose the same initial observation.  The
    probe exposes a consequence bit; exactly one of two follow-up actions then
    succeeds.  The family changes action names and boolean payload field names,
    so a surface-specific lookup does not transfer.
    """

    family: str
    regime: bool

    def __post_init__(self) -> None:
        if self.family not in {"door", "power", "network", "noisy_network"}:
            raise ValueError("unknown family")

    @property
    def probe_action(self) -> str:
        if self.family == "door":
            return "pull_test"
        if self.family == "power":
            return "toggle_test"
        return "handshake_test"

    @property
    def candidates(self) -> tuple[str, str]:
        if self.family == "door":
            return ("open", "seal")
        if self.family == "power":
            return ("activate", "deactivate")
        return ("connect", "disconnect")

    def initial_observation(self) -> dict[str, object]:
        return {"event": "surface_state", "appearance": "unchanged"}

    def probe(self) -> dict[str, object]:
        if self.family == "door":
            field = "released"
        elif self.family == "power":
            field = "energized"
        else:
            field = "linked"
        result = {"event": "intervention", field: self.regime}
        if self.family == "noisy_network":
            result["interference"] = not self.regime
        return result

    def wait(self) -> dict[str, object]:
        """An uninformative action used by the random-experiment baseline."""

        return {"event": "tick", "noise": False}

    def follow_up(self, candidate: int) -> dict[str, object]:
        if candidate not in (0, 1):
            raise ValueError("candidate must be 0 or 1")
        return {
            "event": "follow_up",
            "accepted": candidate == (0 if self.regime else 1),
        }


def collect_trace(family: str, regime: bool) -> ProbeTrace:
    """Collect only consequences; the hidden regime is never in the trace."""

    world = HiddenRegimeWorld(family, regime)
    probe = world.probe()
    outcomes = tuple(
        HiddenRegimeWorld(family, regime).follow_up(candidate)["accepted"]
        for candidate in (0, 1)
    )
    return ProbeTrace(
        family=family,
        initial=world.initial_observation(),
        probe=probe,
        candidate_outcomes=outcomes,
    )


def select_distinguishing_probe(
    hypotheses: Mapping[str, Mapping[str, object]],
) -> str:
    """Select the cheapest action whose predicted consequences disagree."""

    if not hypotheses:
        raise ValueError("hypotheses must not be empty")
    action_names = sorted({
        action for hypothesis in hypotheses.values()
        for action in hypothesis
    })
    for action in action_names:
        predictions = {
            repr(hypothesis[action])
            for hypothesis in hypotheses.values()
            if action in hypothesis
        }
        if len(predictions) > 1:
            return action
    raise ValueError("no distinguishing probe exists")