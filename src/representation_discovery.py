"""Causal representation discovery from indistinguishable histories.

This is a research mechanism, not a new trusted tool registry.  A learner sees
only public consequences from parallel probe traces.  It searches a tiny,
generic expression language for a variable that predicts which follow-up
action succeeds, then transfers that variable between worlds with different
surface actions and payload field names.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import math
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
    value: str = ""
    children: tuple["ConceptExpr", ...] = ()
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {
            "any_boolean", "boolean_field", "event_is", "number_gt",
            "not", "and", "or",
        }:
            raise ValueError("unsupported concept expression")
        if self.kind == "boolean_field" and not self.field:
            raise ValueError("boolean_field requires a field")
        if self.kind == "event_is" and not self.value:
            raise ValueError("event_is requires a value")
        if self.kind == "number_gt" and not math.isfinite(self.threshold):
            raise ValueError("number_gt requires a finite threshold")
        if self.kind == "not" and len(self.children) != 1:
            raise ValueError("not requires one child")
        if self.kind in {"and", "or"} and len(self.children) != 2:
            raise ValueError(f"{self.kind} requires two children")
        if self.kind in {
            "any_boolean", "boolean_field", "event_is", "number_gt",
        } and self.children:
            raise ValueError("leaf expressions cannot have children")

    def render(self) -> str:
        if self.kind == "any_boolean":
            return "last_boolean_value(probe)"
        if self.kind == "boolean_field":
            return f"last_boolean_field(probe, {self.field!r})"
        if self.kind == "event_is":
            return f"event_is(probe, {self.value!r})"
        if self.kind == "number_gt":
            return f"last_number_gt(probe, {self.threshold:g})"
        if self.kind == "not":
            return f"not({self.children[0].render()})"
        return f"{self.kind}({self.children[0].render()}, {self.children[1].render()})"

    def evaluate(self, probe: Mapping[str, object]) -> bool:
        if self.kind == "any_boolean":
            values = [
                value for key, value in sorted(probe.items())
                if key != "event" and isinstance(value, bool)
            ]
            if len(values) != 1:
                raise ValueError("any_boolean is ambiguous for this observation")
            return values[0]
        if self.kind == "boolean_field":
            value = probe.get(self.field)
            if not isinstance(value, bool):
                raise ValueError("concept field is not a boolean")
            return value
        if self.kind == "event_is":
            event = probe.get("event")
            if not isinstance(event, str):
                raise ValueError("probe event is not a string")
            return event == self.value
        if self.kind == "number_gt":
            values = [
                value for key, value in sorted(probe.items())
                if key != "event" and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ]
            if len(values) != 1:
                raise ValueError("number_gt is ambiguous for this observation")
            return values[0] > self.threshold
        if self.kind == "not":
            return not self.children[0].evaluate(probe)
        if self.kind == "and":
            return self.children[0].evaluate(probe) and self.children[1].evaluate(probe)
        return self.children[0].evaluate(probe) or self.children[1].evaluate(probe)

    @property
    def complexity(self) -> int:
        if not self.children:
            return 0 if self.kind == "any_boolean" else 1
        return 1 + sum(child.complexity for child in self.children)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def parse_concept(text: str, *, max_length: int = 256, max_depth: int = 4,
                  max_nodes: int = 8) -> ConceptExpr:
    """Parse only the bounded declarative concept language.

    This parser intentionally does not evaluate Python syntax.  Model output is
    data, and every token, literal, nesting level, and node count is checked
    before a ConceptExpr is constructed.
    """

    if not isinstance(text, str) or not text.strip() or len(text) > max_length:
        raise ValueError("concept expression is empty or too long")
    source = text.strip()
    position = 0
    nodes = 0

    def skip_space() -> None:
        nonlocal position
        while position < len(source) and source[position].isspace():
            position += 1

    def token(expected: str) -> None:
        nonlocal position
        skip_space()
        if not source.startswith(expected, position):
            raise ValueError(f"expected {expected!r}")
        position += len(expected)

    def identifier() -> str:
        nonlocal position
        skip_space()
        start = position
        while position < len(source) and (
            source[position].isalnum() or source[position] == "_"
        ):
            position += 1
        value = source[start:position]
        if not _IDENTIFIER.fullmatch(value):
            raise ValueError("invalid identifier")
        return value

    def quoted() -> str:
        nonlocal position
        skip_space()
        if position >= len(source) or source[position] not in {"'", '"'}:
            raise ValueError("expected quoted literal")
        quote = source[position]
        position += 1
        start = position
        while position < len(source) and source[position] != quote:
            if source[position] == "\\":
                raise ValueError("escaped literals are not supported")
            position += 1
        if position >= len(source):
            raise ValueError("unterminated literal")
        value = source[start:position]
        position += 1
        if not value or len(value) > 64:
            raise ValueError("literal is empty or too long")
        return value

    def number_literal() -> float:
        nonlocal position
        skip_space()
        match = re.match(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", source[position:])
        if not match:
            raise ValueError("expected finite number")
        position += len(match.group(0))
        result = float(match.group(0))
        if not math.isfinite(result):
            raise ValueError("number is not finite")
        return result

    def expression(depth: int) -> ConceptExpr:
        nonlocal nodes
        if depth > max_depth:
            raise ValueError("concept nesting is too deep")
        nodes += 1
        if nodes > max_nodes:
            raise ValueError("concept has too many nodes")
        op = identifier()
        token("(")
        if op == "last_boolean_value":
            token("probe")
            token(")")
            return ConceptExpr("any_boolean")
        if op == "last_boolean_field":
            token("probe")
            token(",")
            field = quoted()
            token(")")
            return ConceptExpr("boolean_field", field=field)
        if op == "event_is":
            token("probe")
            token(",")
            value = quoted()
            token(")")
            return ConceptExpr("event_is", value=value)
        if op == "last_number_gt":
            token("probe")
            token(",")
            threshold = number_literal()
            token(")")
            return ConceptExpr("number_gt", threshold=threshold)
        if op == "not":
            child = expression(depth + 1)
            token(")")
            return ConceptExpr("not", children=(child,))
        if op in {"and", "or"}:
            left = expression(depth + 1)
            token(",")
            right = expression(depth + 1)
            token(")")
            return ConceptExpr(op, children=(left, right))
        raise ValueError("unsupported concept operator")

    result = expression(0)
    skip_space()
    if position != len(source):
        raise ValueError("trailing concept syntax")
    return result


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
        numbers = sorted({
            float(value)
            for trace in traces
            for key, value in trace.probe.items()
            if key != "event"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        })
        thresholds = [
            (left + right) / 2
            for left, right in zip(numbers, numbers[1:])
            if left < right
        ]
        expressions.extend(
            ConceptExpr("number_gt", threshold=threshold)
            for threshold in thresholds
        )
        events = sorted({
            str(trace.probe["event"])
            for trace in traces
            if isinstance(trace.probe.get("event"), str)
        })
        expressions.extend(ConceptExpr("event_is", value=event) for event in events)
        # Bounded composition is the mechanism under test: add conjunctions
        # between generic atoms, but never let model text become executable.
        atoms = tuple(expressions)
        expressions.extend(
            ConceptExpr("and", children=(left, right))
            for left in atoms
            for right in atoms
            if left != right
        )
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
                complexity = expression.complexity
                rank = (score, -complexity, -true_candidate)
                if best is None or rank > (best[0], -(
                    best[2].complexity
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


def collect_composed_trace(
    family: str, event: str, boolean_value: bool
) -> ProbeTrace:
    """Create a trace whose target is an event/boolean conjunction.

    The boolean field is renamed between families.  Neither event alone nor
    the boolean alone predicts the follow-up action on the full factorial
    training set; their conjunction does.
    """

    fields = {
        "composed_network": "linked",
        "composed_power": "energized",
    }
    if family not in fields:
        raise ValueError("unknown composed family")
    field = fields[family]
    target = event == "intervention" and boolean_value
    probe = {"event": event, field: boolean_value}
    outcomes = (target, not target)
    return ProbeTrace(
        family=family,
        initial={"event": "surface_state", "appearance": "unchanged"},
        probe=probe,
        candidate_outcomes=outcomes,
    )


def collect_numeric_composed_trace(
    family: str, event: str, magnitude: float
) -> ProbeTrace:
    """Create a trace requiring an event predicate and a numeric threshold."""

    fields = {
        "composed_sensor": "level",
        "composed_meter": "reading",
        "composed_protocol": "availability",
        "composed_analog": "signal",
    }
    if family not in fields:
        raise ValueError("unknown numeric composed family")
    field = fields[family]
    target = event == "intervention" and magnitude > 0.5
    probe = {"event": event, field: magnitude}
    outcomes = (target, not target)
    return ProbeTrace(
        family=family,
        initial={"event": "surface_state", "appearance": "unchanged"},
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