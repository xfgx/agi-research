"""Conservative version-space gate for small arithmetic skills.

The gate keeps all binary slot bindings consistent with observed traces and
returns an answer only when every surviving hypothesis agrees. Applicability is
scoped by an operator learned from executed traces; an unknown or unrecognized
operator causes abstention instead of assuming that the skill applies.

This module is intentionally narrow. It is a regression/evaluation component,
not a general program synthesizer.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

_NUMBER = re.compile(r"(?<![A-Za-z])-?\d+")
_SYMBOL = re.compile(r"[+*/%]")
_WORD_OPERATORS = (
    ("times", "*"),
    ("multiplied", "*"),
    ("multiply", "*"),
    ("plus", "+"),
    ("add", "+"),
    ("minus", "-"),
    ("subtract", "-"),
    ("divided", "/"),
    ("divide", "/"),
)


@dataclass(frozen=True)
class Hypothesis:
    operator: str
    slots: tuple[int, ...]


@dataclass
class Prediction:
    value: int | None
    reason: str
    hypotheses: tuple[Hypothesis, ...] = ()


def numbers(text: str) -> list[int]:
    return [int(value) for value in _NUMBER.findall(text)]


def detect_operator(text: str) -> str | None:
    """Return a normalized operator marker, or None if the input is unknown."""
    normalized = text.lower().replace("×", "*").replace("÷", "/")
    match = _SYMBOL.search(normalized)
    if match:
        return match.group(0)
    for word, operator in _WORD_OPERATORS:
        if re.search(rf"\b{re.escape(word)}\b", normalized):
            return operator
    return None


def apply_hypothesis(hypothesis: Hypothesis, values: list[int]) -> int | None:
    if len(values) != len(hypothesis.slots):
        return None
    left, right = (values[index] for index in hypothesis.slots)
    if hypothesis.operator == "+":
        return left + right
    if hypothesis.operator == "-":
        return left - right
    if hypothesis.operator == "*":
        return left * right
    if hypothesis.operator == "/":
        return None if right == 0 else left // right
    if hypothesis.operator == "%":
        return None if right == 0 else left % right
    return None


# Keep the old private name for callers written before the public helper was
# added.  The active-evidence module uses the public name so that probe
# selection does not need to duplicate arithmetic semantics.
_apply = apply_hypothesis


def _binary_hypotheses(operator: str) -> set[Hypothesis]:
    return {
        Hypothesis(operator, slots)
        for slots in itertools.product(range(2), repeat=2)
    }


@dataclass
class VersionSpace:
    """Operator-scoped, unanimity-based skill gate.

    Each operator has its own hypothesis set. Observations update only that
    operator's set, so seeing addition does not accidentally eliminate or
    authorize multiplication hypotheses.
    """

    spaces: dict[str, set[Hypothesis]] = field(default_factory=dict)
    observed_operators: set[str] = field(default_factory=set)
    abstentions: int = 0

    def observe(self, task: str, expression: str, answer: str | int) -> None:
        operator = detect_operator(expression)
        values = numbers(task)
        if operator is None or len(values) != 2:
            return
        expected = int(answer)
        candidates = self.spaces.setdefault(operator, _binary_hypotheses(operator))
        self.spaces[operator] = {
            hypothesis
            for hypothesis in candidates
            if _apply(hypothesis, values) == expected
        }
        self.observed_operators.add(operator)

    def predict(self, task: str) -> Prediction:
        operator = detect_operator(task)
        if operator is None:
            self.abstentions += 1
            return Prediction(None, "operator not recognized")
        hypotheses = self.spaces.get(operator, set())
        if not hypotheses:
            self.abstentions += 1
            return Prediction(None, "operator has no surviving hypotheses")
        values = numbers(task)
        if len(values) != 2:
            self.abstentions += 1
            return Prediction(None, "expected exactly two operands")
        predictions = {_apply(hypothesis, values) for hypothesis in hypotheses}
        if len(predictions) != 1 or None in predictions:
            self.abstentions += 1
            return Prediction(
                None,
                "surviving hypotheses disagree",
                tuple(sorted(hypotheses, key=lambda item: item.slots)),
            )
        return Prediction(
            next(iter(predictions)),
            "unanimous scoped hypothesis",
            tuple(sorted(hypotheses, key=lambda item: item.slots)),
        )
