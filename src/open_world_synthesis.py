"""Bounded open-world program synthesis over a small typed algebra.

This module deliberately does not add a name to the tool registry for every
new capability.  It searches for a declarative program in a generic algebra
(``pairwise``, ``map_binary``, ``sort``, ``unique``, ...), evaluates that
program in a small interpreter, and admits it only after independent tests.

It is research infrastructure, not an AGI claim.  The DSL is finite and
bounded; the important distinction from the older module compiler is that a
new capability is represented by a newly synthesized program, not by a
pre-registered operation ID.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Iterable


class SynthesisError(ValueError):
    """Raised for malformed or unsafe synthesized programs."""


Value = int | tuple[int, ...] | tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Expr:
    """A serializable expression node in the synthesis DSL."""

    kind: str
    args: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {
            "input", "sort", "reverse", "unique", "pairwise",
            "map_binary", "filter_sign", "take",
        }:
            raise SynthesisError(f"unknown DSL node: {self.kind}")

    def render(self) -> str:
        if self.kind == "input":
            return "input"
        if self.kind in {"sort", "reverse", "unique", "pairwise", "filter_sign"}:
            return f"{self.kind}({self.args[0].render()})"
        if self.kind == "map_binary":
            return f"map_{self.args[0]}({self.args[1].render()})"
        if self.kind == "take":
            return f"take_{self.args[0]}({self.args[1].render()})"
        raise AssertionError(self.kind)


def _sequence(value: Value) -> tuple[int, ...]:
    if not isinstance(value, tuple) or any(not isinstance(item, int) for item in value):
        raise SynthesisError("expected an integer sequence")
    return value


def _pairs(value: Value) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, tuple) or any(
        not isinstance(item, tuple)
        or len(item) != 2
        or any(not isinstance(number, int) for number in item)
        for item in value
    ):
        raise SynthesisError("expected a pair sequence")
    return value


def infer_type(expr: Expr) -> str:
    """Infer one of the DSL's closed types without executing the expression."""

    if expr.kind == "input":
        return "ints"
    child_type = infer_type(expr.args[-1])
    if expr.kind in {"sort", "reverse", "unique", "filter_sign", "take"}:
        if child_type != "ints":
            raise SynthesisError(f"{expr.kind} requires ints, got {child_type}")
        return "ints"
    if expr.kind == "pairwise":
        if child_type != "ints":
            raise SynthesisError(f"pairwise requires ints, got {child_type}")
        return "pairs"
    if expr.kind == "map_binary":
        if expr.args[0] not in {"add", "sub"}:
            raise SynthesisError("map_binary supports only add/sub")
        if child_type != "pairs":
            raise SynthesisError(f"map_binary requires pairs, got {child_type}")
        return "ints"
    raise AssertionError(expr.kind)


def evaluate(expr: Expr, values: Iterable[int], *, max_items: int = 256) -> tuple[int, ...]:
    """Evaluate a typed expression with bounded work and no dynamic code."""

    initial = tuple(values)
    if len(initial) > max_items or any(not isinstance(item, int) for item in initial):
        raise SynthesisError("input exceeds the bounded integer-sequence contract")
    infer_type(expr)

    def run(node: Expr) -> Value:
        if node.kind == "input":
            return initial
        child = run(node.args[-1])
        if node.kind == "sort":
            return tuple(sorted(_sequence(child)))
        if node.kind == "reverse":
            return tuple(reversed(_sequence(child)))
        if node.kind == "unique":
            return tuple(dict.fromkeys(_sequence(child)))
        if node.kind == "filter_sign":
            return tuple(item for item in _sequence(child) if item >= 0)
        if node.kind == "take":
            count = node.args[0]
            if not isinstance(count, int) or not 0 <= count <= max_items:
                raise SynthesisError("take count is out of bounds")
            return _sequence(child)[:count]
        if node.kind == "pairwise":
            sequence = _sequence(child)
            return tuple(zip(sequence, sequence[1:]))
        if node.kind == "map_binary":
            operation = node.args[0]
            pairs = _pairs(child)
            if operation == "add":
                return tuple(left + right for left, right in pairs)
            if operation == "sub":
                # Forward difference: next element minus current element.
                return tuple(right - left for left, right in pairs)
            raise SynthesisError("unsupported binary operation")
        raise AssertionError(node.kind)

    result = run(expr)
    if not isinstance(result, tuple) or len(result) > max_items:
        raise SynthesisError("result exceeds the bounded sequence contract")
    return _sequence(result)


def parse_expression(text: str, *, max_length: int = 512) -> Expr:
    """Parse the model's expression proposal without using ``eval``."""

    if not isinstance(text, str) or not text.strip() or len(text) > max_length:
        raise SynthesisError("expression is empty or exceeds its bound")
    source = text.strip()
    if source == "input":
        return Expr("input")
    if source.startswith("take_"):
        marker = source.find("(")
        if marker <= len("take_") or not source.endswith(")"):
            raise SynthesisError("malformed take expression")
        raw_count = source[len("take_"):marker]
        if not raw_count.isdigit():
            raise SynthesisError("take count must be a decimal integer")
        return Expr("take", (int(raw_count), parse_expression(source[marker + 1:-1])))
    for name, kind in (
        ("sort", "sort"),
        ("reverse", "reverse"),
        ("unique", "unique"),
        ("pairwise", "pairwise"),
        ("filter_sign", "filter_sign"),
        ("map_add", "map_binary"),
        ("map_sub", "map_binary"),
    ):
        prefix = name + "("
        if source.startswith(prefix) and source.endswith(")"):
            child = parse_expression(source[len(prefix):-1])
            if kind == "map_binary":
                return Expr(kind, ("add" if name == "map_add" else "sub", child))
            return Expr(kind, (child,))
    raise SynthesisError("expression uses an unsupported DSL form")


@dataclass(frozen=True)
class SynthesisExample:
    input_values: tuple[int, ...]
    expected_output: tuple[int, ...]


@dataclass(frozen=True)
class SynthesizedProgram:
    expression: Expr
    training_cases: int
    search_depth: int

    @property
    def name(self) -> str:
        return self.expression.render()

    def run(self, values: Iterable[int]) -> tuple[int, ...]:
        return evaluate(self.expression, values)


def _children(expressions: tuple[Expr, ...], depth: int) -> tuple[Expr, ...]:
    if depth <= 0:
        return (Expr("input"),)
    previous = _children(expressions, depth - 1)
    generated: list[Expr] = list(previous)
    for child in previous:
        generated.extend(
            Expr(kind, (child,))
            for kind in ("sort", "reverse", "unique", "pairwise", "filter_sign")
        )
        generated.extend(Expr("take", (count, child)) for count in (0, 1, 2, 3))
    for child in previous:
        if infer_type(child) == "pairs":
            generated.extend(
                Expr("map_binary", (operation, child))
                for operation in ("add", "sub")
            )
    # Preserve first occurrence and keep the search deterministic.
    unique: dict[str, Expr] = {}
    for candidate in generated:
        try:
            infer_type(candidate)
        except SynthesisError:
            continue
        unique.setdefault(candidate.render(), candidate)
    return tuple(unique.values())


class ProgramSynthesizer:
    """Enumerate generic typed programs, never task-specific operation names."""

    def __init__(self, max_depth: int = 4, max_candidates: int = 20_000):
        if not 1 <= max_depth <= 6:
            raise ValueError("max_depth must be between 1 and 6")
        if not 1 <= max_candidates <= 100_000:
            raise ValueError("max_candidates must be between 1 and 100000")
        self.max_depth = max_depth
        self.max_candidates = max_candidates

    def synthesize(self, examples: tuple[SynthesisExample, ...]) -> SynthesizedProgram | None:
        if not examples:
            raise ValueError("at least one example is required")
        for example in examples:
            if len(example.input_values) > 256 or len(example.expected_output) > 256:
                raise ValueError("examples exceed the bounded contract")
        for candidate in self.enumerate():
            if all(
                evaluate(candidate.expression, example.input_values)
                == example.expected_output
                for example in examples
            ):
                return SynthesizedProgram(
                    candidate.expression, len(examples), candidate.search_depth
                )
        return None

    def enumerate(self) -> tuple[SynthesizedProgram, ...]:
        """Enumerate unique, typed programs in deterministic complexity order."""

        candidates: list[SynthesizedProgram] = []
        seen_names: set[str] = set()
        seen = 0
        for depth in range(self.max_depth + 1):
            expressions = _children((), depth)
            for expression in expressions:
                seen += 1
                if seen > self.max_candidates:
                    return tuple(candidates)
                if expression.render() in seen_names:
                    continue
                seen_names.add(expression.render())
                candidates.append(SynthesizedProgram(expression, 0, depth))
        return tuple(candidates)


@dataclass(frozen=True)
class VerificationEvidence:
    exact_passed: int
    property_passed: int
    accepted: bool
    reason: str


Property = Callable[[SynthesizedProgram], bool]


class IndependentSynthVerifier:
    """Verify a synthesized program using held-out examples and properties.

    Exact held-out examples are the admission gate.  Properties are additional
    evidence and may reject a candidate, but they cannot turn a candidate with
    zero exact held-out cases into a trusted program.
    """

    def verify(
        self,
        candidate: SynthesizedProgram,
        held_out: tuple[SynthesisExample, ...],
        properties: tuple[Property, ...] = (),
    ) -> VerificationEvidence:
        exact_passed = 0
        for example in held_out:
            try:
                output = candidate.run(example.input_values)
            except (SynthesisError, ValueError, TypeError):
                return VerificationEvidence(exact_passed, 0, False, "candidate execution failed")
            if output != example.expected_output:
                return VerificationEvidence(
                    exact_passed, 0, False, "held-out example failed"
                )
            exact_passed += 1
        property_passed = 0
        for prop in properties:
            try:
                if not prop(candidate):
                    return VerificationEvidence(
                        exact_passed, property_passed, False, "independent property failed"
                    )
            except (SynthesisError, ValueError, TypeError):
                return VerificationEvidence(
                    exact_passed, property_passed, False, "independent property errored"
                )
            property_passed += 1
        if not held_out:
            return VerificationEvidence(0, property_passed, False, "no exact held-out cases")
        return VerificationEvidence(
            exact_passed,
            property_passed,
            True,
            "exact held-out cases and independent properties passed",
        )


def permutation_invariant(candidate: SynthesizedProgram) -> bool:
    """A reusable metamorphic property for order-insensitive synthesized skills."""

    examples = ((3, 1, 2, 1), (9, 2, 9, 4), (-1, 3, 0, 3))
    for values in examples:
        if candidate.run(values) != candidate.run(tuple(reversed(values))):
            return False
    return True