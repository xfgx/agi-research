"""Open-ended typed capability proposals with capability-mediated execution.

The model may invent a new capability *name* and compose a typed kernel into
an expression that was not present in the tool registry.  The kernel is
deliberately data-only: no ``eval``, imports, filesystem, network, process
creation, or arbitrary host-language code are available to a proposal.

This is the useful middle ground between a fixed operation registry and an
uncontrolled model-generated launcher.  The grammar can grow by adding
verified typed kernel nodes, while every proposal still has a finite AST,
bounded evaluation, and an explicit capability grant.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Iterable


class CapabilityError(ValueError):
    """Raised for malformed, ill-typed, or unauthorized proposals."""


SEQ_INT = "seq<int>"
PAIR_SEQ_INT = "seq<pair<int,int>>"
KNOWN_CAPABILITIES = frozenset({"compute.pure", "world.read", "world.write"})
PURE_KERNELS = frozenset(
    {
        "input",
        "unary_seq",
        "map_each",
        "pairwise",
        "map_pair",
        "filter",
        "take",
        "concat",
    }
)


@dataclass(frozen=True)
class CapabilitySpec:
    """A model-authored named capability, not a registry operation."""

    name: str
    body: dict[str, Any]
    input_type: str
    output_type: str
    capabilities: tuple[str, ...] = ("compute.pure",)
    test_inputs: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class CapabilityEvidence:
    accepted: bool
    name: str | None
    training_passed: int
    held_out_passed: int
    execution_matches: bool
    node_count: int
    reason: str


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not 1 <= len(name) <= 64:
        raise CapabilityError("name must be 1..64 characters")
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name) is None:
        raise CapabilityError("name must be an identifier")
    return name


def _check_type(type_name: object) -> str:
    if type_name != SEQ_INT:
        raise CapabilityError("only seq<int> input/output is currently supported")
    return type_name


def _check_capabilities(capabilities: object) -> tuple[str, ...]:
    if not isinstance(capabilities, list) or not 1 <= len(capabilities) <= 3:
        raise CapabilityError("capabilities must contain 1..3 strings")
    if any(not isinstance(item, str) or item not in KNOWN_CAPABILITIES for item in capabilities):
        raise CapabilityError("proposal requests an unknown capability")
    result = tuple(dict.fromkeys(capabilities))
    if "compute.pure" not in result:
        raise CapabilityError("every proposal must declare compute.pure")
    return result


def _node_count(node: dict[str, Any], depth: int = 0) -> int:
    if depth > 8:
        raise CapabilityError("expression depth exceeds bound")
    if not isinstance(node, dict) or not isinstance(node.get("op"), str):
        raise CapabilityError("every node must be an object with an op")
    op = node["op"]
    if op not in PURE_KERNELS:
        raise CapabilityError("unsupported typed kernel")
    children: list[dict[str, Any]] = []
    if op == "input":
        if set(node) != {"op"}:
            raise CapabilityError("input node has unexpected fields")
    elif op in {"unary_seq", "map_each", "pairwise", "filter", "take"}:
        if not isinstance(node.get("arg"), dict):
            raise CapabilityError(f"{op} requires arg")
        children = [node["arg"]]
    elif op == "map_pair":
        if not isinstance(node.get("arg"), dict):
            raise CapabilityError("map_pair requires arg")
        children = [node["arg"]]
    elif op == "concat":
        if not isinstance(node.get("left"), dict) or not isinstance(node.get("right"), dict):
            raise CapabilityError("concat requires left and right")
        children = [node["left"], node["right"]]
    if op == "unary_seq" and node.get("fn") not in {
        "sort",
        "reverse",
        "unique",
        "abs_each",
        "negate_each",
    }:
        raise CapabilityError("unsupported unary sequence kernel")
    if op == "map_each":
        fn = node.get("fn")
        if fn not in {"add_const", "mul_const", "clamp"}:
            raise CapabilityError("unsupported elementwise kernel")
        if fn in {"add_const", "mul_const"} and (
            not isinstance(node.get("value"), int) or abs(node["value"]) > 256
        ):
            raise CapabilityError("elementwise constant exceeds bound")
        if fn == "clamp" and (
            not isinstance(node.get("lo"), int)
            or not isinstance(node.get("hi"), int)
            or node["lo"] > node["hi"]
            or abs(node["lo"]) > 256
            or abs(node["hi"]) > 256
        ):
            raise CapabilityError("invalid clamp bounds")
    if op == "map_pair" and node.get("fn") not in {"add", "sub", "min", "max"}:
        raise CapabilityError("unsupported pair kernel")
    if op == "filter" and node.get("predicate") not in {"nonnegative", "positive", "even"}:
        raise CapabilityError("unsupported filter predicate")
    if op == "take" and (
        not isinstance(node.get("count"), int) or not 0 <= node["count"] <= 256
    ):
        raise CapabilityError("take count exceeds bound")
    if op != "input" and frozenset(node) not in {
        frozenset({"op", "arg"}),
        frozenset({"op", "fn", "arg"}),
        frozenset({"op", "fn", "value", "arg"}),
        frozenset({"op", "fn", "lo", "hi", "arg"}),
        frozenset({"op", "predicate", "arg"}),
        frozenset({"op", "count", "arg"}),
        frozenset({"op", "left", "right"}),
    }:
        raise CapabilityError("node has unexpected fields")
    total = 1
    for child in children:
        total += _node_count(child, depth + 1)
    if total > 64:
        raise CapabilityError("expression node count exceeds bound")
    return total


def infer_type(node: dict[str, Any]) -> str:
    """Type-check a proposal without executing it."""

    _node_count(node)
    op = node["op"]
    if op == "input":
        return SEQ_INT
    if op == "concat":
        if infer_type(node["left"]) != SEQ_INT or infer_type(node["right"]) != SEQ_INT:
            raise CapabilityError("concat requires seq<int> inputs")
        return SEQ_INT
    child_type = infer_type(node["arg"])
    if op in {"unary_seq", "map_each", "filter", "take"}:
        if child_type != SEQ_INT:
            raise CapabilityError(f"{op} requires seq<int>")
        return SEQ_INT
    if op == "pairwise":
        if child_type != SEQ_INT:
            raise CapabilityError("pairwise requires seq<int>")
        return PAIR_SEQ_INT
    if op == "map_pair":
        if child_type != PAIR_SEQ_INT:
            raise CapabilityError("map_pair requires pairwise output")
        return SEQ_INT
    raise AssertionError(op)


def _seq(value: object) -> tuple[int, ...]:
    if not isinstance(value, tuple) or any(not isinstance(item, int) for item in value):
        raise CapabilityError("expected seq<int>")
    return value


def _pairs(value: object) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, tuple) or any(
        not isinstance(item, tuple)
        or len(item) != 2
        or any(not isinstance(number, int) for number in item)
        for item in value
    ):
        raise CapabilityError("expected seq<pair<int,int>>")
    return value


def evaluate(node: dict[str, Any], values: Iterable[int], *, max_items: int = 256) -> tuple[int, ...]:
    """Evaluate only the checked typed kernel; no host-language code runs."""

    infer_type(node)
    initial = tuple(values)
    if len(initial) > max_items or any(not isinstance(item, int) for item in initial):
        raise CapabilityError("input exceeds seq<int> bound")

    def run(current: dict[str, Any]) -> tuple[int, ...] | tuple[tuple[int, int], ...]:
        op = current["op"]
        if op == "input":
            return initial
        if op == "concat":
            return _seq(run(current["left"])) + _seq(run(current["right"]))
        child = run(current["arg"])
        if op == "unary_seq":
            sequence = _seq(child)
            fn = current["fn"]
            if fn == "sort":
                return tuple(sorted(sequence))
            if fn == "reverse":
                return tuple(reversed(sequence))
            if fn == "unique":
                return tuple(dict.fromkeys(sequence))
            if fn == "abs_each":
                return tuple(abs(item) for item in sequence)
            if fn == "negate_each":
                return tuple(-item for item in sequence)
        if op == "map_each":
            sequence = _seq(child)
            fn = current["fn"]
            if fn == "add_const":
                return tuple(item + current["value"] for item in sequence)
            if fn == "mul_const":
                return tuple(item * current["value"] for item in sequence)
            if fn == "clamp":
                return tuple(
                    max(current["lo"], min(current["hi"], item))
                    for item in sequence
                )
        if op == "pairwise":
            sequence = _seq(child)
            return tuple(zip(sequence, sequence[1:]))
        if op == "map_pair":
            pairs = _pairs(child)
            fn = current["fn"]
            if fn == "add":
                return tuple(left + right for left, right in pairs)
            if fn == "sub":
                return tuple(right - left for left, right in pairs)
            if fn == "min":
                return tuple(min(left, right) for left, right in pairs)
            if fn == "max":
                return tuple(max(left, right) for left, right in pairs)
        if op == "filter":
            sequence = _seq(child)
            predicate = current["predicate"]
            if predicate == "nonnegative":
                return tuple(item for item in sequence if item >= 0)
            if predicate == "positive":
                return tuple(item for item in sequence if item > 0)
            if predicate == "even":
                return tuple(item for item in sequence if item % 2 == 0)
        if op == "take":
            return _seq(child)[: current["count"]]
        raise CapabilityError("unreachable or unsupported kernel")

    result = run(node)
    result = _seq(result)
    if len(result) > max_items:
        raise CapabilityError("result exceeds seq<int> bound")
    return result


def parse_spec(raw: object) -> CapabilitySpec:
    """Parse a model proposal into a detached, immutable-value specification."""

    if not isinstance(raw, dict):
        raise CapabilityError("capability proposal must be an object")
    expected = {"name", "body", "input_type", "output_type", "capabilities"}
    allowed = expected | {"test_inputs"}
    if not set(raw).issubset(allowed) or not expected.issubset(raw):
        raise CapabilityError("capability proposal has unexpected fields")
    name = _check_name(raw["name"])
    if not isinstance(raw["body"], dict):
        raise CapabilityError("body must be a typed expression object")
    body = copy.deepcopy(raw["body"])
    _check_type(raw["input_type"])
    output_type = _check_type(raw["output_type"])
    capabilities = _check_capabilities(raw["capabilities"])
    if infer_type(body) != output_type:
        raise CapabilityError("body output type does not match declaration")
    raw_tests = raw.get("test_inputs")
    if raw_tests is None:
        raw_tests = []
    if not isinstance(raw_tests, list) or len(raw_tests) > 3:
        raise CapabilityError("test_inputs must contain at most 3 sequences")
    test_inputs: list[tuple[int, ...]] = []
    for values in raw_tests:
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= 16
            or any(not isinstance(value, int) for value in values)
        ):
            raise CapabilityError("test_inputs contain an invalid sequence")
        test_inputs.append(tuple(values))
    return CapabilitySpec(
        name, body, SEQ_INT, output_type, capabilities, tuple(test_inputs)
    )


class OpenEndedTypedRuntime:
    """Admit and execute pure model-authored capabilities behind a grant gate."""

    def __init__(self, grants: frozenset[str] = frozenset({"compute.pure"})) -> None:
        self.grants = grants
        self._admitted: dict[str, CapabilitySpec] = {}

    def admit(
        self,
        raw_spec: object,
        training: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
        held_out: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
        execution_input: tuple[int, ...],
        expected_output: tuple[int, ...],
    ) -> CapabilityEvidence:
        try:
            spec = parse_spec(raw_spec)
            missing = set(spec.capabilities) - self.grants
            if missing:
                return CapabilityEvidence(
                    False, spec.name, 0, 0, False, 0,
                    "capability_grant_denied",
                )
            nodes = _node_count(spec.body)
            training_passed = 0
            for inputs, expected in training:
                if evaluate(spec.body, inputs) != expected:
                    return CapabilityEvidence(
                        False, spec.name, training_passed, 0, False, nodes,
                        "training_example_failed",
                    )
                training_passed += 1
            held_out_passed = 0
            for inputs, expected in held_out:
                if evaluate(spec.body, inputs) != expected:
                    return CapabilityEvidence(
                        False, spec.name, training_passed, held_out_passed, False, nodes,
                        "held_out_example_failed",
                    )
                held_out_passed += 1
            if not held_out:
                return CapabilityEvidence(
                    False, spec.name, training_passed, 0, False, nodes,
                    "no_held_out_evidence",
                )
            execution_matches = evaluate(spec.body, execution_input) == expected_output
            if not execution_matches:
                return CapabilityEvidence(
                    False, spec.name, training_passed, held_out_passed, False, nodes,
                    "execution_audit_failed",
                )
            self._admitted[spec.name] = spec
            return CapabilityEvidence(
                True, spec.name, training_passed, held_out_passed, True, nodes,
                "admitted_typed_capability",
            )
        except CapabilityError as exc:
            diagnostic = str(exc).replace("\n", " ")[:120]
            return CapabilityEvidence(
                False,
                None,
                0,
                0,
                False,
                0,
                f"proposal_rejected:{diagnostic}",
            )
        except (TypeError, ValueError):
            return CapabilityEvidence(False, None, 0, 0, False, 0, "proposal_rejected:malformed")

    def execute(self, name: str, values: Iterable[int]) -> tuple[int, ...]:
        spec = self._admitted.get(name)
        if spec is None:
            raise PermissionError("capability is not admitted")
        if set(spec.capabilities) - self.grants:
            raise PermissionError("capability grant is no longer present")
        return evaluate(spec.body, values)