"""A small cross-domain extension of the typed capability runtime.

The same proposal/admission contract is used for integer sequences, text,
and integer-pair sequences. The evaluator is still data-only and bounded; the point of this module is to
test representation transfer without pretending that two domains constitute
general intelligence.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any


class CrossDomainError(ValueError):
    pass


SEQ_INT = "seq<int>"
TEXT = "text"
PAIR_SEQ_INT = "seq<pair<int,int>>"
TYPES = frozenset({SEQ_INT, TEXT, PAIR_SEQ_INT})


@dataclass(frozen=True)
class CrossDomainSpec:
    name: str
    body: dict[str, Any]
    input_type: str
    output_type: str
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class CrossDomainEvidence:
    accepted: bool
    name: str | None
    training_passed: int
    held_out_passed: int
    execution_matches: bool
    reason: str


def _name(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", value) is None:
        raise CrossDomainError("name must be an identifier")
    return value


def _type(value: object) -> str:
    if value not in TYPES:
        raise CrossDomainError("unsupported domain type")
    return value


def _node_count(node: dict[str, Any], depth: int = 0) -> int:
    if depth > 8 or not isinstance(node, dict) or not isinstance(node.get("op"), str):
        raise CrossDomainError("invalid or too-deep expression node")
    op = node["op"]
    children: list[dict[str, Any]] = []
    if op == "input":
        if set(node) != {"op"}:
            raise CrossDomainError("input has unexpected fields")
    elif op in {"seq_unary", "text_unary", "pair_unary"}:
        if not isinstance(node.get("arg"), dict):
            raise CrossDomainError(f"{op} requires arg")
        children = [node["arg"]]
    elif op == "text_replace":
        if not isinstance(node.get("arg"), dict):
            raise CrossDomainError("text_replace requires arg")
        children = [node["arg"]]
        if (
            not isinstance(node.get("old"), str)
            or not isinstance(node.get("new"), str)
            or len(node["old"]) > 32
            or len(node["new"]) > 32
        ):
            raise CrossDomainError("replacement exceeds bound")
    else:
        raise CrossDomainError("unsupported cross-domain kernel")
    allowed = {
        "input": {"op"},
        "seq_unary": {"op", "fn", "arg"},
        "text_unary": {"op", "fn", "arg"},
        "pair_unary": {"op", "fn", "arg"},
        "text_replace": {"op", "old", "new", "arg"},
    }
    if set(node) != allowed[op]:
        raise CrossDomainError("node has unexpected fields")
    if op == "seq_unary" and node["fn"] not in {
        "sort",
        "reverse",
        "unique",
        "abs_each",
    }:
        raise CrossDomainError("unsupported sequence kernel")
    if op == "text_unary" and node["fn"] not in {
        "upper",
        "lower",
        "trim",
        "reverse",
    }:
        raise CrossDomainError("unsupported text kernel")
    if op == "pair_unary" and node["fn"] not in {
        "swap",
        "sort_left",
        "sort_right",
    }:
        raise CrossDomainError("unsupported pair kernel")
    total = 1 + sum(_node_count(child, depth + 1) for child in children)
    if total > 32:
        raise CrossDomainError("expression exceeds node bound")
    return total


def infer_type(node: dict[str, Any], input_type: str) -> str:
    _type(input_type)
    _node_count(node)
    op = node["op"]
    if op == "input":
        return input_type
    child_type = infer_type(node["arg"], input_type)
    if op == "seq_unary":
        if child_type != SEQ_INT:
            raise CrossDomainError("sequence kernel received non-sequence")
        return SEQ_INT
    if op == "pair_unary":
        if child_type != PAIR_SEQ_INT:
            raise CrossDomainError("pair kernel received non-pair sequence")
        return PAIR_SEQ_INT
    if op in {"text_unary", "text_replace"}:
        if child_type != TEXT:
            raise CrossDomainError("text kernel received non-text")
        return TEXT
    raise AssertionError(op)


def evaluate(
    node: dict[str, Any],
    value: tuple[int, ...] | str,
    input_type: str,
    *,
    max_items: int = 256,
    max_chars: int = 4096,
) -> tuple[int, ...] | str:
    if infer_type(node, input_type) != input_type:
        raise CrossDomainError("output type differs from input type")
    if input_type == SEQ_INT:
        if not isinstance(value, tuple) or len(value) > max_items or any(
            not isinstance(item, int) for item in value
        ):
            raise CrossDomainError("invalid bounded integer sequence")
    elif input_type == PAIR_SEQ_INT:
        if not isinstance(value, tuple) or len(value) > max_items or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or any(not isinstance(number, int) for number in item)
            for item in value
        ):
            raise CrossDomainError("invalid bounded pair sequence")
    elif not isinstance(value, str) or len(value) > max_chars:
        raise CrossDomainError("invalid bounded text")

    def run(current: dict[str, Any]) -> tuple[int, ...] | str:
        op = current["op"]
        if op == "input":
            return value
        child = run(current["arg"])
        if op == "seq_unary":
            if not isinstance(child, tuple):
                raise CrossDomainError("sequence runtime type mismatch")
            fn = current["fn"]
            if fn == "sort":
                return tuple(sorted(child))
            if fn == "reverse":
                return tuple(reversed(child))
            if fn == "unique":
                return tuple(dict.fromkeys(child))
            if fn == "abs_each":
                return tuple(abs(item) for item in child)
        if op == "text_unary":
            if not isinstance(child, str):
                raise CrossDomainError("text runtime type mismatch")
            fn = current["fn"]
            if fn == "upper":
                return child.upper()
            if fn == "lower":
                return child.lower()
            if fn == "trim":
                return child.strip()
            if fn == "reverse":
                return child[::-1]
        if op == "pair_unary":
            if not isinstance(child, tuple) or any(
                not isinstance(item, tuple) or len(item) != 2 for item in child
            ):
                raise CrossDomainError("pair runtime type mismatch")
            fn = current["fn"]
            if fn == "swap":
                return tuple((right, left) for left, right in child)
            if fn == "sort_left":
                return tuple(sorted(child, key=lambda pair: pair[0]))
            if fn == "sort_right":
                return tuple(sorted(child, key=lambda pair: pair[1]))
        if op == "text_replace":
            if not isinstance(child, str):
                raise CrossDomainError("text runtime type mismatch")
            return child.replace(current["old"], current["new"])
        raise CrossDomainError("unreachable cross-domain kernel")

    result = run(node)
    if isinstance(result, tuple) and len(result) > max_items:
        raise CrossDomainError("sequence output exceeds bound")
    if isinstance(result, str) and len(result) > max_chars:
        raise CrossDomainError("text output exceeds bound")
    return result


def parse_spec(raw: object) -> CrossDomainSpec:
    if not isinstance(raw, dict):
        raise CrossDomainError("proposal must be an object")
    required = {"name", "body", "input_type", "output_type", "capabilities"}
    if set(raw) != required:
        raise CrossDomainError("proposal fields do not match contract")
    name = _name(raw["name"])
    input_type = _type(raw["input_type"])
    output_type = _type(raw["output_type"])
    if input_type != output_type:
        raise CrossDomainError("cross-domain conversion is not enabled")
    if not isinstance(raw["body"], dict):
        raise CrossDomainError("body must be an expression")
    body = copy.deepcopy(raw["body"])
    if not isinstance(raw["capabilities"], list) or raw["capabilities"] != ["compute.pure"]:
        raise CrossDomainError("only compute.pure is grantable in this evaluator")
    infer_type(body, input_type)
    return CrossDomainSpec(name, body, input_type, output_type, ("compute.pure",))


class CrossDomainRuntime:
    def __init__(self, grants: frozenset[str] = frozenset({"compute.pure"})) -> None:
        self.grants = grants
        self._admitted: dict[str, CrossDomainSpec] = {}

    def admit(
        self,
        raw_spec: object,
        training: tuple[tuple[tuple[int, ...] | str, tuple[int, ...] | str], ...],
        held_out: tuple[tuple[tuple[int, ...] | str, tuple[int, ...] | str], ...],
        execution_input: tuple[int, ...] | str,
        expected_output: tuple[int, ...] | str,
    ) -> CrossDomainEvidence:
        try:
            spec = parse_spec(raw_spec)
            if set(spec.capabilities) - self.grants:
                return CrossDomainEvidence(
                    False, spec.name, 0, 0, False, "capability_grant_denied"
                )
            training_passed = 0
            for inputs, expected in training:
                if evaluate(spec.body, inputs, spec.input_type) != expected:
                    return CrossDomainEvidence(
                        False, spec.name, training_passed, 0, False,
                        "training_example_failed",
                    )
                training_passed += 1
            held_out_passed = 0
            for inputs, expected in held_out:
                if evaluate(spec.body, inputs, spec.input_type) != expected:
                    return CrossDomainEvidence(
                        False, spec.name, training_passed, held_out_passed, False,
                        "held_out_example_failed",
                    )
                held_out_passed += 1
            if not held_out:
                return CrossDomainEvidence(
                    False, spec.name, training_passed, 0, False, "no_held_out_evidence"
                )
            execution_matches = (
                evaluate(spec.body, execution_input, spec.input_type) == expected_output
            )
            if not execution_matches:
                return CrossDomainEvidence(
                    False, spec.name, training_passed, held_out_passed, False,
                    "execution_audit_failed",
                )
            self._admitted[spec.name] = spec
            return CrossDomainEvidence(
                True, spec.name, training_passed, held_out_passed, True,
                "admitted_cross_domain_capability",
            )
        except (CrossDomainError, TypeError, ValueError) as exc:
            reason = str(exc).replace("\n", " ")[:120] or "malformed"
            return CrossDomainEvidence(False, None, 0, 0, False, f"rejected:{reason}")

    def execute(self, name: str, value: tuple[int, ...] | str) -> tuple[int, ...] | str:
        spec = self._admitted.get(name)
        if spec is None:
            raise PermissionError("capability is not admitted")
        if set(spec.capabilities) - self.grants:
            raise PermissionError("capability grant is not present")
        return evaluate(spec.body, value, spec.input_type)