"""Deterministic, typed sealed task-family generation.

The generator creates families from a seed and returns the sealed values only
to the evaluator. Reports should contain aggregate metrics, not task contents.
Every rule is a trusted reference implementation; model output is never
executed as code.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from family_space import FamilySpec, Rule, _key


@dataclass(frozen=True)
class SealedFamily:
    name: str
    spec: FamilySpec
    target: str
    initial: tuple[Any, ...]
    passive_extra: Any
    holdouts: tuple[Any, ...]
    tool_name: str
    value_schema: dict[str, Any]

    def output(self, value: Any) -> Any:
        rules = {rule.name: rule for rule in self.spec.rules}
        return rules[self.target].run(value)

    def tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.tool_name,
            "description": f"Apply the selected operation for {self.name}.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [rule.name for rule in self.spec.rules],
                    },
                    "value": self.value_schema,
                },
                "required": ["operation", "value"],
                "additionalProperties": False,
            },
            "strict": True,
        }


def _permutation(rng: random.Random, start: int) -> list[int]:
    values = [start + index for index in range(4)]
    rng.shuffle(values)
    return values


def generate_families(seed: int = 101) -> tuple[SealedFamily, ...]:
    """Generate independent typed families without exposing their instances."""
    rng = random.Random(seed)

    seq_rules = (
        Rule("identity", lambda values: list(values)),
        Rule("reverse", lambda values: list(reversed(values))),
        Rule("sort_asc", lambda values: sorted(values)),
        Rule("rotate_left", lambda values: list(values[1:]) + [values[0]]),
    )
    seq_spec = FamilySpec(
        "sealed_sequence",
        seq_rules,
        tuple(_permutation(rng, start) for start in (10, 20, 30, 40)),
    )
    seq_initial = ([1, 2, 3, 4], [2, 3, 4, 5])

    text_rules = (
        Rule("identity", lambda value: value),
        Rule("reverse", lambda value: value[::-1]),
        Rule("sort_chars", lambda value: "".join(sorted(value))),
        Rule("uppercase", lambda value: value.upper()),
    )
    text_spec = FamilySpec(
        "sealed_text",
        text_rules,
        tuple(
            "".join(rng.sample(list(word), len(word)))
            for word in ("cabd", "wxyz", "mnoq", "stuv")
        ),
    )
    text_initial = ("abba", "noon")

    record_rules = (
        Rule("identity", lambda value: dict(value)),
        Rule(
            "swap",
            lambda value: {"left": value["right"], "right": value["left"]},
        ),
        Rule("pick_left", lambda value: value["left"]),
        Rule("pick_right", lambda value: value["right"]),
    )
    record_spec = FamilySpec(
        "sealed_record",
        record_rules,
        tuple(
            {"left": left, "right": right}
            for left, right in ((1, 2), (3, 1), (4, 2), (2, 5))
        ),
    )
    record_initial = (
        {"left": 7, "right": 7},
        {"left": 9, "right": 9},
    )

    return (
        SealedFamily(
            "sealed_sequence", seq_spec, "sort_asc",
            tuple(seq_initial), [6, 6, 6, 6],
            tuple(_permutation(rng, start) for start in (50, 60, 70)),
            "sequence_transform",
            {"type": "array", "items": {"type": "integer"}},
        ),
        SealedFamily(
            "sealed_text", text_spec, "reverse",
            tuple(text_initial), "radar",
            ("drawer", "stressed", "garden"),
            "text_transform",
            {"type": "string"},
        ),
        SealedFamily(
            "sealed_record", record_spec, "swap",
            tuple(record_initial), {"left": 8, "right": 8},
            (
                {"left": 1, "right": 8},
                {"left": 4, "right": 2},
                {"left": 9, "right": 3},
            ),
            "record_transform",
            {
                "type": "object",
                "properties": {
                    "left": {"type": "integer"},
                    "right": {"type": "integer"},
                },
                "required": ["left", "right"],
                "additionalProperties": False,
            },
        ),
    )


def family_digest(family: SealedFamily) -> str:
    """Stable non-reversible-ish identifier for reports, not task contents."""
    import hashlib
    return hashlib.sha256(
        _key((family.name, family.target, family.initial)).encode()
    ).hexdigest()[:12]