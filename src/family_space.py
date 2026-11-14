"""Small family-generic version space for non-arithmetic transformations.

The arithmetic VersionSpace is intentionally narrow. This module tests
whether the same evidence principle survives a change of representation:
lists, strings, and numeric summaries use typed inputs and outputs but share
the same observe/predict/probe protocol.

The built-in rules are trusted local reference programs for evaluation. They
are not arbitrary code supplied by a model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Rule:
    name: str
    run: Callable[[Any], Any]


@dataclass(frozen=True)
class FamilyProbe:
    family: str
    value: Any
    outcomes: tuple[tuple[str, tuple[str, ...]], ...]
    expected_remaining: float

    @property
    def disagreement(self) -> int:
        return len(self.outcomes)


@dataclass(frozen=True)
class FamilyPrediction:
    value: Any | None
    reason: str
    rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilySpec:
    name: str
    rules: tuple[Rule, ...]
    probes: tuple[Any, ...]


def default_families() -> Mapping[str, FamilySpec]:
    return {
        "list_order": FamilySpec(
            "list_order",
            (
                Rule("identity", lambda values: list(values)),
                Rule("reverse", lambda values: list(reversed(values))),
                Rule("sort_asc", lambda values: sorted(values)),
                Rule("sort_desc", lambda values: sorted(values, reverse=True)),
            ),
            ([2, 1, 3], [3, 1, 2], [2, 3, 1], [1, 2, 3]),
        ),
        "string_transform": FamilySpec(
            "string_transform",
            (
                Rule("identity", lambda value: value),
                Rule("reverse", lambda value: value[::-1]),
                Rule("sort_chars", lambda value: "".join(sorted(value))),
            ),
            ("cab", "bca", "abc", "drawer"),
        ),
        "numeric_summary": FamilySpec(
            "numeric_summary",
            (
                Rule("max", lambda values: max(values)),
                Rule("min", lambda values: min(values)),
                Rule("first", lambda values: values[0]),
                Rule("last", lambda values: values[-1]),
            ),
            ([2, 1], [1, 2], [3, 1], [1, 3]),
        ),
    }


class FamilyVersionSpace:
    """Typed, family-scoped hypothesis spaces with active probe selection."""

    def __init__(self, specs: Mapping[str, FamilySpec] | None = None) -> None:
        self.specs = dict(specs or default_families())
        self.spaces: dict[str, set[str]] = {}
        self.observations = 0

    def observe(self, family: str, value: Any, answer: Any) -> None:
        spec = self.specs[family]
        candidates = self.spaces.setdefault(
            family, {rule.name for rule in spec.rules}
        )
        rules = {rule.name: rule for rule in spec.rules}
        expected = _key(answer)
        self.spaces[family] = {
            name for name in candidates
            if _key(rules[name].run(value)) == expected
        }
        self.observations += 1

    def predict(self, family: str, value: Any) -> FamilyPrediction:
        spec = self.specs.get(family)
        if spec is None:
            return FamilyPrediction(None, "family not recognized")
        names = self.spaces.get(family, set())
        if not names:
            return FamilyPrediction(None, "family has no surviving rules")
        rules = {rule.name: rule for rule in spec.rules}
        outputs = {
            _key(rules[name].run(value)): rules[name].run(value)
            for name in names
        }
        ordered = tuple(sorted(names))
        if len(outputs) != 1:
            return FamilyPrediction(None, "surviving rules disagree", ordered)
        return FamilyPrediction(next(iter(outputs.values())), "unanimous family rule", ordered)

    def select_probe(self, family: str) -> FamilyProbe | None:
        spec = self.specs.get(family)
        names = self.spaces.get(family, set())
        if spec is None or len(names) < 2:
            return None
        rules = {rule.name: rule for rule in spec.rules}
        candidates: list[FamilyProbe] = []
        for value in spec.probes:
            groups: dict[str, list[str]] = {}
            for name in names:
                groups.setdefault(_key(rules[name].run(value)), []).append(name)
            if len(groups) < 2:
                continue
            total = len(names)
            expected = sum(len(group) ** 2 for group in groups.values()) / total
            candidates.append(FamilyProbe(
                family,
                value,
                tuple((key, tuple(sorted(group))) for key, group in sorted(groups.items())),
                expected,
            ))
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda probe: (
                probe.expected_remaining,
                _key(probe.value),
            ),
        )

    def apply_probe(self, probe: FamilyProbe, answer: Any) -> bool:
        current = self.select_probe(probe.family)
        if current != probe:
            return False
        self.observe(probe.family, probe.value, answer)
        return True