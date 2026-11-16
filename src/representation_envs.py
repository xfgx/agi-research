"""Independent environments with different concrete representations.

Both environments accept the abstract type ``sequence`` but store it
separately: one uses list[int], the other uses a pipe-delimited string. The
same declarative multi-step candidate is validated against each local trusted
registry; no implementation is shared.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
from candidate_schema import TrustedOperation, ValidatedCandidate, validate_candidate

@dataclass(frozen=True)
class RepresentationResult:
    environment: str
    value: Any
    candidate: ValidatedCandidate

class ListSequenceEnvironment:
    name = "list_sequence"
    def registry(self) -> Mapping[str, TrustedOperation]:
        return {
            "sort_sequence": TrustedOperation("sort_sequence", "sequence", "sequence", lambda value: sorted(int(x) for x in value)),
            "reverse_sequence": TrustedOperation("reverse_sequence", "sequence", "sequence", lambda value: list(reversed([int(x) for x in value]))),
            "rotate_sequence": TrustedOperation("rotate_sequence", "sequence", "sequence", lambda value: [int(x) for x in value][1:] + [int(value[0])]),
        }
    def evaluate(self, candidate: Mapping[str, Any], value: list[int]) -> RepresentationResult:
        registry = self.registry()
        validated = validate_candidate(candidate, registry)
        current: Any = value
        for operation_id in validated.target:
            current = registry[operation_id].run(current)
        return RepresentationResult(self.name, current, validated)

class DelimitedSequenceEnvironment:
    name = "delimited_sequence"
    @staticmethod
    def _parse(value: Any) -> list[int]:
        parts = str(value).split("|")
        if any(not part or not part.lstrip("-").isdigit() for part in parts):
            raise ValueError("invalid delimited sequence")
        return [int(part) for part in parts]
    @staticmethod
    def _render(values: list[int]) -> str:
        return "|".join(str(value) for value in values)
    def registry(self) -> Mapping[str, TrustedOperation]:
        return {
            "sort_sequence": TrustedOperation("sort_sequence", "sequence", "sequence", lambda value: self._render(sorted(self._parse(value)))),
            "reverse_sequence": TrustedOperation("reverse_sequence", "sequence", "sequence", lambda value: self._render(list(reversed(self._parse(value))))),
            "rotate_sequence": TrustedOperation("rotate_sequence", "sequence", "sequence", lambda value: self._render(self._parse(value)[1:] + [self._parse(value)[0]])),
        }
    def evaluate(self, candidate: Mapping[str, Any], value: str) -> RepresentationResult:
        registry = self.registry()
        validated = validate_candidate(candidate, registry)
        current: Any = value
        for operation_id in validated.target:
            current = registry[operation_id].run(current)
        return RepresentationResult(self.name, current, validated)
