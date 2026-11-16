"""Continual adaptation in a held-out environment.

A declarative pipeline learned in one environment is only a prior. The
learner must retain uncertainty, acquire new demonstrations, and reject a
transferred pipeline that does not fit the held-out environment. Trusted
operation code is immutable throughout.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Any, Mapping
from candidate_schema import CandidateError, TrustedOperation, validate_candidate

OPS = ("sort_sequence", "reverse_sequence", "rotate_sequence")

def candidate_for(ops: tuple[str, ...]) -> dict[str, Any]:
    return {"name": "p_" + "_".join(op.removesuffix("_sequence") for op in ops), "input_type": "sequence", "target": list(ops)}

class HeldOutSequenceEnvironment:
    """Independent delimited-string environment with a hidden target pipeline."""
    name = "heldout_delimited"
    target = ("reverse_sequence", "sort_sequence", "rotate_sequence")
    @staticmethod
    def _parse(value: Any) -> list[int]:
        parts = str(value).split("|")
        if not parts or any(not part.lstrip("-").isdigit() for part in parts):
            raise ValueError("invalid sequence")
        return [int(part) for part in parts]
    @staticmethod
    def _render(values: list[int]) -> str:
        return "|".join(str(value) for value in values)
    def registry(self) -> Mapping[str, TrustedOperation]:
        def sort(value: Any) -> str:
            return self._render(sorted(self._parse(value)))
        def reverse(value: Any) -> str:
            return self._render(list(reversed(self._parse(value))))
        def rotate(value: Any) -> str:
            values = self._parse(value)
            return self._render(values[1:] + [values[0]])
        return {
            "sort_sequence": TrustedOperation("sort_sequence", "sequence", "sequence", sort),
            "reverse_sequence": TrustedOperation("reverse_sequence", "sequence", "sequence", reverse),
            "rotate_sequence": TrustedOperation("rotate_sequence", "sequence", "sequence", rotate),
        }
    def answer(self, value: str) -> str:
        registry = self.registry()
        current: Any = value
        for operation_id in self.target:
            current = registry[operation_id].run(current)
        return current
    def execute(self, candidate: Mapping[str, Any], value: str) -> str:
        registry = self.registry()
        validated = validate_candidate(candidate, registry)
        current: Any = value
        for operation_id in validated.target:
            current = registry[operation_id].run(current)
        return current

@dataclass(frozen=True)
class LearningPrediction:
    value: Any | None
    reason: str
    survivors: tuple[str, ...]

class ContinualLearner:
    def __init__(self, environment: HeldOutSequenceEnvironment, candidates: list[dict[str, Any]]) -> None:
        self.environment = environment
        self.candidates = list(candidates)
        self.initial_count = len(candidates)
        self.observations = 0
        self.registry_fingerprint = tuple(sorted(environment.registry()))
    def observe(self, value: str, answer: str) -> None:
        self.candidates = [candidate for candidate in self.candidates if self.environment.execute(candidate, value) == answer]
        self.observations += 1
    def predict(self, value: str) -> LearningPrediction:
        if not self.candidates:
            return LearningPrediction(None, "no surviving candidates", ())
        outputs = {self.environment.execute(candidate, value) for candidate in self.candidates}
        survivors = tuple(sorted(candidate["name"] for candidate in self.candidates))
        if len(outputs) != 1:
            return LearningPrediction(None, "surviving candidates disagree", survivors)
        return LearningPrediction(next(iter(outputs)), "unanimous candidate", survivors)
