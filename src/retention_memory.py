"""Family-scoped continual memory with retention and interference checks."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
from candidate_schema import TrustedOperation, validate_candidate

@dataclass(frozen=True)
class Family:
    name: str
    target: tuple[str, ...]
    registry: Mapping[str, TrustedOperation]
    candidates: tuple[dict[str, Any], ...]
    def answer(self, value: str) -> str:
        current: Any = value
        for operation_id in self.target:
            current = self.registry[operation_id].run(current)
        return current

@dataclass(frozen=True)
class MemoryPrediction:
    value: Any | None
    reason: str
    survivors: tuple[str, ...]

class FamilyMemory:
    """Stores hypotheses per family; learning one family cannot overwrite another."""
    def __init__(self, families: Mapping[str, Family]) -> None:
        self.families = dict(families)
        self.remaining = {name: list(family.candidates) for name, family in self.families.items()}
        self.registry_fingerprints = {name: tuple(sorted(family.registry)) for name, family in self.families.items()}
        self.observations = {name: 0 for name in self.families}

    def observe(self, family_name: str, value: str, answer: str) -> None:
        family = self.families[family_name]
        def matches(candidate: dict[str, Any]) -> bool:
            current: Any = value
            validated = validate_candidate(candidate, family.registry)
            for operation_id in validated.target:
                current = family.registry[operation_id].run(current)
            return current == answer
        self.remaining[family_name] = [candidate for candidate in self.remaining[family_name] if matches(candidate)]
        self.observations[family_name] += 1

    def predict(self, family_name: str, value: str) -> MemoryPrediction:
        family = self.families[family_name]
        outputs: dict[str, Any] = {}
        for candidate in self.remaining[family_name]:
            current: Any = value
            validated = validate_candidate(candidate, family.registry)
            for operation_id in validated.target:
                current = family.registry[operation_id].run(current)
            outputs.setdefault(str(current), current)
        survivors = tuple(sorted(candidate["name"] for candidate in self.remaining[family_name]))
        if not outputs:
            return MemoryPrediction(None, "no survivors", survivors)
        if len(outputs) != 1:
            return MemoryPrediction(None, "survivors disagree", survivors)
        return MemoryPrediction(next(iter(outputs.values())), "unanimous survivor", survivors)

    def fingerprint(self) -> dict[str, tuple[str, ...]]:
        return {name: tuple(sorted(family.registry)) for name, family in self.families.items()}

def make_family(name: str, target: tuple[str, ...], registry: Mapping[str, TrustedOperation], candidates: tuple[dict[str, Any], ...]) -> Family:
    return Family(name, target, registry, candidates)
