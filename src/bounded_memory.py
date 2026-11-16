"""Bounded skill memory with explicit eviction and conflict quarantine."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable

@dataclass(frozen=True)
class SkillObservation:
    input_key: str
    output_key: str

@dataclass
class SkillEntry:
    name: str
    predict_fn: Callable[[Any], Any]
    observations: dict[str, str] = field(default_factory=dict)
    last_used: int = 0
    conflicted: bool = False
    verified: bool = False

@dataclass(frozen=True)
class MemoryResult:
    value: Any | None
    reason: str
    skill: str | None = None

class BoundedSkillMemory:
    """A finite store: conflict is terminal until explicitly repaired."""
    def __init__(self, capacity: int = 2) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.entries: dict[str, SkillEntry] = {}
        self.clock = 0
        self.evictions: list[str] = []
        self.conflicts: list[str] = []

    def add_skill(self, name: str, predict_fn: Callable[[Any], Any]) -> None:
        if name in self.entries:
            self.entries[name].predict_fn = predict_fn
            self._touch(name)
            return
        if len(self.entries) >= self.capacity:
            victim = min(self.entries.values(), key=lambda entry: (entry.last_used, entry.name))
            del self.entries[victim.name]
            self.evictions.append(victim.name)
        self.entries[name] = SkillEntry(name, predict_fn)
        self._touch(name)

    def _touch(self, name: str) -> None:
        self.clock += 1
        self.entries[name].last_used = self.clock

    def observe(self, name: str, value: Any, answer: Any) -> None:
        entry = self.entries[name]
        input_key, output_key = repr(value), repr(answer)
        previous = entry.observations.get(input_key)
        if previous is not None and previous != output_key:
            entry.conflicted = True
            entry.verified = False
            self.conflicts.append(name)
            return
        entry.observations[input_key] = output_key
        entry.verified = True
        self._touch(name)

    def predict(self, name: str, value: Any) -> MemoryResult:
        entry = self.entries.get(name)
        if entry is None:
            return MemoryResult(None, "skill evicted or unknown", name)
        self._touch(name)
        if entry.conflicted:
            return MemoryResult(None, "skill quarantined after conflicting evidence", name)
        if not entry.verified:
            return MemoryResult(None, "skill has no verified evidence", name)
        return MemoryResult(entry.predict_fn(value), "verified skill", name)

    def state(self, name: str) -> str:
        entry = self.entries.get(name)
        if entry is None:
            return "absent"
        if entry.conflicted:
            return "conflicted"
        if entry.verified:
            return "verified"
        return "unverified"
