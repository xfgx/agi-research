"""
Stage 3: Learning loop — a skill library.

A "skill" is a verified solution to a task pattern that the agent can reuse
instead of re-deriving (and re-paying model/tool cost). Here we cache answers
that the Stage 1 Critic has verified, keyed by a normalized task signature.

Exit criterion for Stage 3: reuse must improve efficiency (fewer model calls on
repeats) WITHOUT regressing correctness on earlier tasks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from program_ir import StructuredSkillGate


def signature(task: str) -> str:
    """Normalize a task to a reuse key: lowercase, collapse whitespace, strip
    trailing punctuation. Deliberately conservative."""
    s = task.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip("?.!")


@dataclass
class SkillLibrary:
    skills: dict[str, str] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    # Stage 4: optional structured gate. It is opt-in so Stage 3 behavior is
    # unchanged until an agent explicitly sets use_structured_skills=True.
    structured_gate: StructuredSkillGate = field(default_factory=StructuredSkillGate)
    structured_hits: int = 0
    structured_misses: int = 0

    def lookup(self, task: str) -> str | None:
        key = signature(task)
        val = self.skills.get(key)
        if val is None:
            self.misses += 1
        else:
            self.hits += 1
        return val

    def learn(self, task: str, answer: str) -> None:
        """Store only verified answers. Never overwrite with a different value
        (a later disagreement should be investigated, not silently clobbered)."""
        key = signature(task)
        if key not in self.skills:
            self.skills[key] = answer

    def lookup_structured(self, task: str) -> str | None:
        value, _reason = self.structured_gate.predict(task)
        if value is None:
            self.structured_misses += 1
        else:
            self.structured_hits += 1
        return None if value is None else str(value)

    def learn_structured(self, task: str, expression: str, answer: str) -> None:
        """Learn only from an executed, externally verified expression."""
        self.structured_gate.observe(task, expression, answer)
