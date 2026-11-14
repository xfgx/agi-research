"""Answer/ask/abstain policy for typed non-arithmetic families."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from family_space import FamilyProbe, FamilyVersionSpace


@dataclass(frozen=True)
class FamilyDecision:
    kind: str
    value: Any | None
    reason: str
    probe: FamilyProbe | None = None


class FamilyQuestionPolicy:
    def __init__(self, space: FamilyVersionSpace) -> None:
        self.space = space

    def decide(self, family: str, value: Any) -> FamilyDecision:
        prediction = self.space.predict(family, value)
        if prediction.value is not None:
            return FamilyDecision("answer", prediction.value, prediction.reason)
        probe = self.space.select_probe(family)
        if probe is None:
            return FamilyDecision("abstain", None, prediction.reason)
        return FamilyDecision(
            "ask_probe", None, "discriminating family probe available", probe
        )

    def apply_verified_probe(self, probe: FamilyProbe, answer: Any) -> bool:
        return self.space.apply_probe(probe, answer)