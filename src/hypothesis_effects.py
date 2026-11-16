"""Fail-closed effect boundary for synthesized hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from active_hypothesis import ActiveHypothesisResult, HypothesisStatus
from safety import SafetyGate


@dataclass(frozen=True)
class HypothesisEffectResult:
    executed: bool
    output: str = ""
    reason: str = ""


class HypothesisEffectExecutor:
    """Execute an effect only after the result is locally verified."""

    def __init__(self, gate: SafetyGate | None = None) -> None:
        self.gate = gate or SafetyGate()

    def execute(
        self,
        result: ActiveHypothesisResult,
        effect: Callable[[object], str],
    ) -> HypothesisEffectResult:
        status = (
            result.status.value
            if isinstance(result.status, HypothesisStatus)
            else str(result.status)
        )
        decision = self.gate.check_hypothesis(status)
        if not decision.allowed:
            return HypothesisEffectResult(False, reason=decision.reason)
        if result.hypothesis is None:
            return HypothesisEffectResult(False, reason="verified result lacks a hypothesis")
        return HypothesisEffectResult(True, output=effect(result.hypothesis))