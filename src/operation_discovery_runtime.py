"""Runtime boundary for acquiring a new declarative operation from experience.

The model may propose a program, but it cannot install or execute the proposal
until the local typed interpreter and independent held-out verifier admit it.
This is a capability-acquisition component, not arbitrary code execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from open_world_synthesis import (
    IndependentSynthVerifier,
    SynthesisExample,
    SynthesizedProgram,
    parse_expression,
)


@dataclass(frozen=True)
class DiscoveryTask:
    task_id: str
    training: tuple[SynthesisExample, ...]
    held_out: tuple[SynthesisExample, ...]
    execution_input: tuple[int, ...]
    expected_output: tuple[int, ...]


@dataclass(frozen=True)
class DiscoveryResult:
    accepted: bool
    expression: str | None
    output: tuple[int, ...] | None
    exact_held_out: int
    reason: str


class OperationDiscoveryRuntime:
    """Proposal-only operation acquisition with an effect boundary."""

    def __init__(self) -> None:
        self._verifier = IndependentSynthVerifier()
        self._admitted: dict[str, SynthesizedProgram] = {}

    def admit_and_apply(self, task: DiscoveryTask, expression_text: str) -> DiscoveryResult:
        try:
            candidate = SynthesizedProgram(parse_expression(expression_text), len(task.training), 0)
        except (TypeError, ValueError):
            return DiscoveryResult(False, None, None, 0, "proposal_parse_failed")
        evidence = self._verifier.verify(candidate, task.held_out)
        if not evidence.accepted:
            return DiscoveryResult(False, candidate.name, None, evidence.exact_passed, evidence.reason)
        output = candidate.run(task.execution_input)
        if output != task.expected_output:
            return DiscoveryResult(False, candidate.name, None, evidence.exact_passed, "execution_audit_failed")
        self._admitted[task.task_id] = candidate
        return DiscoveryResult(True, candidate.name, output, evidence.exact_passed, "admitted_after_held_out")

    def admitted(self, task_id: str) -> bool:
        return task_id in self._admitted

    def run_admitted(self, task_id: str, values: Iterable[int]) -> tuple[int, ...]:
        candidate = self._admitted.get(task_id)
        if candidate is None:
            raise PermissionError("operation is not independently admitted")
        return candidate.run(values)
