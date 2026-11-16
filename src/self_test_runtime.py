"""Runtime for model-proposed hypotheses with model-proposed falsification tests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from open_world_synthesis import (
    IndependentSynthVerifier,
    ProgramSynthesizer,
    SynthesisExample,
    SynthesizedProgram,
    parse_expression,
)


@dataclass(frozen=True)
class HypothesisTask:
    task_id: str
    training: tuple[SynthesisExample, ...]
    held_out: tuple[SynthesisExample, ...]
    execution_input: tuple[int, ...]
    expected_output: tuple[int, ...]


@dataclass(frozen=True)
class SelfTestProposal:
    expression: str
    test_inputs: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SelfTestResult:
    accepted: bool
    expression: str | None
    exact_held_out: int
    tests_used: int
    alternatives_separated: int
    execution_matches: bool
    reason: str


class SelfTestRuntime:
    """Keeps model hypotheses provisional until independent checks pass."""

    def __init__(self) -> None:
        self._verifier = IndependentSynthVerifier()
        self._search = ProgramSynthesizer(max_depth=3, max_candidates=4000)
        self._admitted: dict[str, SynthesizedProgram] = {}

    @staticmethod
    def _valid_tests(test_inputs: tuple[tuple[int, ...], ...]) -> bool:
        return 1 <= len(test_inputs) <= 4 and all(
            1 <= len(values) <= 16 and all(isinstance(value, int) for value in values)
            for values in test_inputs
        )

    def _separation_count(self, candidate: SynthesizedProgram, tests: tuple[tuple[int, ...], ...]) -> int:
        separated = 0
        for alternative in self._search.enumerate():
            if alternative.name == candidate.name:
                continue
            try:
                if any(candidate.run(values) != alternative.run(values) for values in tests):
                    separated += 1
            except (TypeError, ValueError):
                continue
            if separated >= 3:
                break
        return separated

    def admit(self, task: HypothesisTask, proposal: SelfTestProposal) -> SelfTestResult:
        try:
            candidate = SynthesizedProgram(parse_expression(proposal.expression), len(task.training), 0)
        except (TypeError, ValueError):
            return SelfTestResult(False, None, 0, 0, 0, False, "proposal_parse_failed")
        if not self._valid_tests(proposal.test_inputs):
            return SelfTestResult(False, candidate.name, 0, 0, 0, False, "tests_out_of_bounds")
        separation = self._separation_count(candidate, proposal.test_inputs)
        evidence = self._verifier.verify(candidate, task.held_out)
        if not evidence.accepted:
            return SelfTestResult(False, candidate.name, evidence.exact_passed, len(proposal.test_inputs), separation, False, evidence.reason)
        execution_matches = candidate.run(task.execution_input) == task.expected_output
        if not execution_matches:
            return SelfTestResult(False, candidate.name, evidence.exact_passed, len(proposal.test_inputs), separation, False, "execution_audit_failed")
        if separation == 0:
            return SelfTestResult(False, candidate.name, evidence.exact_passed, len(proposal.test_inputs), separation, True, "self_tests_do_not_discriminate")
        self._admitted[task.task_id] = candidate
        return SelfTestResult(True, candidate.name, evidence.exact_passed, len(proposal.test_inputs), separation, True, "admitted_with_falsification_tests")

    def run_admitted(self, task_id: str, values: Iterable[int]) -> tuple[int, ...]:
        candidate = self._admitted.get(task_id)
        if candidate is None:
            raise PermissionError("hypothesis is not admitted")
        return candidate.run(values)
