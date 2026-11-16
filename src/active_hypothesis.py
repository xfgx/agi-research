"""Active hypothesis formation and experiment design for synthesized programs.

The learner does not choose a single program merely because it fits the first
examples. It keeps a version space, proposes an input on which surviving
programs disagree, and asks an independent environment for the observation.
This is closer to scientific model selection than to prompt routing.

The environment callback is intentionally explicit. It is the source of
ground-truth observations in this bounded experiment; the learner never
pretends that agreement between its own hypotheses is a verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from open_world_synthesis import (
    SynthesisError,
    SynthesisExample,
    ProgramSynthesizer,
    SynthesizedProgram,
    evaluate,
)


Input = tuple[int, ...]
Teacher = Callable[[Input], tuple[int, ...]]


class HypothesisStatus(str, Enum):
    VERIFIED_ACCEPT = "verified_accept"
    PROVISIONAL_ACCEPT = "provisional_accept"
    AMBIGUOUS = "ambiguous"
    BUDGET_EXHAUSTED = "budget_exhausted"
    INVALID_RUN = "invalid_run"


def default_challenge_inputs() -> tuple[Input, ...]:
    """A deterministic, non-training pool used only for experiment design."""

    return (
        (0, 1, 2),
        (3, 1, 3, 2),
        (-2, 0, 4),
        (5, 5, 1, 0),
        (9, 2, 8, 2),
        (1, -1, 1, -1),
        (4, 3, 2, 1),
        (2, 7, 7, 9),
        (6, 0, -3, 4),
        (8, 1, 8, 1, 3),
    )


@dataclass(frozen=True)
class ExperimentProposal:
    input_values: Input
    predicted_outputs: tuple[tuple[int, ...], ...]
    information_score: int


@dataclass(frozen=True)
class ActiveHypothesisResult:
    status: HypothesisStatus
    hypothesis: SynthesizedProgram | None
    observations: tuple[SynthesisExample, ...]
    proposed_tests: tuple[ExperimentProposal, ...]
    rejected_overfit_candidates: int
    remaining_candidates: int
    reason: str
    requested_tests: int = 0
    executed_tests: int = 0


@dataclass
class HypothesisArchive:
    """Keep provisional evidence separate from trusted verified skills."""

    provisional: list[SynthesizedProgram] | None = None
    verified: list[SynthesizedProgram] | None = None

    def __post_init__(self) -> None:
        if self.provisional is None:
            self.provisional = []
        if self.verified is None:
            self.verified = []

    def record(self, result: ActiveHypothesisResult) -> bool:
        if result.hypothesis is None:
            return False
        if result.status is HypothesisStatus.VERIFIED_ACCEPT:
            self.verified.append(result.hypothesis)
            return True
        if result.status is HypothesisStatus.PROVISIONAL_ACCEPT:
            self.provisional.append(result.hypothesis)
        return False


class ActiveHypothesisLearner:
    """Maintain a bounded version space and select disagreement experiments."""

    def __init__(
        self,
        synthesizer: ProgramSynthesizer | None = None,
        challenge_inputs: tuple[Input, ...] | None = None,
    ) -> None:
        self.synthesizer = synthesizer or ProgramSynthesizer(max_depth=3)
        self.challenge_inputs = challenge_inputs or default_challenge_inputs()
        if not self.challenge_inputs:
            raise ValueError("challenge_inputs must not be empty")

    @staticmethod
    def _consistent(
        candidates: tuple[SynthesizedProgram, ...],
        observations: tuple[SynthesisExample, ...],
    ) -> tuple[SynthesizedProgram, ...]:
        survivors: list[SynthesizedProgram] = []
        for candidate in candidates:
            try:
                if all(
                    candidate.run(example.input_values) == example.expected_output
                    for example in observations
                ):
                    survivors.append(candidate)
            except (SynthesisError, ValueError, TypeError):
                continue
        return tuple(survivors)

    @staticmethod
    def _proposal(
        candidates: tuple[SynthesizedProgram, ...],
        used_inputs: set[Input],
        inputs: tuple[Input, ...],
    ) -> ExperimentProposal | None:
        best: ExperimentProposal | None = None
        for input_values in inputs:
            if input_values in used_inputs:
                continue
            predictions: list[tuple[int, ...]] = []
            for candidate in candidates:
                try:
                    predictions.append(candidate.run(input_values))
                except (SynthesisError, ValueError, TypeError):
                    continue
            distinct = tuple(dict.fromkeys(predictions))
            if len(distinct) < 2:
                continue
            # Maximise disagreement first, then prefer balanced partitions and
            # finally deterministic input ordering.
            counts = sorted(predictions.count(value) for value in distinct)
            score = len(distinct) * 1000 + min(counts)
            proposal = ExperimentProposal(input_values, distinct, score)
            if best is None or (proposal.information_score, tuple(input_values)) > (
                best.information_score,
                tuple(best.input_values),
            ):
                best = proposal
        return best

    def run(
        self,
        demonstrations: tuple[SynthesisExample, ...],
        teacher: Teacher,
        *,
        max_tests: int = 6,
    ) -> ActiveHypothesisResult:
        if not demonstrations:
            raise ValueError("at least one demonstration is required")
        if not 0 <= max_tests <= 32:
            raise ValueError("max_tests must be between 0 and 32")
        observations = list(demonstrations)
        candidates = self._consistent(
            self.synthesizer.enumerate(), tuple(observations)
        )
        proposals: list[ExperimentProposal] = []
        rejected = 0
        used_inputs = {example.input_values for example in observations}

        for _ in range(max_tests):
            if len(candidates) == 1:
                return ActiveHypothesisResult(
                    HypothesisStatus.PROVISIONAL_ACCEPT,
                    candidates[0],
                    tuple(observations),
                    tuple(proposals),
                    rejected,
                    1,
                    "one program remains after independent experiments",
                    requested_tests=len(proposals),
                    executed_tests=len(proposals),
                )
            proposal = self._proposal(candidates, used_inputs, self.challenge_inputs)
            if proposal is None:
                return ActiveHypothesisResult(
                    HypothesisStatus.AMBIGUOUS,
                    None if len(candidates) != 1 else candidates[0],
                    tuple(observations),
                    tuple(proposals),
                    rejected,
                    len(candidates),
                    "no bounded input separates the surviving hypotheses",
                    requested_tests=len(proposals),
                    executed_tests=len(proposals),
                )
            proposals.append(proposal)
            used_inputs.add(proposal.input_values)
            expected = tuple(teacher(proposal.input_values))
            observations.append(SynthesisExample(proposal.input_values, expected))
            before = len(candidates)
            candidates = self._consistent(candidates, tuple(observations))
            rejected += before - len(candidates)

        return ActiveHypothesisResult(
            HypothesisStatus.BUDGET_EXHAUSTED,
            None,
            tuple(observations),
            tuple(proposals),
            rejected,
            len(candidates),
            "experiment budget exhausted before unique identification",
            requested_tests=len(proposals),
            executed_tests=len(proposals),
        )


def teacher_from_expression(expression) -> Teacher:
    """Create a local independent teacher for a sealed experiment."""

    def teach(values: Input) -> tuple[int, ...]:
        return evaluate(expression, values)

    return teach