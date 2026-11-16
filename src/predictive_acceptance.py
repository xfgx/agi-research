"""Predictive acceptance with an explicit freeze/reveal contract.

The contract separates three things that are easy to conflate:

* future inputs are generated independently and frozen before outputs exist;
* a candidate predicts those inputs;
* a separate reveal supplies all outputs at once.

The result can promote a provisional hypothesis to verified, but only after
exact prediction of every disjoint future task. A mismatch permanently fails
the episode; it cannot trigger re-selection.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from active_hypothesis import ActiveHypothesisResult, HypothesisStatus


class PredictiveRunStatus(str, Enum):
    READY = "ready"
    VERIFIED_ACCEPT = "verified_accept"
    MISMATCH = "mismatch"
    INVALID_RUN = "invalid_run"


@dataclass(frozen=True)
class FutureInputBatch:
    seed: int
    inputs: tuple[tuple[int, ...], ...]


class FutureInputGenerator:
    """Independent deterministic generator for future evaluation inputs."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def generate(self, count: int = 4) -> FutureInputBatch:
        if not 1 <= count <= 64:
            raise ValueError("future task count must be between 1 and 64")
        rng = random.Random(self.seed)
        inputs: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        while len(inputs) < count:
            size = rng.randint(2, 5)
            candidate = tuple(rng.randint(-10, 10) for _ in range(size))
            if candidate not in seen:
                seen.add(candidate)
                inputs.append(candidate)
        return FutureInputBatch(self.seed, tuple(inputs))


def _program_repr(program: object) -> str:
    name = getattr(program, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(program, str) and program:
        return program
    raise ValueError("program must have a stable representation")


def _hash_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FreezeCommitment:
    program_hash: str
    inputs_hash: str
    commitment_hash: str
    input_count: int


@dataclass(frozen=True)
class PredictiveCheck:
    status: PredictiveRunStatus
    accepted: bool
    failed: bool
    matched: int
    total: int
    commitment: FreezeCommitment | None
    reason: str
    events: tuple[str, ...]


class PredictiveAcceptanceSession:
    """One-shot freeze/reveal state machine for one provisional candidate."""

    def __init__(
        self,
        training_inputs: Iterable[tuple[int, ...]],
        experiment_inputs: Iterable[tuple[int, ...]],
        prior_episode_experiments: Iterable[tuple[int, ...]] = (),
    ) -> None:
        self._training = frozenset(tuple(item) for item in training_inputs)
        self._experiments = frozenset(tuple(item) for item in experiment_inputs)
        self._prior = frozenset(tuple(item) for item in prior_episode_experiments)
        self._commitment: FreezeCommitment | None = None
        self._program: str | None = None
        self._state = "open"
        self._events: list[str] = []
        self._predictions: tuple[tuple[int, ...], ...] = ()

    @property
    def commitment(self) -> FreezeCommitment | None:
        return self._commitment

    @property
    def events(self) -> tuple[str, ...]:
        return tuple(self._events)

    def _invalid(self, reason: str) -> PredictiveCheck:
        self._state = "invalid"
        self._events.append("invalid")
        return PredictiveCheck(
            PredictiveRunStatus.INVALID_RUN,
            False,
            True,
            0,
            0,
            self._commitment,
            reason,
            tuple(self._events),
        )

    def freeze(
        self,
        program: object,
        future_inputs: FutureInputBatch | Iterable[tuple[int, ...]],
        predict: Callable[[tuple[int, ...]], tuple[int, ...]],
    ) -> PredictiveCheck:
        if self._state != "open":
            return self._invalid("freeze is not the first open transition")
        try:
            program_repr = _program_repr(program)
            inputs = (
                future_inputs.inputs
                if isinstance(future_inputs, FutureInputBatch)
                else tuple(tuple(item) for item in future_inputs)
            )
        except (TypeError, ValueError):
            return self._invalid("malformed freeze payload")
        if not inputs or len(set(inputs)) != len(inputs):
            return self._invalid("future inputs must be non-empty and unique")
        forbidden = self._training | self._experiments | self._prior
        if forbidden & set(inputs):
            return self._invalid("future inputs overlap prior evidence")
        try:
            predictions = tuple(tuple(predict(item)) for item in inputs)
        except Exception:
            return self._invalid("candidate could not predict future inputs")
        program_hash = hashlib.sha256(program_repr.encode()).hexdigest()
        inputs_hash = _hash_json([list(item) for item in sorted(inputs)])
        commitment_hash = _hash_json({
            "program_hash": program_hash,
            "inputs_hash": inputs_hash,
        })
        self._program = program_repr
        self._predictions = predictions
        self._commitment = FreezeCommitment(
            program_hash, inputs_hash, commitment_hash, len(inputs)
        )
        self._state = "frozen"
        self._events.append("freeze")
        return PredictiveCheck(
            PredictiveRunStatus.READY,
            False,
            False,
            0,
            len(inputs),
            self._commitment,
            "candidate frozen before output reveal",
            tuple(self._events),
        )

    def reveal(self, future_outputs: Iterable[tuple[int, ...]]) -> PredictiveCheck:
        if self._state != "frozen" or self._commitment is None:
            return self._invalid("outputs revealed before a valid freeze")
        outputs = tuple(tuple(item) for item in future_outputs)
        if len(outputs) != self._commitment.input_count:
            return self._invalid("future output count does not match commitment")
        matched = sum(
            prediction == actual
            for prediction, actual in zip(self._predictions, outputs)
        )
        self._events.append("reveal")
        self._state = "closed"
        if matched != self._commitment.input_count:
            return PredictiveCheck(
                PredictiveRunStatus.MISMATCH,
                False,
                True,
                matched,
                self._commitment.input_count,
                self._commitment,
                "future prediction mismatch; episode permanently failed",
                tuple(self._events),
            )
        return PredictiveCheck(
            PredictiveRunStatus.VERIFIED_ACCEPT,
            True,
            False,
            matched,
            self._commitment.input_count,
            self._commitment,
            "all frozen future predictions matched",
            tuple(self._events),
        )


def promote_if_verified(
    result: ActiveHypothesisResult,
    check: PredictiveCheck,
) -> ActiveHypothesisResult:
    """Return a verified result only for a successful predictive check."""

    if (
        result.status is not HypothesisStatus.PROVISIONAL_ACCEPT
        or result.hypothesis is None
        or not check.accepted
    ):
        return result
    return ActiveHypothesisResult(
        HypothesisStatus.VERIFIED_ACCEPT,
        result.hypothesis,
        result.observations,
        result.proposed_tests,
        result.rejected_overfit_candidates,
        1,
        "independent future tasks matched exactly",
        result.requested_tests,
        result.executed_tests,
    )