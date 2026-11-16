"""Freeze/reveal contract for relative, oracle-free model acceptance.

The contract compares a candidate forward model with an alternative on
independently generated future action sequences.  It never asks for a correct
answer and never accepts on a model-supplied ``verified`` field.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence

from forward_model import (
    Distribution,
    HistoryForwardModel,
    PersistenceBaseline,
    action_token,
    observation_token,
)
from world import Action, Observation


@dataclass(frozen=True)
class FutureInputBatch:
    """Inputs visible before reveal; outputs are intentionally absent."""

    batch_id: str
    seed: int
    history: tuple[Observation, ...]
    actions: tuple[Action, ...]

    def fingerprint(self) -> str:
        encoded = json.dumps(
            {
                "batch_id": self.batch_id,
                "seed": self.seed,
                "history": [item.to_dict() for item in self.history],
                "actions": [item.to_dict() for item in self.actions],
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FutureObservationBatch:
    batch_id: str
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class ModelScore:
    log_loss: float
    calibration_error: float
    transitions: int


class RelativeStatus(str):
    READY = "ready"
    VERIFIED_RELATIVE = "verified_relative"
    REJECTED = "rejected"
    INVALID_RUN = "invalid_run"


@dataclass(frozen=True)
class RelativeCheck:
    status: str
    accepted: bool
    candidate: ModelScore | None
    alternative: ModelScore | None
    commitment_hash: str | None
    reason: str
    events: tuple[str, ...]


class RelativeAcceptanceSession:
    """One-way relative acceptance with explicit freeze-before-reveal."""

    def __init__(
        self,
        *,
        training_input_fingerprints: Sequence[str] = (),
        calibration_tolerance: float = 0.02,
        minimum_log_loss_margin: float = 1e-9,
    ) -> None:
        if calibration_tolerance < 0 or minimum_log_loss_margin < 0:
            raise ValueError("tolerances must be non-negative")
        self._training = set(training_input_fingerprints)
        self._calibration_tolerance = calibration_tolerance
        self._margin = minimum_log_loss_margin
        self._status = "open"
        self._commitment_hash: str | None = None
        self._frozen: tuple[
            tuple[Distribution, ...], tuple[Distribution, ...]
        ] | None = None
        self._events: list[str] = []

    def freeze(
        self,
        *,
        model_version: str,
        candidate: HistoryForwardModel,
        alternative: HistoryForwardModel | PersistenceBaseline,
        batches: Sequence[FutureInputBatch],
    ) -> str:
        if self._status != "open":
            raise RuntimeError("freeze is allowed only once while session is open")
        if not batches:
            raise ValueError("at least one future batch is required")
        fingerprints = [batch.fingerprint() for batch in batches]
        if len(set(fingerprints)) != len(fingerprints):
            self._invalidate("duplicate future input batch")
        if self._training.intersection(fingerprints):
            self._invalidate("future inputs overlap training inputs")
        encoded = json.dumps(
            {
                "model_version": model_version,
                "batches": fingerprints,
                "candidate": candidate.__class__.__name__,
                "alternative": alternative.__class__.__name__,
            },
            sort_keys=True,
        ).encode()
        self._commitment_hash = hashlib.sha256(encoded).hexdigest()
        candidate_predictions: list[Distribution] = []
        alternative_predictions: list[Distribution] = []
        for batch in batches:
            candidate_predictions.extend(
                candidate.forecast(batch.history, batch.actions)
            )
            alternative_predictions.extend(
                alternative.forecast(batch.history, batch.actions)
            )
        self._frozen = (tuple(candidate_predictions), tuple(alternative_predictions))
        self._events.append("freeze")
        self._status = "frozen"
        return self._commitment_hash

    def reveal(
        self, outputs: Sequence[FutureObservationBatch]
    ) -> RelativeCheck:
        if self._status != "frozen" or self._frozen is None:
            return self._invalid_result("reveal requires a valid prior freeze")
        if not outputs:
            return self._invalid_result("at least one output batch is required")
        actual = [
            observation_token(observation)
            for batch in outputs
            for observation in batch.observations
        ]
        candidate_predictions, alternative_predictions = self._frozen
        if len(actual) != len(candidate_predictions):
            return self._invalid_result("output count does not match frozen inputs")
        self._events.append("reveal")
        candidate_score = _score(candidate_predictions, actual)
        alternative_score = _score(alternative_predictions, actual)
        candidate_wins = (
            candidate_score.log_loss + self._margin
            < alternative_score.log_loss
        )
        calibrated = (
            candidate_score.calibration_error
            <= alternative_score.calibration_error
            + self._calibration_tolerance
        )
        accepted = candidate_wins and calibrated
        self._status = "closed"
        status = (
            RelativeStatus.VERIFIED_RELATIVE
            if accepted
            else RelativeStatus.REJECTED
        )
        return RelativeCheck(
            status=status,
            accepted=accepted,
            candidate=candidate_score,
            alternative=alternative_score,
            commitment_hash=self._commitment_hash,
            reason=(
                "candidate strictly beats alternative and calibration is "
                "not degraded"
                if accepted
                else "relative log-loss or calibration criterion failed"
            ),
            events=tuple(self._events),
        )

    def _invalidate(self, reason: str) -> None:
        self._status = "invalid"
        self._events.append("invalid")
        raise ValueError(reason)

    def _invalid_result(self, reason: str) -> RelativeCheck:
        self._status = "invalid"
        self._events.append("invalid")
        return RelativeCheck(
            status=RelativeStatus.INVALID_RUN,
            accepted=False,
            candidate=None,
            alternative=None,
            commitment_hash=self._commitment_hash,
            reason=reason,
            events=tuple(self._events),
        )


def _score(
    distributions: Sequence[Distribution], actual: Sequence[str]
) -> ModelScore:
    losses: list[float] = []
    confidences: list[float] = []
    correct: list[bool] = []
    for distribution, target in zip(distributions, actual):
        probability = distribution.get(target, 0.0)
        losses.append(-math.log(max(probability, 1e-12)))
        predicted, confidence = max(
            distribution.items(), key=lambda item: (item[1], item[0])
        )
        confidences.append(confidence)
        correct.append(predicted == target)
    calibration = 0.0
    for bucket in range(10):
        members = [
            index
            for index, confidence in enumerate(confidences)
            if bucket / 10 <= confidence < (bucket + 1) / 10
            or (bucket == 9 and confidence == 1)
        ]
        if members:
            accuracy = sum(correct[index] for index in members) / len(members)
            mean_confidence = sum(confidences[index] for index in members) / len(
                members
            )
            calibration += len(members) / len(confidences) * abs(
                accuracy - mean_confidence
            )
    return ModelScore(
        log_loss=sum(losses) / len(losses),
        calibration_error=calibration,
        transitions=len(losses),
    )


def future_batch_from_trajectory(
    batch_id: str,
    seed: int,
    history: Sequence[Observation],
    actions: Sequence[Action],
    *,
    warmup: int = 8,
    horizon: int = 24,
) -> tuple[FutureInputBatch, FutureObservationBatch]:
    if len(history) != len(actions):
        raise ValueError("history and actions must have equal lengths")
    if len(history) < warmup + horizon:
        raise ValueError("trajectory is shorter than warmup plus horizon")
    return (
        FutureInputBatch(
            batch_id=batch_id,
            seed=seed,
            history=tuple(history[:warmup]),
            actions=tuple(actions[warmup : warmup + horizon]),
        ),
        FutureObservationBatch(
            batch_id=batch_id,
            observations=tuple(history[warmup : warmup + horizon]),
        ),
    )