"""Fail-closed support contract for finite-prior evaluator models.

Non-zero posterior mass only means that the observations are compatible with
the declared prior. It does not prove that the real initial state came from
that prior. This module keeps that distinction explicit and prevents a
finite-prior filter from being promoted as an open-world model.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from forward_model import observation_token


class SupportStatus(str, Enum):
    PRIOR_CONDITIONAL = "prior_conditional"
    OUT_OF_PRIOR_DETECTED = "out_of_prior_detected"


@dataclass(frozen=True)
class SupportEvidence:
    status: SupportStatus
    predictive_probability: float
    predictive_entropy: float
    posterior_support_count: int
    promotion_allowed: bool
    reason: str


class PriorOODGuard:
    """Wrap an evaluator filter with a fail-closed support contract."""

    def __init__(self, bayes_filter) -> None:
        self.bayes_filter = bayes_filter
        self.reset()

    def reset(self) -> None:
        self.bayes_filter.reset()
        self.status = SupportStatus.PRIOR_CONDITIONAL
        self.events: list[SupportEvidence] = []

    @staticmethod
    def _entropy(distribution: dict[str, float]) -> float:
        return -sum(
            probability * math.log(probability)
            for probability in distribution.values()
            if probability > 0
        )

    def observe(self, action, observation) -> SupportEvidence:
        """Condition on an observed consequence and return support evidence."""

        distribution = self.bayes_filter.predict_distribution(action)
        target = observation_token(observation)
        probability = distribution.get(target, 0.0)
        try:
            self.bayes_filter.condition(action, observation)
        except RuntimeError:
            self.status = SupportStatus.OUT_OF_PRIOR_DETECTED
            evidence = SupportEvidence(
                status=self.status,
                predictive_probability=probability,
                predictive_entropy=self._entropy(distribution),
                posterior_support_count=0,
                promotion_allowed=False,
                reason="observed consequence has zero mass under declared prior",
            )
            self.events.append(evidence)
            return evidence

        evidence = SupportEvidence(
            status=SupportStatus.PRIOR_CONDITIONAL,
            predictive_probability=probability,
            predictive_entropy=self._entropy(distribution),
            posterior_support_count=len(self.bayes_filter._particles),
            # Compatibility with a finite prior is never a support
            # certificate; promotion requires an independent coverage proof.
            promotion_allowed=False,
            reason=(
                "observation is compatible with the declared prior, but "
                "initial-state support is not independently certified"
            ),
        )
        self.events.append(evidence)
        return evidence

    def predict_and_advance(self, action) -> dict[str, float]:
        """Advance open-loop while preserving the conditional-only status."""

        distribution = self.bayes_filter.predict_distribution(action)
        self.bayes_filter.advance_without_observation(action)
        return distribution

    @property
    def promotion_allowed(self) -> bool:
        return False