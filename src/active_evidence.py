"""Active evidence acquisition for conservative skill learning.

The usual version-space gate can abstain when several programs remain
consistent with the observations.  This module adds a different capability:
instead of guessing, it chooses a *safe probe* whose possible answers split
the remaining hypotheses as much as possible.

The important distinction is epistemic.  A probe is useful only when the
current evidence leaves genuinely different predictions.  If the hypotheses
are observationally equivalent on the allowed domain, the selector returns
``None`` rather than spending another call to learn an unobservable
distinction.

This is a small, executable research hypothesis, not a general experiment
planner.  It is deliberately restricted to the arithmetic VersionSpace.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from version_space import Hypothesis, VersionSpace, apply_hypothesis


@dataclass(frozen=True)
class Probe:
    """A candidate question and its predicted outcome partition."""

    operator: str
    operands: tuple[int, int]
    outcomes: tuple[tuple[int, tuple[Hypothesis, ...]], ...]
    expected_remaining: float

    @property
    def task(self) -> str:
        left, right = self.operands
        return f"{left} {self.operator} {right}"

    @property
    def disagreement(self) -> int:
        return len(self.outcomes)


def _partition(
    hypotheses: set[Hypothesis], operands: tuple[int, int]
) -> dict[int, tuple[Hypothesis, ...]] | None:
    groups: dict[int, list[Hypothesis]] = {}
    for hypothesis in hypotheses:
        value = apply_hypothesis(hypothesis, list(operands))
        if value is None:
            return None
        groups.setdefault(value, []).append(hypothesis)
    return {
        value: tuple(sorted(group, key=lambda item: item.slots))
        for value, group in groups.items()
    }


def select_probe(
    gate: VersionSpace,
    operator: str,
    *,
    operand_domain: range = range(-5, 6),
) -> Probe | None:
    """Select a minimum-risk probe that maximizes expected information gain.

    Hypotheses are treated as equally likely because this gate has no
    calibrated prior.  For a candidate partition with group sizes ``n_i`` and
    ``N`` total hypotheses, the expected number of survivors after asking the
    question is ``sum(n_i*n_i)/N``.  Lower is better.  Ties prefer smaller
    operands and then lexicographic order for deterministic replay.

    A probe is returned only if at least two distinct outcomes are possible.
    This prevents wasting evidence on distinctions that the current domain
    cannot observe (for example ``p0*p1`` versus ``p1*p0``).
    """
    hypotheses = gate.spaces.get(operator, set())
    if len(hypotheses) < 2:
        return None

    candidates: list[Probe] = []
    for left in operand_domain:
        for right in operand_domain:
            operands = (left, right)
            groups = _partition(hypotheses, operands)
            if groups is None or len(groups) < 2:
                continue
            total = len(hypotheses)
            expected = sum(len(group) ** 2 for group in groups.values()) / total
            outcomes = tuple(
                (value, groups[value]) for value in sorted(groups)
            )
            candidates.append(Probe(operator, operands, outcomes, expected))

    if not candidates:
        return None
    return min(
        candidates,
        key=lambda probe: (
            probe.expected_remaining,
            max(abs(value) for value in probe.operands),
            sum(abs(value) for value in probe.operands),
            probe.operands,
        ),
    )


def probe_entropy(probe: Probe) -> float:
    """Return Shannon entropy of the probe's predicted outcomes."""
    total = sum(len(group) for _, group in probe.outcomes)
    return -sum(
        (len(group) / total) * math.log2(len(group) / total)
        for _, group in probe.outcomes
    )