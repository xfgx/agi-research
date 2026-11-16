#!/usr/bin/env python3
"""Commit B2: prior scaling and out-of-prior diagnostics."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from bayes_filter_ceiling import (  # noqa: E402
    FinitePriorBayesFilter,
    collect_finite_prior_data,
    evaluate_filter,
    evaluate_state_oracle,
)
from forward_model import observation_token  # noqa: E402
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


def scale_prior(factory, prior_size: int) -> dict[str, float | int]:
    prior = tuple(range(prior_size))
    test = collect_finite_prior_data(
        factory,
        prior_seeds=prior,
        count=2,
        steps=16,
        seed_offset=0,
        action_offset=180_000,
    )
    bayes_filter = FinitePriorBayesFilter(factory, prior)
    return {
        "prior_size": prior_size,
        "oracle_teacher_forced": evaluate_state_oracle(
            factory, prior, test, seed_offset=0, warmup=4, horizon=8
        ),
        "filter_teacher_forced": evaluate_filter(
            bayes_filter, test, teacher_forced=True, warmup=4, horizon=8
        ),
        "filter_recursive": evaluate_filter(
            bayes_filter, test, teacher_forced=False, warmup=4, horizon=8
        ),
    }


def out_of_prior(factory, *, declared_size: int = 32) -> dict[str, object]:
    declared = tuple(range(declared_size))
    outside = tuple(range(declared_size, declared_size + 8))
    test = collect_finite_prior_data(
        factory,
        prior_seeds=outside,
        count=8,
        steps=16,
        seed_offset=0,
        action_offset=190_000,
    )
    bayes_filter = FinitePriorBayesFilter(factory, declared)
    misses = []
    scored_losses = []
    scored_confidences = []
    for trajectory in test:
        bayes_filter.reset()
        warmup = 4
        horizon = 8
        warmup_failed = False
        for index in range(warmup):
            try:
                bayes_filter.condition(
                    trajectory.actions[index], trajectory.observations[index]
                )
            except RuntimeError:
                warmup_failed = True
                break
        first_miss = 0 if warmup_failed else None
        miss_confidence = None
        miss_nll = None
        if not warmup_failed:
            for index in range(warmup, warmup + horizon):
                distribution = bayes_filter.predict_distribution(
                    trajectory.actions[index]
                )
                target = observation_token(trajectory.observations[index])
                probability = distribution.get(target, 0.0)
                scored_losses.append(-math.log(max(probability, 1e-12)))
                scored_confidences.append(max(distribution.values()))
                try:
                    bayes_filter.condition(
                        trajectory.actions[index], trajectory.observations[index]
                    )
                except RuntimeError:
                    first_miss = index
                    miss_confidence = max(distribution.values())
                    miss_nll = -math.log(max(probability, 1e-12))
                    break
        misses.append((first_miss, miss_confidence, miss_nll))

    detected = [row for row in misses if row[0] is not None]
    return {
        "declared_prior_size": declared_size,
        "outside_episode_count": len(test),
        "finite_prior_promotion_allowed": False,
        "out_of_prior_detected_rate": len(detected) / len(misses),
        "mean_first_miss_step": (
            sum(row[0] for row in detected) / len(detected) if detected else None
        ),
        "mean_confidence_at_miss": (
            sum(row[1] for row in detected if row[1] is not None)
            / len([row for row in detected if row[1] is not None])
            if any(row[1] is not None for row in detected)
            else None
        ),
        "mean_nll_at_miss": (
            sum(row[2] for row in detected if row[2] is not None)
            / len([row for row in detected if row[2] is not None])
            if any(row[2] is not None for row in detected)
            else None
        ),
        "mean_scored_nll_before_stop": (
            sum(scored_losses) / len(scored_losses) if scored_losses else None
        ),
        "mean_confidence_before_stop": (
            sum(scored_confidences) / len(scored_confidences)
            if scored_confidences
            else None
        ),
    }


def run_prior_robustness() -> dict[str, object]:
    result = {}
    for name, factory in (
        ("relational", RelationalWorld),
        ("numeric_dynamics", NumericDynamicsWorld),
        ("protocol", ProtocolWorld),
    ):
        result[name] = {
            "prior_scaling": [
                scale_prior(factory, prior_size)
                for prior_size in (32, 256, 2048)
            ],
            "out_of_prior": out_of_prior(factory),
        }
    return {
        "phase": 1,
        "mode": "prior_robustness",
        "interpretation": (
            "A finite-prior filter is a ceiling only relative to its declared "
            "prior; these tests measure scaling and explicit prior misses."
        ),
        "worlds": result,
    }


if __name__ == "__main__":
    print(json.dumps(run_prior_robustness(), indent=2, sort_keys=True))