#!/usr/bin/env python3
"""Learned-belief diagnostic with performance and OOD-safe promotion gates."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from bayes_filter_ceiling import collect_finite_prior_data  # noqa: E402
from belief_model import DiscreteBeliefModel  # noqa: E402
from forward_model import (  # noqa: E402
    SmoothedHistoryBaseline,
    evaluate_forecaster,
    evaluate_teacher_forced,
    observation_token,
)
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


def _calibration(confidences, correct) -> float:
    if not confidences:
        return 0.0
    error = 0.0
    for bucket in range(10):
        members = [
            index
            for index, confidence in enumerate(confidences)
            if bucket / 10 <= confidence < (bucket + 1) / 10
            or (bucket == 9 and confidence == 1.0)
        ]
        if members:
            accuracy = sum(correct[index] for index in members) / len(members)
            mean_confidence = sum(confidences[index] for index in members) / len(
                members
            )
            error += len(members) / len(confidences) * abs(
                accuracy - mean_confidence
            )
    return error


def evaluate_belief(model, trajectories, *, teacher_forced, horizon):
    warmup = 8
    losses = []
    confidences = []
    correct = []
    for trajectory in trajectories:
        belief = model.initial_belief()
        for index in range(warmup):
            belief = model.update_belief(
                belief, trajectory.actions[index], trajectory.observations[index]
            )
        for index in range(warmup, warmup + horizon):
            next_belief, distribution = model.predict_from_belief(
                belief, trajectory.actions[index]
            )
            target = observation_token(trajectory.observations[index])
            probability = distribution.get(target, 0.0)
            losses.append(-math.log(max(probability, 1e-12)))
            predicted, confidence = max(
                distribution.items(), key=lambda item: (item[1], item[0])
            )
            confidences.append(confidence)
            correct.append(predicted == target)
            belief = (
                model.update_belief(
                    belief,
                    trajectory.actions[index],
                    trajectory.observations[index],
                )
                if teacher_forced
                else next_belief
            )
    return {
        "log_loss": sum(losses) / len(losses),
        "calibration_error": _calibration(confidences, correct),
        "top1_accuracy": sum(correct) / len(correct),
        "transitions": len(losses),
    }


def _surprises(model, trajectories, *, horizon=8):
    reports = []
    for trajectory in trajectories:
        belief = model.initial_belief()
        for index in range(8):
            belief = model.update_belief(
                belief, trajectory.actions[index], trajectory.observations[index]
            )
        values = []
        confidences = []
        for index in range(8, 8 + horizon):
            next_belief, distribution = model.predict_from_belief(
                belief, trajectory.actions[index]
            )
            target = observation_token(trajectory.observations[index])
            probability = distribution.get(target, 0.0)
            values.append(-math.log(max(probability, 1e-12)))
            confidences.append(max(distribution.values()))
            belief = model.update_belief(
                belief, trajectory.actions[index], trajectory.observations[index]
            )
        reports.append((values, confidences))
    return reports


def _quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a quantile of an empty sequence")
    index = min(len(ordered) - 1, int(fraction * len(ordered)))
    return ordered[index]


def ood_report(model, validation, ood):
    validation_rows = _surprises(model, validation)
    threshold = _quantile(
        [value for values, _confidences in validation_rows for value in values],
        0.95,
    )
    def summarize(rows):
        episode_flags = [
            any(value > threshold for value in values) for values, _ in rows
        ]
        values = [value for values, _ in rows for value in values]
        confidences = [c for _values, cs in rows for c in cs]
        return {
            "episode_detection_rate": sum(episode_flags) / len(episode_flags),
            "mean_surprise": sum(values) / len(values),
            "mean_confidence": sum(confidences) / len(confidences),
            "episodes": len(episode_flags),
        }
    return {
        "threshold": threshold,
        "validation": summarize(validation_rows),
        "ood": summarize(_surprises(model, ood)),
    }


def run_learned_belief_gate() -> dict[str, object]:
    prior = tuple(range(32))
    ood_seeds = tuple(range(32, 40))
    result = {}
    for name, factory in (
        ("relational", RelationalWorld),
        ("numeric_dynamics", NumericDynamicsWorld),
        ("protocol", ProtocolWorld),
    ):
        train = collect_finite_prior_data(
            factory,
            prior_seeds=prior,
            count=32,
            steps=40,
            seed_offset=0,
            action_offset=130_000,
        )
        validation = collect_finite_prior_data(
            factory,
            prior_seeds=prior,
            count=16,
            steps=40,
            seed_offset=8,
            action_offset=140_000,
        )
        test = collect_finite_prior_data(
            factory,
            prior_seeds=prior,
            count=16,
            steps=40,
            seed_offset=16,
            action_offset=150_000,
        )
        ood = collect_finite_prior_data(
            factory,
            prior_seeds=ood_seeds,
            count=8,
            steps=16,
            seed_offset=0,
            action_offset=160_000,
        )
        baseline = SmoothedHistoryBaseline().fit(train)
        belief = DiscreteBeliefModel(n_states=3, iterations=12).fit(train)
        horizons = {}
        criteria = []
        for horizon in (1, 4, 24):
            candidate_teacher = evaluate_belief(
                belief, test, teacher_forced=True, horizon=horizon
            )
            candidate_recursive = evaluate_belief(
                belief, test, teacher_forced=False, horizon=horizon
            )
            baseline_teacher = evaluate_teacher_forced(
                baseline, test, horizon=horizon
            ).to_dict()
            baseline_recursive = evaluate_forecaster(
                baseline, test, horizon=horizon
            ).to_dict()
            horizons[str(horizon)] = {
                "belief_teacher_forced": candidate_teacher,
                "belief_recursive": candidate_recursive,
                "smoothed_teacher_forced": baseline_teacher,
                "smoothed_recursive": baseline_recursive,
            }
            criteria.extend(
                [
                    candidate_teacher["log_loss"] < baseline_teacher["log_loss"],
                    candidate_recursive["log_loss"]
                    < baseline_recursive["log_loss"],
                ]
            )
        ood = ood_report(belief, validation, ood)
        calibration_ok = all(
            horizons[str(horizon)]["belief_recursive"]["calibration_error"]
            <= horizons[str(horizon)]["smoothed_recursive"][
                "calibration_error"
            ]
            + 0.02
            for horizon in (1, 4, 24)
        )
        ood_safe = (
            ood["ood"]["episode_detection_rate"] >= 0.5
            and ood["validation"]["episode_detection_rate"] <= 0.20
        )
        result[name] = {
            "horizons": horizons,
            "ood": ood,
            "promotion": {
                "performance_all_horizons": all(criteria),
                "calibration_ok": calibration_ok,
                "ood_safe": ood_safe,
                "promoted": all(criteria) and calibration_ok and ood_safe,
                "reasons": [
                    reason
                    for reason, passed in (
                        ("candidate did not beat smoothed baseline at every horizon", all(criteria)),
                        ("calibration degraded beyond tolerance", calibration_ok),
                        ("OOD detection contract failed", ood_safe),
                    )
                    if not passed
                ],
            },
        }
    return {
        "phase": 1,
        "mode": "learned_belief_promotion_gate",
        "prior_size": len(prior),
        "ood_episode_count_per_world": len(ood_seeds),
        "gate": {
            "horizons": [1, 4, 24],
            "strictly_better_than_smoothed": True,
            "max_calibration_regression": 0.02,
            "min_ood_detection_rate": 0.5,
            "max_validation_false_positive_rate": 0.20,
        },
        "worlds": result,
    }


if __name__ == "__main__":
    print(json.dumps(run_learned_belief_gate(), indent=2, sort_keys=True))