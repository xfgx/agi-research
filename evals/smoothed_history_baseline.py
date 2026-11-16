#!/usr/bin/env python3
"""Commit B: shrinkage baseline before any learned belief model."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from bayes_filter_ceiling import collect_finite_prior_data  # noqa: E402
from forward_model import (  # noqa: E402
    HistoryForwardModel,
    SmoothedHistoryBaseline,
    evaluate_forecaster,
    evaluate_teacher_forced,
)
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402


def run_smoothed_baseline() -> dict[str, object]:
    prior = tuple(range(32))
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
        test = collect_finite_prior_data(
            factory,
            prior_seeds=prior,
            count=16,
            steps=40,
            seed_offset=16,
            action_offset=140_000,
        )
        history = HistoryForwardModel().fit(train)
        smoothed = SmoothedHistoryBaseline().fit(train)
        action_only = HistoryForwardModel().fit(train, use_history=False)
        result[name] = {
            "history_train_teacher_forced": evaluate_teacher_forced(
                history, train
            ).log_loss,
            "history_test_teacher_forced": evaluate_teacher_forced(
                history, test
            ).log_loss,
            "history_test_recursive": evaluate_forecaster(
                history, test
            ).log_loss,
            "smoothed_train_teacher_forced": evaluate_teacher_forced(
                smoothed, train
            ).log_loss,
            "smoothed_test_teacher_forced": evaluate_teacher_forced(
                smoothed, test
            ).log_loss,
            "smoothed_test_recursive": evaluate_forecaster(
                smoothed, test
            ).log_loss,
            "action_only_train_teacher_forced": evaluate_teacher_forced(
                action_only, train
            ).log_loss,
            "action_only_test_teacher_forced": evaluate_teacher_forced(
                action_only, test
            ).log_loss,
        }
    return {
        "phase": 1,
        "mode": "smoothed_history_baseline",
        "prior_size": len(prior),
        "train_episodes_per_world": 32,
        "test_episodes_per_world": 16,
        "worlds": result,
        "interpretation": (
            "Shrinkage is a required baseline before attributing gains to "
            "latent-state inference."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_smoothed_baseline(), indent=2, sort_keys=True))