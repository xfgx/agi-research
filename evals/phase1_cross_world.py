#!/usr/bin/env python3
"""Run Phase 1 on two mechanically different world implementations."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import (
    HistoryForwardModel,
    PersistenceBaseline,
    collect_phase1_data,
    evaluate_forecaster,
    evaluate_teacher_forced,
)
from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld


def evaluate_world(factory):
    train, test = collect_phase1_data(
        train_count=64, test_count=32, steps=40, world_factory=factory
    )
    history_model = HistoryForwardModel().fit(train)
    action_only = HistoryForwardModel().fit(train, use_history=False)
    shuffled = HistoryForwardModel().fit(train, shuffle_history_seed=12345)
    persistence = PersistenceBaseline(history_model._vocabulary)
    metrics = {
        "history_model": evaluate_forecaster(history_model, test).to_dict(),
        "history_model_teacher_forced": evaluate_teacher_forced(
            history_model, test
        ).to_dict(),
        "shuffled_history_teacher_forced": evaluate_teacher_forced(
            shuffled, test
        ).to_dict(),
        "action_only_teacher_forced": evaluate_teacher_forced(
            action_only, test
        ).to_dict(),
        "action_only": evaluate_forecaster(action_only, test).to_dict(),
        "shuffled_history": evaluate_forecaster(shuffled, test).to_dict(),
        "persistence": evaluate_forecaster(persistence, test).to_dict(),
    }
    history_loss = metrics["history_model"]["log_loss"]
    return {
        "metrics": metrics,
        "diagnostic": {
            "teacher_forced_history_gain_vs_shuffled": (
                metrics["shuffled_history_teacher_forced"]["log_loss"]
                - metrics["history_model_teacher_forced"]["log_loss"]
            ),
            "recursive_history_penalty_vs_teacher_forced": (
                metrics["history_model"]["log_loss"]
                - metrics["history_model_teacher_forced"]["log_loss"]
            ),
        },
        "criterion": {
            "beats_action_only": history_loss < metrics["action_only"]["log_loss"],
            "beats_shuffled_history": history_loss
            < metrics["shuffled_history"]["log_loss"],
            "beats_persistence": history_loss < metrics["persistence"]["log_loss"],
            "passed": (
                history_loss < metrics["action_only"]["log_loss"]
                and history_loss < metrics["shuffled_history"]["log_loss"]
                and history_loss < metrics["persistence"]["log_loss"]
            ),
        },
    }


def run_cross_world() -> dict[str, object]:
    results = {
        "relational": evaluate_world(RelationalWorld),
        "numeric_dynamics": evaluate_world(NumericDynamicsWorld),
        "protocol": evaluate_world(ProtocolWorld),
    }
    return {
        "phase": 1,
        "mode": "cross_world_ablation",
        "worlds": results,
        "all_worlds_passed": all(
            result["criterion"]["passed"] for result in results.values()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_cross_world(), indent=2, sort_keys=True))