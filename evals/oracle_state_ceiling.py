#!/usr/bin/env python3
"""Diagnostic ceiling: public history versus evaluator-only state features.

The oracle-state path is evaluator-only. It is not an agent interface and
cannot be promoted. Its purpose is to distinguish an uninformative world from
a model that fails to recover a useful state.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import (
    HistoryForwardModel,
    evaluate_forecaster,
    evaluate_teacher_forced,
    observation_token,
)
from world import (
    NumericDynamicsWorld,
    ProtocolWorld,
    RelationalWorld,
    Trajectory,
)


def collect_audited(factory, *, count: int, steps: int, agent_offset: int):
    rows = []
    trajectories = []
    for index in range(count):
        world = factory(seed=120_000 + index)
        rng = __import__("random").Random(agent_offset + index)
        actions = []
        observations = []
        for _ in range(steps):
            action = factory.random_action(rng)
            actions.append(action)
            oracle_distribution = world._audit_prediction_distribution(action)
            observations.append(world.step(action))
            rows.append(
                (
                    None,
                    action,
                    observations[-1],
                    oracle_distribution,
                )
            )
        trajectories.append(
            Trajectory(
                tuple(actions),
                tuple(observations),
                world._audit_state_digest(),
                world._audit_hidden_state().latent_key,
            )
        )
    return tuple(trajectories), tuple(rows)


def score_oracle(rows):
    import math

    losses = []
    for _feature, _action, observation, distribution in rows:
        losses.append(
            -math.log(
                max(distribution.get(observation_token(observation), 0), 1e-12)
            )
        )
    return sum(losses) / len(losses)


def run_ceiling() -> dict[str, object]:
    result = {}
    for name, factory in (
        ("relational", RelationalWorld),
        ("numeric_dynamics", NumericDynamicsWorld),
        ("protocol", ProtocolWorld),
    ):
        train_trajectories, train_rows = collect_audited(
            factory, count=64, steps=40, agent_offset=130_000
        )
        test_trajectories, test_rows = collect_audited(
            factory, count=32, steps=40, agent_offset=140_000
        )
        history = HistoryForwardModel().fit(train_trajectories)
        action_only = HistoryForwardModel().fit(
            train_trajectories, use_history=False
        )
        result[name] = {
            "oracle_state_teacher_forced": score_oracle(test_rows),
            "action_only_teacher_forced": evaluate_teacher_forced(
                action_only, test_trajectories
            ).log_loss,
            "history_teacher_forced": evaluate_teacher_forced(
                history, test_trajectories
            ).log_loss,
            "action_only_recursive": evaluate_forecaster(
                action_only, test_trajectories
            ).log_loss,
            "history_recursive": evaluate_forecaster(
                history, test_trajectories
            ).log_loss,
            "oracle_is_evaluator_only": True,
        }
    return {
        "phase": 1,
        "mode": "oracle_state_ceiling",
        "worlds": result,
        "interpretation": (
            "The oracle-state path is a diagnostic ceiling, not an agent "
            "interface or an acceptance source."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_ceiling(), indent=2, sort_keys=True))