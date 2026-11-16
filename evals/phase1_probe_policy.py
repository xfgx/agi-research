#!/usr/bin/env python3
"""Compare random data with evaluator-owned structured probing traces."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import HistoryForwardModel, PersistenceBaseline, evaluate_forecaster
from world import (
    Action,
    NumericDynamicsWorld,
    ProtocolWorld,
    RelationalWorld,
    run_action_episode,
)


def sequence_for(factory):
    if factory is NumericDynamicsWorld:
        block = (
            Action("push_right"),
            Action("push_right"),
            Action("wait"),
            Action("wait"),
            Action("push_left"),
            Action("push_left"),
            Action("measure"),
            Action("wait"),
        )
    elif factory is ProtocolWorld:
        block = (
            Action("connect"),
            Action("send", "PING"),
            Action("send", "DATA"),
            Action("flush"),
            Action("wait"),
            Action("connect"),
            Action("send", "CLOSE"),
            Action("flush"),
        )
    else:
        block = (
            Action("open", "atrium"),
            Action("move", "amber:atrium"),
            Action("inspect", "atrium"),
            Action("wait"),
            Action("open", "bunker"),
            Action("move", "cobalt:bunker"),
            Action("inspect", "bunker"),
            Action("wait"),
        )
    return block * 5


def evaluate_policy(factory):
    actions = sequence_for(factory)
    train = tuple(
        run_action_episode(factory(seed=100_000 + index), actions)
        for index in range(64)
    )
    test = tuple(
        run_action_episode(factory(seed=110_000 + index), actions)
        for index in range(32)
    )
    history = HistoryForwardModel().fit(train)
    action_only = HistoryForwardModel().fit(train, use_history=False)
    persistence = PersistenceBaseline(history._vocabulary)
    metrics = {
        "history_model": evaluate_forecaster(history, test).to_dict(),
        "action_only": evaluate_forecaster(action_only, test).to_dict(),
        "persistence": evaluate_forecaster(persistence, test).to_dict(),
    }
    return {
        "metrics": metrics,
        "history_beats_action_only": (
            metrics["history_model"]["log_loss"]
            < metrics["action_only"]["log_loss"]
        ),
    }


def run_probe_policy() -> dict[str, object]:
    worlds = {
        "relational": RelationalWorld,
        "numeric_dynamics": NumericDynamicsWorld,
        "protocol": ProtocolWorld,
    }
    return {
        "phase": 1,
        "mode": "structured_probe_collection_ablation",
        "worlds": {name: evaluate_policy(factory) for name, factory in worlds.items()},
    }


if __name__ == "__main__":
    print(json.dumps(run_probe_policy(), indent=2, sort_keys=True))