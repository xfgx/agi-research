#!/usr/bin/env python3
"""Relative freeze/reveal acceptance over two independent held-out batches."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_model import HistoryForwardModel, collect_phase1_data
from relative_acceptance import (
    RelativeAcceptanceSession,
    future_batch_from_trajectory,
)


def run_acceptance() -> dict[str, object]:
    train, test = collect_phase1_data(
        train_count=64, test_count=32, steps=40
    )
    model = HistoryForwardModel().fit(train)
    # The stronger action-only alternative is the promotion baseline. A
    # candidate that beats only persistence must not become trusted.
    alternative = HistoryForwardModel().fit(train, use_history=False)
    input_batches = []
    output_batches = []
    for index, trajectory in enumerate(test[:2]):
        future_inputs, future_outputs = future_batch_from_trajectory(
            f"seed-{index}", 90_000 + index, trajectory.observations, trajectory.actions
        )
        input_batches.append(future_inputs)
        output_batches.append(future_outputs)
    training_fingerprints = [
        # The learner only commits to public training input identities.
        future_batch_from_trajectory(
            f"train-{index}",
            80_000 + index,
            trajectory.observations,
            trajectory.actions,
        )[0].fingerprint()
        for index, trajectory in enumerate(train[:2])
    ]
    session = RelativeAcceptanceSession(
        training_input_fingerprints=training_fingerprints
    )
    commitment = session.freeze(
        model_version="phase1-history-v1",
        candidate=model,
        alternative=alternative,
        batches=input_batches,
    )
    result = session.reveal(output_batches)
    return {
        "phase": 1,
        "mode": "relative_freeze_reveal",
        "batches": len(input_batches),
        "commitment_hash_present": bool(commitment),
        "status": result.status,
        "accepted": result.accepted,
        "candidate": result.candidate.__dict__ if result.candidate else None,
        "alternative": (
            result.alternative.__dict__ if result.alternative else None
        ),
        "events": list(result.events),
        "criterion": {
            "no_exact_match_oracle": True,
            "freeze_before_reveal": result.events[:2] == ("freeze", "reveal"),
            "one_way_close": result.status != "ready",
            "passed": result.accepted,
            "expected_for_current_model": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_acceptance(), indent=2, sort_keys=True))