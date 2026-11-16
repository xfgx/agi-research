#!/usr/bin/env python3
"""Phase 0 world difficulty and decoder audit."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from world import MajorityStateDecoder, RelationalWorld, run_random_episode


def run_audit(
    *, train_count: int = 64, test_count: int = 128, steps: int = 32
) -> dict[str, object]:
    if train_count < 2 or test_count < 1:
        raise ValueError("train_count and test_count must be positive")
    train = tuple(
        run_random_episode(
            RelationalWorld(seed=10_000 + index),
            agent_seed=20_000 + index,
            steps=steps,
        )
        for index in range(train_count)
    )
    test = tuple(
        run_random_episode(
            RelationalWorld(seed=30_000 + index),
            agent_seed=40_000 + index,
            steps=steps,
        )
        for index in range(test_count)
    )
    decoder = MajorityStateDecoder()
    decoder.fit(train)
    state_accuracy = sum(
        decoder.predict_state_digest(trace.public_history())
        == trace.hidden_state_digest
        for trace in test
    ) / len(test)
    key_accuracy = sum(
        decoder.predict_latent_key(trace.public_history()) == trace.latent_key
        for trace in test
    ) / len(test)
    return {
        "phase": 0,
        "world": "relational_hidden_state",
        "steps_per_episode": steps,
        "train_episodes": train_count,
        "test_episodes": test_count,
        "decoder": "majority_public_history_decoder",
        "full_state_exact_accuracy": state_accuracy,
        "latent_key_exact_accuracy": key_accuracy,
        "random_latent_key_chance": 1 / 2**16,
        "criterion": {
            "state_accuracy_threshold": 0.10,
            "passed": state_accuracy < 0.10,
            "interpretation": (
                "bounded random-agent traces do not reconstruct the full "
                "hidden state; this is an empirical audit, not a proof of "
                "computational impossibility"
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2, sort_keys=True))