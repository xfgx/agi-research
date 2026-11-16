#!/usr/bin/env python3
"""Qwen continual-memory ablation on generated mission recombinations.

The training episode contributes only public action names and public event
names. Test episodes use fresh model instances, so any difference is due to
the explicitly supplied episodic memory rather than hidden model state.
"""
from __future__ import annotations

import json
import os
import random
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generated_mission_world import GeneratedMissionWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
TRAIN_SEED = 291
TEST_SEEDS = (303, 315, 327)
CONDITIONS = ("fresh_copy", "ordered_memory", "shuffled_memory")
HELP = {
    "scan": "argument empty",
    "travel": "argument one of hub, dock, delta",
    "take": "argument empty",
    "place": "argument target location: hub, delta",
    "open_mailbox": "argument empty; only after delivery",
    "write_message": "argument one of ORBIT, NOVA, LUNA",
    "send_message": "argument empty",
    "read_receipt": "argument empty",
}


def _goal(world: GeneratedMissionWorld) -> str:
    return (
        f"Discover the route, deliver the hidden parcel to {world.spec.target}, "
        f"then open the mailbox, write {world.spec.message}, send it, and read "
        "a confirmed receipt. Do not stop until delivery and receipt are both "
        "confirmed."
    )


def _memory_text(training_episode) -> tuple[str, str]:
    actions = [action.name for action in training_episode.actions]
    events = [
        str(observation.payload.get("event", "unknown"))
        for observation in training_episode.observations
    ]
    ordered = (
        "PUBLIC EPISODIC MEMORY FROM A PRIOR MISSION. "
        "It contains only action names and public event names; adapt arguments "
        "to the current goal and observations. Ordered action pattern: "
        + " -> ".join(actions)
        + ". Ordered event pattern: "
        + " -> ".join(events)
    )
    shuffled_actions = list(actions)
    random.Random(731).shuffle(shuffled_actions)
    shuffled_events = list(events)
    random.Random(947).shuffle(shuffled_events)
    shuffled = (
        "PUBLIC EPISODIC MEMORY FROM A PRIOR MISSION. "
        "The same public items are deliberately shuffled; infer the current "
        "order from current observations. Shuffled action items: "
        + ", ".join(shuffled_actions)
        + ". Shuffled event items: "
        + ", ".join(shuffled_events)
    )
    return ordered, shuffled


def _run_test(
    key: str,
    seed: int,
    condition: str,
    ordered_memory: str,
    shuffled_memory: str,
) -> dict[str, object]:
    world = GeneratedMissionWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    memory = (
        ""
        if condition == "fresh_copy"
        else ordered_memory if condition == "ordered_memory" else shuffled_memory
    )
    goal = _goal(world) + ("\n" + memory if memory else "")
    episode = run_episode(
        model,
        world,
        goal,
        tuple(GeneratedMissionWorld.ACTIONS),
        max_steps=18,
    )
    state = world._audit_hidden_state()
    success = bool(
        state.delivered and state.receipt and state.message == world.spec.message
    )
    return {
        "condition": condition,
        "seed": seed,
        "target": world.spec.target,
        "message": world.spec.message,
        "model": MODEL,
        "fresh_model_instance": True,
        "memory_source": "none" if not memory else condition,
        "success": success,
        "steps": len(episode.actions),
        "stopped_by_model": episode.stopped_by_model,
        "step_budget_exhausted": episode.exhausted,
        "invalid_action": episode.invalid_action,
        "api_calls": model.calls,
        "latency_ms": round(model.total_latency_ms, 2),
    }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    training_world = GeneratedMissionWorld(TRAIN_SEED)
    training_model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    training_episode = run_episode(
        training_model,
        training_world,
        _goal(training_world),
        tuple(GeneratedMissionWorld.ACTIONS),
        max_steps=18,
    )
    ordered_memory, shuffled_memory = _memory_text(training_episode)
    results = []
    for condition in CONDITIONS:
        for seed in TEST_SEEDS:
            try:
                results.append(
                    _run_test(
                        key, seed, condition, ordered_memory, shuffled_memory
                    )
                )
            except urllib.error.HTTPError as exc:
                results.append({
                    "condition": condition,
                    "seed": seed,
                    "status": "unavailable",
                    "http_status": exc.code,
                })
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                results.append({
                    "condition": condition,
                    "seed": seed,
                    "status": "unavailable",
                    "error_type": type(exc).__name__,
                })
    return {
        "mode": "live_qwen_continual_memory_ablation",
        "model": MODEL,
        "train_seed": TRAIN_SEED,
        "test_seeds": list(TEST_SEEDS),
        "training_steps": len(training_episode.actions),
        "training_api_calls": training_model.calls,
        "episodes": results,
        "episode_count": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))