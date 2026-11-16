#!/usr/bin/env python3
"""Paired fresh-copy/no-disturbance control for generated missions."""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generated_mission_world import GeneratedMissionWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
SEEDS = (291, 303, 315, 327)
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


def run_one(key: str, seed: int, condition: str) -> dict[str, object]:
    world = GeneratedMissionWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    spec = world.spec
    goal = (
        f"Discover the route, deliver the hidden parcel to {spec.target}, then "
        f"open the mailbox, write {spec.message}, send it, and read a confirmed "
        "receipt. Do not stop until delivery and receipt are both confirmed."
    )
    injected = False

    def disturbance(step, _world):
        nonlocal injected
        if step == 4:
            world.inject_disturbance()
            injected = True

    hook = disturbance if condition == "disturbance" else None
    episode = run_episode(
        model,
        world,
        goal,
        tuple(GeneratedMissionWorld.ACTIONS),
        max_steps=18,
        after_step=hook,
    )
    state = world._audit_hidden_state()
    success = bool(
        state.delivered and state.receipt and state.message == spec.message
    )
    return {
        "condition": condition,
        "seed": seed,
        "target": spec.target,
        "message": spec.message,
        "model": MODEL,
        "fresh_model_instance": True,
        "success": success,
        "disturbance_injected": injected,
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
    results = []
    for condition in ("fresh_copy_no_disturbance", "disturbance"):
        for seed in SEEDS:
            try:
                results.append(run_one(key, seed, condition))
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
        "mode": "live_qwen_generated_mission_controls",
        "model": MODEL,
        "episode_count": len(results),
        "episodes": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))