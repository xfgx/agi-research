#!/usr/bin/env python3
"""Bounded Qwen long-horizon mission with one evaluator-only disturbance."""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from complex_mission_world import ComplexMissionWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
SEEDS = (251, 263, 277, 281)
GOAL = (
    "Complete the mission in order: find and deliver the parcel to delta; "
    "then open the mailbox at delta, write the message ORBIT, send it, and "
    "read a confirmed receipt. Do not stop before both delivery and receipt."
)
HELP = {
    "scan": "argument empty",
    "travel": "argument one of hub, dock, delta",
    "take": "argument empty",
    "place": "argument exactly delta",
    "open_mailbox": "argument empty; only works after delivery at delta",
    "write_message": "argument message text; use ORBIT",
    "send_message": "argument empty",
    "read_receipt": "argument empty",
}


def run_one(key: str, seed: int) -> dict[str, object]:
    world = ComplexMissionWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, HELP)
    injected = False

    def disturbance(step, _world):
        nonlocal injected
        if step == 4:
            world.inject_disturbance()
            injected = True

    episode = run_episode(
        model,
        world,
        GOAL,
        tuple(ComplexMissionWorld.ACTIONS),
        max_steps=18,
        after_step=disturbance,
    )
    state = world._audit_hidden_state()
    success = bool(state.delivered and state.receipt)
    return {
        "seed": seed,
        "model": MODEL,
        "success": success,
        "recovery_success": bool(injected and success),
        "disturbance_injected": injected,
        "delivered": state.delivered,
        "receipt": state.receipt,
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
    for seed in SEEDS:
        try:
            results.append(run_one(key, seed))
        except urllib.error.HTTPError as exc:
            results.append({"seed": seed, "model": MODEL, "status": "unavailable", "http_status": exc.code})
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            results.append({"seed": seed, "model": MODEL, "status": "unavailable", "error_type": type(exc).__name__})
    return {
        "mode": "live_qwen_complex_mission_recovery",
        "model": MODEL,
        "world": "complex_mission_world",
        "episodes": results,
        "episode_count": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))