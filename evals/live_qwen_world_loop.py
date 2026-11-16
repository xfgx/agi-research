#!/usr/bin/env python3
"""Run Qwen as an action policy inside the persistent local worlds.

This uses the product-facing world loop rather than a task-specific planner:
Qwen receives public consequences one turn at a time, chooses the next action,
and may stop. Hidden state is used only after the episode for evaluation.
"""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from world import NumericDynamicsWorld, ProtocolWorld, RelationalWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"


def _run_one(api_key: str, world_name: str, seed: int) -> dict[str, object]:
    if world_name == "relational":
        world = RelationalWorld(seed)
        actions = tuple(RelationalWorld.ACTIONS)
        help_text = {
            "wait": "argument empty",
            "inspect": "argument container: atrium, bunker, or courtyard",
            "open": "argument container: atrium, bunker, or courtyard",
            "move": "argument object:container, e.g. amber:atrium",
            "probe": "argument integer from 0 through 15",
        }
        goal = "Move the object amber into the atrium. Open the destination if needed."
        success = lambda: any(
            name == "amber" and container == "atrium"
            for name, container in world._audit_hidden_state().locations
        )
        model = QwenActionModel(api_key, MODEL, ENDPOINT, help_text)
    elif world_name == "numeric":
        world = NumericDynamicsWorld(seed)
        actions = tuple(NumericDynamicsWorld.ACTIONS)
        goal = "Drive the hidden physical system to a positive position band. Measure consequences and stop only when evidence supports success."
        model = QwenActionModel(api_key, MODEL, ENDPOINT)
        success = lambda: world._audit_hidden_state().position > 3
    else:
        world = ProtocolWorld(seed)
        actions = tuple(ProtocolWorld.ACTIONS)
        help_text = {
            "connect": "argument empty",
            "send": "argument one of PING, DATA, CLOSE",
            "flush": "argument empty",
            "wait": "argument empty",
        }
        goal = "Establish the protocol, send DATA, flush it successfully, then stop."
        model = QwenActionModel(api_key, MODEL, ENDPOINT, help_text)
        state = world._audit_hidden_state()
        success = lambda: (
            world._audit_hidden_state().connected
            and world._audit_hidden_state().buffer_size == 0
            and world._audit_hidden_state().sequence > state.sequence
        )

    episode = run_episode(model, world, goal, actions, max_steps=8)
    return {
        "world": world_name,
        "seed": seed,
        "model": MODEL,
        "status": "completed",
        "success": bool(success()),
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
    seeds = tuple(
        int(item)
        for item in os.environ.get("LIVE_WORLD_SEEDS", "71").split(",")
        if item.strip()
    )
    results = []
    for seed in seeds:
        for world_name in ("relational", "numeric", "protocol"):
            try:
                results.append(_run_one(key, world_name, seed=seed))
            except urllib.error.HTTPError as exc:
                results.append({"world": world_name, "seed": seed, "model": MODEL, "status": "unavailable", "http_status": exc.code})
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                results.append({"world": world_name, "seed": seed, "model": MODEL, "status": "unavailable", "error_type": type(exc).__name__})
    return {
        "mode": "live_qwen_persistent_world_loop",
        "model": MODEL,
        "worlds": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
