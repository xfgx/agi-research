#!/usr/bin/env python3
"""Qwen self-goal and action transfer across new withheld-world mechanics."""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from withheld_family import BalanceWorld, MailboxWorld  # noqa: E402
from world_agent_runtime import QwenActionModel, run_self_directed_episode  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"


def run_mailbox(key: str, seed: int) -> dict[str, object]:
    world = MailboxWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, {
        "inspect": "argument empty",
        "open": "argument empty",
        "write": "argument short message text",
        "send": "argument empty",
        "read": "argument empty",
    })
    goal, episode = run_self_directed_episode(
        model, world, MailboxWorld.GOALS,
        lambda target: f"{target.replace('_', ' ')} in the mailbox. Explore and stop after confirmation.",
        tuple(MailboxWorld.ACTIONS), max_steps=10,
    )
    state = world._audit_hidden_state()
    success = state.sent if goal.startswith("send message") else state.receipt
    return _summary("mailbox", seed, model, episode, success, goal)


def run_balance(key: str, seed: int) -> dict[str, object]:
    world = BalanceWorld(seed)
    model = QwenActionModel(key, MODEL, ENDPOINT, {
        "measure": "argument empty",
        "add_left": "argument empty",
        "add_right": "argument empty",
        "drain_left": "argument empty",
        "drain_right": "argument empty",
    })
    goal, episode = run_self_directed_episode(
        model, world, BalanceWorld.GOALS,
        lambda target: f"{target.replace('_', ' ')} in the two-level system. Measure consequences and stop after confirmation.",
        tuple(BalanceWorld.ACTIONS), max_steps=10,
    )
    state = world._audit_hidden_state()
    success = state.left == state.right if goal.startswith("balance levels") else state.left >= 2 and state.right >= 2
    return _summary("balance", seed, model, episode, success, goal)


def _summary(world: str, seed: int, model, episode, success: bool, goal: str) -> dict[str, object]:
    return {
        "world": world,
        "seed": seed,
        "model": MODEL,
        "selected_goal": goal.split(".", 1)[0],
        "status": "completed",
        "success": bool(success),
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
    for world_name, runner in (("mailbox", run_mailbox), ("balance", run_balance)):
        for seed in (127, 139):
            last_error = None
            for attempt in range(2):
                try:
                    result = runner(key, seed)
                    result["attempts"] = attempt + 1
                    results.append(result)
                    last_error = None
                    break
                except urllib.error.HTTPError as exc:
                    last_error = {"http_status": exc.code}
                except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                    last_error = {"error_type": type(exc).__name__}
            if last_error is not None:
                results.append({
                    "world": world_name,
                    "seed": seed,
                    "model": MODEL,
                    "status": "unavailable",
                    "attempts": 2,
                    **last_error,
                })
    return {
        "mode": "live_qwen_self_goal_family",
        "model": MODEL,
        "episodes": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
