#!/usr/bin/env python3
"""Live Qwen self-goal versus random-goal ablation on withheld worlds.

Both conditions use the same Qwen action policy and step budget.  The only
difference is who selects the public goal: Qwen or a deterministic seeded
random baseline.  Hidden state is inspected only after each episode.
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

from withheld_family import BalanceWorld, MailboxWorld  # noqa: E402
from world_agent_runtime import (  # noqa: E402
    QwenActionModel,
    run_episode,
    run_self_directed_episode,
)

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
DEFAULT_SEEDS = (127, 139)


def _mailbox(key: str, seed: int, condition: str) -> dict[str, object]:
    world = MailboxWorld(seed)
    targets = MailboxWorld.GOALS
    model = QwenActionModel(
        key,
        MODEL,
        ENDPOINT,
        {
            "inspect": "argument empty",
            "open": "argument empty",
            "write": "argument short message",
            "send": "argument empty",
            "read": "argument empty",
        },
    )
    if condition == "self_goal":
        goal, episode = run_self_directed_episode(
            model,
            world,
            targets,
            lambda target: (
                f"{target.replace('_', ' ')} in the mailbox. "
                "Explore and stop after observable confirmation."
            ),
            tuple(MailboxWorld.ACTIONS),
            max_steps=10,
        )
    else:
        target = random.Random(900 + seed).choice(targets)
        goal = (
            f"{target.replace('_', ' ')} in the mailbox. "
            "Explore and stop after observable confirmation."
        )
        episode = run_episode(
            model, world, goal, tuple(MailboxWorld.ACTIONS), max_steps=10
        )
    state = world._audit_hidden_state()
    success = state.sent if goal.startswith("send message") else state.receipt
    return {
        "world": "mailbox",
        "condition": condition,
        "seed": seed,
        "model": MODEL,
        "status": "completed",
        "selected_goal": goal.split(".", 1)[0],
        "success": bool(success),
        "steps": len(episode.actions),
        "stopped_by_model": episode.stopped_by_model,
        "budget_exhausted": episode.exhausted,
        "invalid_action": episode.invalid_action,
        "api_calls": model.calls,
        "latency_ms": round(model.total_latency_ms, 2),
    }


def _balance(key: str, seed: int, condition: str) -> dict[str, object]:
    world = BalanceWorld(seed)
    targets = BalanceWorld.GOALS
    model = QwenActionModel(
        key,
        MODEL,
        ENDPOINT,
        {
            "measure": "argument empty",
            "add_left": "argument empty",
            "add_right": "argument empty",
            "drain_left": "argument empty",
            "drain_right": "argument empty",
        },
    )
    if condition == "self_goal":
        goal, episode = run_self_directed_episode(
            model,
            world,
            targets,
            lambda target: (
                f"{target.replace('_', ' ')} in the two-level system. "
                "Measure consequences and stop after observable confirmation."
            ),
            tuple(BalanceWorld.ACTIONS),
            max_steps=10,
        )
    else:
        target = random.Random(1700 + seed).choice(targets)
        goal = (
            f"{target.replace('_', ' ')} in the two-level system. "
            "Measure consequences and stop after observable confirmation."
        )
        episode = run_episode(
            model, world, goal, tuple(BalanceWorld.ACTIONS), max_steps=10
        )
    state = world._audit_hidden_state()
    success = (
        state.left == state.right
        if goal.startswith("balance levels")
        else state.left >= 2 and state.right >= 2
    )
    return {
        "world": "balance",
        "condition": condition,
        "seed": seed,
        "model": MODEL,
        "status": "completed",
        "selected_goal": goal.split(".", 1)[0],
        "success": bool(success),
        "steps": len(episode.actions),
        "stopped_by_model": episode.stopped_by_model,
        "budget_exhausted": episode.exhausted,
        "invalid_action": episode.invalid_action,
        "api_calls": model.calls,
        "latency_ms": round(model.total_latency_ms, 2),
    }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    raw_seeds = os.environ.get("LIVE_SEEDS")
    seeds = (
        tuple(int(item.strip()) for item in raw_seeds.split(",") if item.strip())
        if raw_seeds
        else DEFAULT_SEEDS
    )
    if not 1 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds):
        raise SystemExit("LIVE_SEEDS must contain 1-5 unique integer seeds")
    results = []
    for condition in ("self_goal", "random_goal"):
        for seed in seeds:
            for world_name, runner in (("mailbox", _mailbox), ("balance", _balance)):
                try:
                    results.append(runner(key, seed, condition))
                except urllib.error.HTTPError as exc:
                    results.append(
                        {
                            "world": world_name,
                            "condition": condition,
                            "seed": seed,
                            "status": "unavailable",
                            "http_status": exc.code,
                        }
                    )
                except (TimeoutError, OSError) as exc:
                    results.append(
                        {
                            "world": world_name,
                            "condition": condition,
                            "seed": seed,
                            "status": "unavailable",
                            "error_type": type(exc).__name__,
                        }
                    )
                except (ValueError, json.JSONDecodeError) as exc:
                    results.append(
                        {
                            "world": world_name,
                            "condition": condition,
                            "seed": seed,
                            "status": "invalid_model_response",
                            "error_type": type(exc).__name__,
                        }
                    )
    return {
        "mode": "live_qwen_goal_selection_ablation",
        "model": MODEL,
        "seeds": list(seeds),
        "episodes": results,
        "episode_count": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))