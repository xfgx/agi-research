"""Bounded live comparison of fixed and adaptive deliberation budgets."""
from __future__ import annotations

import json
import os
import sys
import urllib.error
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deliberation import AdaptiveDeliberator, FixedBudgetDeliberator
from episodic_trace import EpisodicStore
from live_vertical import DEFAULT_GOALS, LiveHTTPModel, TOOL_DESCRIPTIONS
from memory import Memory
from tools import calculator, make_memory_tools, write_note


def _run_one(policy: str, runner: Any, goals: tuple[str, ...], episodes: EpisodicStore, semantic: Memory) -> dict[str, Any]:
    results = []
    unavailable = 0
    for index, goal in enumerate(goals):
        try:
            result = runner.run(goal, f"{policy}-episode-{index}")
            results.append({"goal": goal, "status": result.status, "accepted": result.accepted, "attempts": result.attempts, "budgets": result.budgets, "reason": result.reason})
        except urllib.error.HTTPError as exc:
            unavailable += 1
            results.append({"goal": goal, "status": "unavailable", "http_status": exc.code})
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            unavailable += 1
            results.append({"goal": goal, "status": "unavailable", "error_type": type(exc).__name__})
    return {
        "results": results,
        "unavailable": unavailable,
        "verified_episodes": sum(1 for episode in episodes.episodes if episode.verified),
        "semantic_fact_count": len(semantic.facts),
    }


def run(api_key: str, model: str, goals: tuple[str, ...] = DEFAULT_GOALS[:3]) -> dict[str, Any]:
    def make_tools(memory: Memory) -> dict[str, Any]:
        return {"calculator": calculator, "write_note": write_note, **make_memory_tools(memory)}

    fixed_model = LiveHTTPModel(api_key, model)
    adaptive_model = LiveHTTPModel(api_key, model)
    fixed_episodes, fixed_memory = EpisodicStore(), Memory()
    adaptive_episodes, adaptive_memory = EpisodicStore(), Memory()
    fixed = FixedBudgetDeliberator(fixed_model, make_tools(fixed_memory), budget=2, episodes=fixed_episodes, semantic=fixed_memory)
    adaptive = AdaptiveDeliberator(adaptive_model, make_tools(adaptive_memory), max_attempts=2, max_budget=2, episodes=adaptive_episodes, semantic=adaptive_memory)
    fixed_result = _run_one("fixed", fixed, goals, fixed_episodes, fixed_memory)
    adaptive_result = _run_one("adaptive", adaptive, goals, adaptive_episodes, adaptive_memory)
    return {
        "model": model,
        "goals": list(goals),
        "fixed_budget": 2,
        "adaptive_schedule": [1, 2],
        "fixed": {**fixed_result, "api_calls": fixed_model.calls, "attempts": fixed_model.attempts, "total_cost": round(fixed_model.total_cost, 10), "total_latency_ms": round(fixed_model.total_latency_ms, 2)},
        "adaptive": {**adaptive_result, "api_calls": adaptive_model.calls, "attempts": adaptive_model.attempts, "total_cost": round(adaptive_model.total_cost, 10), "total_latency_ms": round(adaptive_model.total_latency_ms, 2)},
        "comparison_note": "Equal task set and equal maximum budget, not equal realized API calls; interpret as a pilot, not a capability claim.",
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run(key, os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")), indent=2, sort_keys=True))
