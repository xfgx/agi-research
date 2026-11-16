"""One bounded live autonomous episode with explicit result dataflow.

The model proposes a multi-step graph. The local runtime alone resolves refs,
executes allowlisted tools, checks outputs, and decides whether the episode is
verified. Raw model output and API credentials are never printed or stored.
"""
from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from deliberation import AdaptiveDeliberator
from episodic_trace import EpisodicStore
from live_vertical import LiveHTTPModel
from memory import Memory
from tools import assert_equal, calculator, make_memory_tools


GOAL = "Calculate 2 + 3, store the result under key answer, retrieve it, and verify it equals 5."


def run(api_key: str, model: str) -> dict[str, object]:
    live = LiveHTTPModel(api_key, model)
    episodes = EpisodicStore()
    semantic = Memory()
    tools = {
        "calculator": calculator,
        "assert_equal": assert_equal,
        **make_memory_tools(semantic),
    }
    deliberator = AdaptiveDeliberator(
        live,
        tools,
        episodes=episodes,
        semantic=semantic,
        max_attempts=2,
        max_budget=2,
    )
    unavailable: dict[str, object] | None = None
    try:
        result = deliberator.run(GOAL, "live-autonomous-dataflow")
    except urllib.error.HTTPError as exc:
        unavailable = {"status": "unavailable", "http_status": exc.code}
        result = None
    except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        unavailable = {"status": "unavailable", "error_type": type(exc).__name__}
        result = None

    latest = episodes.episodes[-1] if episodes.episodes else None
    payload: dict[str, object] = {
        "model": model,
        "goal": GOAL,
        "status": unavailable["status"] if unavailable else result.status,
        "accepted": False if unavailable else result.accepted,
        "attempts": live.attempts,
        "budgets": [] if unavailable else list(result.budgets),
        "api_calls": live.calls,
        "unavailable": unavailable,
        "cost": round(live.total_cost, 10),
        "latency_ms": round(live.total_latency_ms, 2),
        "verified_episodes": sum(1 for episode in episodes.episodes if episode.verified),
        "semantic_fact_count": len(semantic.facts),
    }
    if result is not None:
        payload["reason"] = result.reason
        payload["context_hits"] = result.context_hits
    if latest is not None:
        payload["step_count"] = len(latest.graph.steps)
        payload["tool_sequence"] = [step.tool for step in latest.graph.steps]
        payload["all_step_results_ok"] = all(item.ok for item in latest.results)
    return payload


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run(key, os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")), indent=2, sort_keys=True))
