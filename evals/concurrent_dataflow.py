"""Bounded live check for Stage 38 concurrent multi-sink execution.

The model proposes a graph. The local planner, allowlist, validators, safety
gate, concurrent executor, and sink oracle decide whether it is accepted.
Only aggregate results are printed; model output and credentials stay private.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deliberation import AdaptiveDeliberator
from episodic_trace import EpisodicStore
from live_vertical import LiveHTTPModel
from memory import Memory
from tools import echo_text, text_length, uppercase_text


GOAL = (
    "For the exact text 'fork join', create one source value and then produce "
    "two independent terminal results: the uppercase text and its character "
    "count. Use echo_text first, then branch to uppercase_text and text_length. "
    "Do not merge the branches because both terminal results are required."
)
EXPECTED_SINK_OUTPUTS = {"FORK JOIN", "9"}


def run(api_key: str, model: str) -> dict[str, object]:
    live = LiveHTTPModel(api_key, model)
    episodes = EpisodicStore()
    tools = {
        "echo_text": echo_text,
        "uppercase_text": uppercase_text,
        "text_length": text_length,
    }
    deliberator = AdaptiveDeliberator(
        live,
        tools,
        episodes=episodes,
        semantic=Memory(),
        max_attempts=2,
        max_budget=2,
    )
    unavailable: dict[str, object] | None = None
    try:
        result = deliberator.run(GOAL, "live-concurrent-dataflow")
    except urllib.error.HTTPError as exc:
        unavailable = {"status": "unavailable", "http_status": exc.code}
        result = None
    except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        unavailable = {"status": "unavailable", "error_type": type(exc).__name__}
        result = None

    episode = episodes.episodes[-1] if episodes.episodes else None
    final = result.final if result is not None else None
    sink_pairs = dict(final.sink_results) if final is not None else {}
    return {
        "model": model,
        "status": unavailable["status"] if unavailable else result.status,
        "accepted": False if unavailable else result.accepted,
        "api_calls": live.calls,
        "cost": round(live.total_cost, 10),
        "latency_ms": round(live.total_latency_ms, 2),
        "step_count": len(episode.graph.steps) if episode else 0,
        "sink_count": len(sink_pairs),
        "sink_ids": sorted(sink_pairs),
        "sink_outputs_match": (
            len(sink_pairs) == 2
            and set(sink_pairs.values()) == EXPECTED_SINK_OUTPUTS
        ),
        "parallel_batches": (
            [list(batch) for batch in final.parallel_batches]
            if final is not None else []
        ),
        "verified_episodes": sum(1 for item in episodes.episodes if item.verified),
        "reason": (
            unavailable.get("status") if unavailable
            else result.reason if result is not None else "no result"
        ),
        "attempts": result.attempts if result is not None else 0,
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(
        run(key, os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")),
        indent=2,
        sort_keys=True,
    ))