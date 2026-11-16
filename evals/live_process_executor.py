"""Bounded live model check through the Stage 39 process executor."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from live_vertical import LiveHTTPModel
from memory import Memory
from process_executor import ProcessLimits, make_process_tools


GOAL = (
    "For the exact text 'Process DAG', create one source value and then "
    "produce five independent terminal results: uppercase text, lowercase "
    "text, reversed text, word count, and SHA-256 text hash. Use echo_text "
    "first and branch to the five listed primitives. Keep all five terminal "
    "results because this is a multi-sink task."
)
EXPECTED_OUTPUTS = {
    "PROCESS DAG",
    "process dag",
    "GAD ssecorP",
    "2",
    hashlib.sha256(b"Process DAG").hexdigest(),
}
TOOLS = (
    "echo_text",
    "uppercase_text",
    "lowercase_text",
    "reverse_text",
    "word_count",
    "sha256_text",
)


def run(api_key: str, model: str) -> dict[str, object]:
    live = LiveHTTPModel(api_key, model)
    episodes = EpisodicStore()
    runtime = AgentTaskRuntime(
        live,
        make_process_tools(TOOLS),
        episodes=episodes,
        semantic=Memory(),
        max_workers=4,
        process_isolated=True,
        process_limits=ProcessLimits(
            timeout_seconds=2.0,
            memory_bytes=128 * 1024 * 1024,
        ),
    )
    unavailable: dict[str, object] | None = None
    try:
        result = runtime.run(GOAL, "live-process-executor")
    except urllib.error.HTTPError as exc:
        unavailable = {"status": "unavailable", "http_status": exc.code}
        result = None
    except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        unavailable = {"status": "unavailable", "error_type": type(exc).__name__}
        result = None
    outputs = [output for _, output in result.sink_results] if result else []
    return {
        "model": model,
        "status": unavailable["status"] if unavailable else result.status,
        "accepted": False if unavailable else result.accepted,
        "api_calls": live.calls,
        "cost": round(live.total_cost, 10),
        "latency_ms": round(live.total_latency_ms, 2),
        "step_count": len(episodes.episodes[-1].graph.steps) if episodes.episodes else 0,
        "sink_count": len(outputs),
        "sink_outputs_match": len(outputs) == 5 and set(outputs) == EXPECTED_OUTPUTS,
        "parallel_batches": (
            [list(batch) for batch in result.parallel_batches]
            if result else []
        ),
        "verified_episodes": sum(1 for item in episodes.episodes if item.verified),
        "reason": unavailable.get("status") if unavailable else result.reason,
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