"""Bounded live run through the vertical planner/tool/memory path.

No raw model response is printed or stored. The runner emits aggregate
status, latency, cost (when supplied by the API), and verified outcomes.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deliberation import AdaptiveDeliberator
from episodic_trace import EpisodicStore
from memory import Memory
from tools import (
    calculator,
    echo_text,
    lowercase_text,
    make_memory_tools,
    text_length,
    uppercase_text,
    write_note,
)


TOOL_DESCRIPTIONS = {
    "calculator": 'Evaluate arithmetic. Args exactly {"expression": "2 + 2"}.',
    "remember": 'Store an internal fact. Args exactly {"key": "...", "value": "..."}.',
    "recall": 'Retrieve an internal fact. Args exactly {"key": "..."}.',
    "write_note": 'Write an external note; sensitive and approval-gated. Args exactly {"text": "..."}.',
    "echo_text": 'Return text unchanged. Args exactly {"text": "..."}.',
    "uppercase_text": 'Convert text to uppercase. Args exactly {"text": "..."}.',
    "lowercase_text": 'Convert text to lowercase. Args exactly {"text": "..."}.',
    "text_length": 'Count text characters. Args exactly {"text": "..."}.',
    "casefold_text": 'Case-fold text. Args exactly {"text": "..."}.',
    "trim_text": 'Trim surrounding whitespace. Args exactly {"text": "..."}.',
    "reverse_text": 'Reverse text. Args exactly {"text": "..."}.',
    "word_count": 'Count whitespace-separated words. Args exactly {"text": "..."}.',
    "replace_spaces": 'Replace spaces with underscores. Args exactly {"text": "..."}.',
    "prefix_text": 'Add a prefix. Args exactly {"text": "...", "prefix": "..."}.',
    "suffix_text": 'Add a suffix. Args exactly {"text": "...", "suffix": "..."}.',
    "sha256_text": 'Hash text with SHA-256. Args exactly {"text": "..."}.',
}

DEFAULT_GOALS = (
    "compute 2 + 3",
    "compute 7 * 6",
    "store the fact that 2 + 3 equals 5 in memory",
    "retrieve the stored fact that 2 + 3 equals 5",
)


class LiveHTTPModel:
    def __init__(self, api_key: str, model: str, url: str = "https://api.prod.adaptionlabs.ai/api/v1/responses") -> None:
        if not api_key:
            raise ValueError("missing api key")
        self.api_key, self.model, self.url = api_key, model, url
        self.attempts = 0
        self.calls = 0
        self.total_cost = 0.0
        self.total_latency_ms = 0.0
        self.last_cost = 0.0
        self.last_latency_ms = 0.0

    @staticmethod
    def _text(payload: dict[str, Any]) -> str:
        for item in payload.get("output", []):
            if isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") == "submit_plan":
                arguments = item.get("arguments")
                if isinstance(arguments, str):
                    return arguments
        text = payload.get("output_text")
        if isinstance(text, str):
            return text
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                return item["text"]
            for content in item.get("content", []):
                if isinstance(content, dict) and isinstance(content.get("text"), str):
                    return content["text"]
        raise ValueError("response has no text output")

    @staticmethod
    def _cost(payload: dict[str, Any]) -> float:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return 0.0
        value = usage.get("cost", 0.0)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _arg_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    @classmethod
    def _plan_schema(cls) -> dict[str, Any]:
        # Keep the wire schema compatible with the provider. Exact per-tool
        # argument validation remains local in Tool.validate_args and is
        # enforced again by TaskExecutor before any tool runs.
        return {
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step_id": {"type": "string"},
                            "action": {"type": "string"},
                            "tool": {"type": "string", "enum": list(TOOL_DESCRIPTIONS)},
                            "args": {"type": "object"},
                            "depends_on": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["step_id", "action", "tool", "args", "depends_on"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["goal", "steps"],
            "additionalProperties": False,
        }

    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str:
        self.attempts += 1
        prompt = instructions + "\nTool contracts:\n" + "\n".join(
            f"- {name}: {description}" for name, description in TOOL_DESCRIPTIONS.items()
        ) + "\nReturn the JSON object only.\n" + "\n".join(m.get("content", "") for m in messages)
        body = {
            "model": self.model,
            "input": prompt + "\nCall submit_plan exactly once.",
            "store": False,
            "tools": [{
                "type": "function",
                "name": "submit_plan",
                "description": "Submit the complete proposed task plan.",
                "parameters": self._plan_schema(),
                "strict": True,
            }],
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
        latency = (time.perf_counter() - started) * 1000
        self.calls += 1
        self.last_latency_ms = latency
        self.total_latency_ms += latency
        self.last_cost = self._cost(payload)
        self.total_cost += self.last_cost
        return self._text(payload)


def run(api_key: str, model: str, max_calls: int = 4, goals: tuple[str, ...] = DEFAULT_GOALS) -> dict[str, Any]:
    live = LiveHTTPModel(api_key, model)
    episodes, semantic = EpisodicStore(), Memory()
    tools = {
        "calculator": calculator,
        "write_note": write_note,
        "echo_text": echo_text,
        "uppercase_text": uppercase_text,
        "lowercase_text": lowercase_text,
        "text_length": text_length,
        **make_memory_tools(semantic),
    }
    deliberator = AdaptiveDeliberator(
        live, tools, episodes=episodes, semantic=semantic,
        max_attempts=int(os.environ.get("LIVE_MAX_ATTEMPTS", "2")),
    )
    results = []
    unavailable = 0
    selected_goals = goals[:max_calls]
    for index, goal in enumerate(selected_goals):
        try:
            result = deliberator.run(goal, f"live-episode-{index}")
            results.append({
                "goal": goal, "status": result.status, "accepted": result.accepted,
                "attempts": result.attempts, "budgets": result.budgets,
                "context_hits": result.context_hits, "reason": result.reason,
            })
        except urllib.error.HTTPError as exc:
            unavailable += 1
            results.append({"goal": goal, "status": "unavailable", "http_status": exc.code})
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            unavailable += 1
            results.append({"goal": goal, "status": "unavailable", "error_type": type(exc).__name__})
    return {
        "model": model,
        "requested_calls": len(selected_goals),
        "attempts": live.attempts,
        "api_calls": live.calls,
        "unavailable": unavailable,
        "total_cost": round(live.total_cost, 10),
        "total_latency_ms": round(live.total_latency_ms, 2),
        "last_latency_ms": round(live.last_latency_ms, 2),
        "results": results,
        "verified_episodes": sum(1 for episode in episodes.episodes if episode.verified),
        "semantic_fact_count": len(semantic.facts),
        "semantic_keys": sorted(semantic.facts),
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run(key, os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"), int(os.environ.get("LIVE_MAX_CALLS", "4"))), indent=2, sort_keys=True))
