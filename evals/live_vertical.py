"""Bounded live run through the vertical planner/tool/memory path.

No raw model response is printed or stored. The runner emits only aggregate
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
from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from memory import Memory
from tools import calculator, write_note

class LiveHTTPModel:
    def __init__(self, api_key: str, model: str, url: str = "https://api.prod.adaptionlabs.ai/api/v1/responses") -> None:
        if not api_key: raise ValueError("missing api key")
        self.api_key, self.model, self.url = api_key, model, url
        self.calls = 0; self.last_cost = 0.0; self.last_latency_ms = 0.0
    @staticmethod
    def _text(payload: dict[str, Any]) -> str:
        for item in payload.get("output", []):
            if isinstance(item, dict) and item.get("type") == "function_call" and item.get("name") == "submit_plan":
                arguments = item.get("arguments")
                if isinstance(arguments, str): return arguments
        text = payload.get("output_text")
        if isinstance(text, str): return text
        for item in payload.get("output", []):
            if not isinstance(item, dict): continue
            if isinstance(item.get("text"), str): return item["text"]
            for content in item.get("content", []):
                if isinstance(content, dict) and isinstance(content.get("text"), str): return content["text"]
        raise ValueError("response has no text output")
    @staticmethod
    def _cost(payload: dict[str, Any]) -> float:
        usage = payload.get("usage")
        if not isinstance(usage, dict): return 0.0
        value = usage.get("cost", 0.0)
        try: return float(value)
        except (TypeError, ValueError): return 0.0
    def generate(self, instructions: str, messages: list[dict[str, str]]) -> str:
        prompt = instructions + "\nReturn the JSON object only.\n" + "\n".join(m.get("content", "") for m in messages)
        plan_schema = {"type": "object", "properties": {"goal": {"type": "string"}, "steps": {"type": "array", "items": {"type": "object", "properties": {"step_id": {"type": "string"}, "action": {"type": "string"}, "tool": {"type": "string", "enum": ["calculator", "write_note"]}, "args": {"type": "object"}, "depends_on": {"type": "array", "items": {"type": "string"}}}, "required": ["step_id", "action", "tool", "args", "depends_on"], "additionalProperties": False}}}, "required": ["goal", "steps"], "additionalProperties": False}
        body = {"model": self.model, "input": prompt + "\nCall submit_plan exactly once.", "store": False, "tools": [{"type": "function", "name": "submit_plan", "description": "Submit the complete proposed task plan.", "parameters": plan_schema, "strict": True}] }
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
        self.calls += 1; self.last_latency_ms = (time.perf_counter() - started) * 1000; self.last_cost = self._cost(payload)
        return self._text(payload)

def run(api_key: str, model: str, max_calls: int = 2) -> dict[str, Any]:
    live = LiveHTTPModel(api_key, model)
    episodes, semantic = EpisodicStore(), Memory()
    runtime = AgentTaskRuntime(live, {"calculator": calculator, "write_note": write_note}, episodes=episodes, semantic=semantic)
    results = []
    unavailable = 0
    for index in range(max_calls):
        try:
            result = runtime.run("compute 2 + 3", f"live-episode-{index}")
            results.append({"status": result.status, "accepted": result.accepted, "context_hits": result.context_hits, "reason": result.reason})
        except urllib.error.HTTPError as exc:
            unavailable += 1
            results.append({"status": "unavailable", "http_status": exc.code})
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            unavailable += 1
            results.append({"status": "unavailable", "error_type": type(exc).__name__})
    return {"model": model, "requested_calls": max_calls, "api_calls": live.calls, "unavailable": unavailable, "cost": live.last_cost, "last_latency_ms": round(live.last_latency_ms, 2), "results": results, "verified_episodes": len(episodes.search("compute", verified_only=True)), "semantic_fact_present": semantic.recall("verified:compute 2 + 3") is not None}

if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key: raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run(key, os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"), int(os.environ.get("LIVE_MAX_CALLS", "2"))), indent=2, sort_keys=True))
