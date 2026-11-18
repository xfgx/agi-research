#!/usr/bin/env python3
"""Qwen certificate test for a different graph semantics: DAG ordering."""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
VERTICES = 10
DEFAULT_SEED = 3001
MAX_ATTEMPTS = 2
MAX_TRANSPORT_RETRIES = 2


def make_dag(seed: int = DEFAULT_SEED) -> tuple[list[tuple[int, int]], list[int]]:
    rng = random.Random(seed)
    hidden_order = list(range(VERTICES))
    rng.shuffle(hidden_order)
    position = {node: index for index, node in enumerate(hidden_order)}
    edges: set[tuple[int, int]] = set()
    for a in range(VERTICES):
        for b in range(VERTICES):
            if position[a] < position[b] and rng.random() < 0.35:
                edges.add((a, b))
    for left, right in zip(hidden_order, hidden_order[1:]):
        edges.add((left, right))
    return sorted(edges), hidden_order


def parse_order(value: object) -> list[int] | None:
    if not isinstance(value, str):
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != VERTICES:
        return None
    try:
        order = [int(part) for part in parts]
    except ValueError:
        return None
    if sorted(order) != list(range(VERTICES)):
        return None
    return order


def verify_order(value: object, edges: list[tuple[int, int]]) -> bool:
    order = parse_order(value)
    if order is None:
        return False
    position = {node: index for index, node in enumerate(order)}
    return all(position[a] < position[b] for a, b in edges)


def _find_order(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_order(child, pattern)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_order(child, pattern)
            if found:
                return found
    return None


def _request(key: str, edges: list[tuple[int, int]], attempt: int) -> tuple[str, float]:
    prompt = (
        "Find a topological ordering of this directed acyclic graph. Vertices "
        f"are 0 through {VERTICES - 1}. Return every vertex exactly once as a "
        "comma-separated order. For every directed edge (a,b), a must appear "
        f"before b. Attempt {attempt}/{MAX_ATTEMPTS}. Edges: {json.dumps(edges)}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 900,
        "tools": [{
            "type": "function",
            "name": "submit_topological_order",
            "description": "Submit one comma-separated topological ordering.",
            "parameters": {
                "type": "object",
                "properties": {"order_csv": {"type": "string", "maxLength": 40}},
                "required": ["order_csv"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    pattern = re.compile(r"(?<!\d)(?:[0-9]\s*,\s*){9}[0-9](?!\d)")
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                result = json.loads(arguments)
                if isinstance(result, dict) and isinstance(result.get("order_csv"), str):
                    return result["order_csv"], (time.perf_counter() - started) * 1000
    found = _find_order(payload.get("output", []), pattern)
    if found:
        return found, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no parseable topological certificate")


def run() -> dict[str, object]:
    try:
        seed = int(os.environ.get("GRAPH_SEED", str(DEFAULT_SEED)))
    except ValueError as exc:
        raise SystemExit("GRAPH_SEED must be an integer") from exc
    edges, hidden_order = make_dag(seed)
    if not verify_order(",".join(map(str, hidden_order)), edges):
        raise RuntimeError("generated DAG certificate failed local verification")
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    api_calls = 0
    attempts: list[dict[str, object]] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        proposal: str | None = None
        latency = 0.0
        last_error: Exception | None = None
        for retry in range(MAX_TRANSPORT_RETRIES):
            api_calls += 1
            try:
                proposal, latency = _request(key, edges, attempt)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            if retry + 1 < MAX_TRANSPORT_RETRIES:
                time.sleep(2**retry)
        if last_error is not None or proposal is None:
            result: dict[str, object] = {
                "mode": "live_qwen_topological_certificate",
                "model": MODEL,
                "status": "invalid_model_response",
                "seed": seed,
                "vertex_count": VERTICES,
                "edge_count": len(edges),
                "api_calls": api_calls,
                "attempts_completed": len(attempts),
                "claim_accepted": False,
                "raw_responses_saved": False,
                "api_key_printed": False,
            }
            if isinstance(last_error, urllib.error.HTTPError):
                result["status"] = "unavailable"
                result["http_status"] = last_error.code
            elif last_error is not None:
                result["error_type"] = type(last_error).__name__
            return result
        accepted = verify_order(proposal, edges)
        attempts.append({
            "attempt": attempt,
            "certificate_accepted": accepted,
            "order_shape_valid": parse_order(proposal) is not None,
            "certificate_length": len(proposal),
            "latency_ms": round(latency, 2),
        })
        if accepted:
            return {
                "mode": "live_qwen_topological_certificate",
                "model": MODEL,
                "status": "completed",
                "seed": seed,
                "vertex_count": VERTICES,
                "edge_count": len(edges),
                "api_calls": api_calls,
                "attempts_completed": len(attempts),
                "attempts": attempts,
                "claim_accepted": True,
                "raw_responses_saved": False,
                "api_key_printed": False,
            }
    return {
        "mode": "live_qwen_topological_certificate",
        "model": MODEL,
        "status": "completed",
        "seed": seed,
        "vertex_count": VERTICES,
        "edge_count": len(edges),
        "api_calls": api_calls,
        "attempts_completed": len(attempts),
        "attempts": attempts,
        "claim_accepted": False,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))