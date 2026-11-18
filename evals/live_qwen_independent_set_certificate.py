#!/usr/bin/env python3
"""Qwen certificate experiment for exact maximum-independent-set search."""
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
VERTICES = 12
DEFAULT_SEED = 4001
MAX_ATTEMPTS = 2
MAX_TRANSPORT_RETRIES = 2


def make_graph(seed: int = DEFAULT_SEED) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [
        (a, b)
        for a in range(VERTICES)
        for b in range(a + 1, VERTICES)
        if rng.random() < 0.30
    ]


def exact_optimum(edges: list[tuple[int, int]]) -> int:
    adjacent = [0] * VERTICES
    for a, b in edges:
        adjacent[a] |= 1 << b
        adjacent[b] |= 1 << a
    best = 0
    for mask in range(1 << VERTICES):
        size = mask.bit_count()
        if size <= best:
            continue
        if all(not (mask >> a & 1 and mask >> b & 1) for a, b in edges):
            best = size
    return best


def parse_set(value: object) -> list[int] | None:
    if not isinstance(value, str):
        return None
    bits = value.strip()
    if len(bits) != VERTICES or any(bit not in "01" for bit in bits):
        return None
    return [int(bit) for bit in bits]


def verify_set(value: object, edges: list[tuple[int, int]], optimum: int) -> bool:
    bits = parse_set(value)
    if bits is None or sum(bits) != optimum:
        return False
    return all(not (bits[a] and bits[b]) for a, b in edges)


def _find_bits(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_bits(child, pattern)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_bits(child, pattern)
            if found:
                return found
    return None


def _request(key: str, edges: list[tuple[int, int]], optimum: int, attempt: int) -> tuple[str, float]:
    prompt = (
        "Find a maximum independent set of this undirected graph. Vertices are "
        f"0 through {VERTICES - 1}. Return a {VERTICES}-character bit vector "
        "in vertex order: bit 1 means selected, 0 means not selected. Selected "
        "vertices must contain no edge; maximize the number of selected "
        f"vertices. Attempt {attempt}/{MAX_ATTEMPTS}. Edges: {json.dumps(edges)}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 1200,
        "tools": [{
            "type": "function",
            "name": "submit_independent_set",
            "description": "Submit one exact maximum-independent-set bit vector.",
            "parameters": {
                "type": "object",
                "properties": {"bits": {"type": "string", "maxLength": VERTICES}},
                "required": ["bits"],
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
    pattern = re.compile(r"(?<![01])[01]{" + str(VERTICES) + r"}(?![01])")
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                result = json.loads(arguments)
                if isinstance(result, dict) and isinstance(result.get("bits"), str):
                    return result["bits"], (time.perf_counter() - started) * 1000
    found = _find_bits(payload.get("output", []), pattern)
    if found:
        return found, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no independent-set certificate")


def run() -> dict[str, object]:
    try:
        seed = int(os.environ.get("GRAPH_SEED", str(DEFAULT_SEED)))
    except ValueError as exc:
        raise SystemExit("GRAPH_SEED must be an integer") from exc
    edges = make_graph(seed)
    optimum = exact_optimum(edges)
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    attempts: list[dict[str, object]] = []
    api_calls = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        proposal: str | None = None
        latency = 0.0
        last_error: Exception | None = None
        for retry in range(MAX_TRANSPORT_RETRIES):
            api_calls += 1
            try:
                proposal, latency = _request(key, edges, optimum, attempt)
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
                "mode": "live_qwen_independent_set_certificate",
                "model": MODEL,
                "status": "invalid_model_response",
                "seed": seed,
                "vertex_count": VERTICES,
                "edge_count": len(edges),
                "exact_optimum": optimum,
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
        accepted = verify_set(proposal, edges, optimum)
        attempts.append({
            "attempt": attempt,
            "certificate_accepted": accepted,
            "shape_valid": parse_set(proposal) is not None,
            "selected_count": sum(parse_set(proposal) or []),
            "latency_ms": round(latency, 2),
        })
        if accepted:
            return {
                "mode": "live_qwen_independent_set_certificate",
                "model": MODEL,
                "status": "completed",
                "seed": seed,
                "vertex_count": VERTICES,
                "edge_count": len(edges),
                "exact_optimum": optimum,
                "api_calls": api_calls,
                "attempts_completed": len(attempts),
                "attempts": attempts,
                "claim_accepted": True,
                "raw_responses_saved": False,
                "api_key_printed": False,
            }
    return {
        "mode": "live_qwen_independent_set_certificate",
        "model": MODEL,
        "status": "completed",
        "seed": seed,
        "vertex_count": VERTICES,
        "edge_count": len(edges),
        "exact_optimum": optimum,
        "api_calls": api_calls,
        "attempts_completed": len(attempts),
        "attempts": attempts,
        "claim_accepted": False,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))