#!/usr/bin/env python3
"""Bounded Qwen search for a locally checkable graph-coloring certificate.

The model receives only a graph and must return a proper 3-coloring.  The
planted coloring is never sent to the model and is never used for acceptance.
The only acceptance rule is the independent edge verifier.
"""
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
MAX_ATTEMPTS = 3
MAX_TRANSPORT_RETRIES = 2
VERTICES = 14
DEFAULT_SEED = 2027


class ResponseShapeError(ValueError):
    def __init__(self, output_types: list[str], message_shapes: list[str]):
        super().__init__("provider returned no parseable certificate")
        self.output_types = output_types
        self.message_shapes = message_shapes


def make_graph(seed: int = DEFAULT_SEED) -> tuple[list[tuple[int, int]], list[int]]:
    rng = random.Random(seed)
    planted = [rng.randrange(3) for _ in range(VERTICES)]
    edges: set[tuple[int, int]] = set()
    for i in range(VERTICES):
        for j in range(i + 1, VERTICES):
            if planted[i] != planted[j] and rng.random() < 0.40:
                edges.add((i, j))
    # Ensure every vertex participates and the instance is not a trivial
    # collection of isolated components.
    for i in range(VERTICES - 1):
        j = i + 1
        if planted[i] != planted[j]:
            edges.add((i, j))
    return sorted(edges), planted


def parse_colors(value: object) -> list[int] | None:
    if not isinstance(value, str):
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != VERTICES:
        return None
    try:
        colors = [int(part) for part in parts]
    except ValueError:
        return None
    if any(color not in {0, 1, 2} for color in colors):
        return None
    return colors


def find_vector_text(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = find_vector_text(child, pattern)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = find_vector_text(child, pattern)
            if found:
                return found
    return None


def verify_coloring(colors: object, edges: list[tuple[int, int]]) -> bool:
    colors = parse_colors(colors)
    if colors is None:
        return False
    return all(colors[a] != colors[b] for a, b in edges)


def _request(
    key: str,
    edges: list[tuple[int, int]],
    attempt: int,
    prior_valid_shape: bool | None,
) -> tuple[dict[str, object], float]:
    feedback = (
        "There is no prior candidate."
        if prior_valid_shape is None
        else "The prior candidate was rejected by an independent edge checker. "
        "Re-solve the constraints; do not repeat it blindly."
    )
    prompt = (
        "Find a proper 3-coloring of the undirected graph below. Vertices are "
        f"numbered 0 through {VERTICES - 1} and colors must be exactly 0, 1, or 2. "
        "For every edge (u,v), colors[u] must differ from colors[v]. Return all "
        f"{VERTICES} colors in order as a comma-separated string. This is attempt "
        f"{attempt}/{MAX_ATTEMPTS}. {feedback}\n\n"
        "Edges:\n" + json.dumps(edges)
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 1200,
        "tools": [{
            "type": "function",
            "name": "submit_coloring_certificate",
            "description": "Submit exactly one candidate graph coloring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "colors_csv": {"type": "string", "maxLength": 100},
                },
                "required": ["colors_csv"],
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
    for item in payload.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            continue
        result = json.loads(arguments)
        if isinstance(result, dict):
            return result, (time.perf_counter() - started) * 1000
    # Some provider responses contain a normal message instead of invoking
    # the tool.  Do not trust that message: extract only an exact-length,
    # comma-separated color vector and run the same local verifier.
    texts: list[str] = []
    output_types: list[str] = []
    message_shapes: list[str] = []
    pattern = re.compile(
        r"(?<!\d)(?:[012]\s*,\s*){" + str(VERTICES - 1) + r"}[012](?!\d)"
    )
    for item in payload.get("output", []):
        if isinstance(item, dict):
            output_types.append(str(item.get("type", "missing_type")))
        else:
            output_types.append(type(item).__name__)
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if isinstance(content, list):
            message_shapes.append("list")
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        elif isinstance(content, str):
            message_shapes.append("string")
            texts.append(content)
        else:
            message_shapes.append(type(content).__name__)
    for text in texts:
        match = pattern.search(text)
        if match:
            return {"colors_csv": match.group(0)}, (time.perf_counter() - started) * 1000
    # Reasoning is still untrusted.  Search it transiently for the same exact
    # certificate shape, without persisting or returning the surrounding text.
    for item in payload.get("output", []):
        found = find_vector_text(item, pattern)
        if found:
            return {"colors_csv": found}, (time.perf_counter() - started) * 1000
    raise ResponseShapeError(output_types, message_shapes)


def run() -> dict[str, object]:
    try:
        seed = int(os.environ.get("GRAPH_SEED", str(DEFAULT_SEED)))
    except ValueError as exc:
        raise SystemExit("GRAPH_SEED must be an integer") from exc
    edges, _planted = make_graph(seed)
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    attempts: list[dict[str, object]] = []
    api_calls = 0
    prior_valid_shape: bool | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        proposal: dict[str, object] | None = None
        latency = 0.0
        last_error: Exception | None = None
        for retry in range(MAX_TRANSPORT_RETRIES):
            api_calls += 1
            try:
                proposal, latency = _request(key, edges, attempt, prior_valid_shape)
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
                "mode": "live_qwen_graph_certificate",
                "model": MODEL,
                "status": "unavailable",
                "attempts_completed": len(attempts),
                "api_calls": api_calls,
                "edge_count": len(edges),
                "vertex_count": VERTICES,
                "seed": seed,
                "claim_accepted": False,
                "raw_responses_saved": False,
                "api_key_printed": False,
            }
            if isinstance(last_error, urllib.error.HTTPError):
                result["http_status"] = last_error.code
            elif isinstance(last_error, ResponseShapeError):
                result["status"] = "invalid_model_response"
                result["response_output_types"] = last_error.output_types
                result["response_message_shapes"] = last_error.message_shapes
            elif isinstance(last_error, (ValueError, json.JSONDecodeError)):
                result["status"] = "invalid_model_response"
                result["error_type"] = type(last_error).__name__
            elif last_error is not None:
                result["error_type"] = type(last_error).__name__
            return result
        colors = proposal.get("colors_csv")
        valid_shape = parse_colors(colors) is not None
        accepted = verify_coloring(colors, edges)
        prior_valid_shape = valid_shape
        attempts.append({
            "attempt": attempt,
            "valid_shape": valid_shape,
            "certificate_accepted": accepted,
            "certificate_length": len(str(colors)),
            "latency_ms": round(latency, 2),
        })
        if accepted:
            return {
                "mode": "live_qwen_graph_certificate",
                "model": MODEL,
                "status": "completed",
                "attempts_completed": attempt,
                "api_calls": api_calls,
                "edge_count": len(edges),
                "vertex_count": VERTICES,
                "seed": seed,
                "attempts": attempts,
                "claim_accepted": True,
                "raw_responses_saved": False,
                "api_key_printed": False,
            }
    return {
        "mode": "live_qwen_graph_certificate",
        "model": MODEL,
        "status": "completed",
        "attempts_completed": len(attempts),
        "api_calls": api_calls,
        "edge_count": len(edges),
        "vertex_count": VERTICES,
        "seed": seed,
        "attempts": attempts,
        "claim_accepted": False,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))