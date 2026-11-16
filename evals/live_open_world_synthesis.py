#!/usr/bin/env python3
"""Bounded live test: model invents a program outside the tool registry.

The model is asked for only a declarative expression.  Parsing, execution,
held-out checks, and property checks are local.  The script prints aggregate
status and never prints the model response or the API key.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_world_synthesis import (  # noqa: E402
    IndependentSynthVerifier,
    SynthesisExample,
    SynthesizedProgram,
    parse_expression,
)


TRAIN = (
    SynthesisExample((1, 4, 9), (3, 5)),
    SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
)
HELD_OUT = (
    SynthesisExample((7, 8, 12), (1, 4)),
    SynthesisExample((-2, 3, 3, 9), (5, 0, 6)),
)
PROMPT = """You are proposing a program in a tiny typed DSL.
Infer the transformation from the examples and return exactly one expression.
The expression must use only: input, pairwise(X), map_add(X), map_sub(X),
sort(X), reverse(X), unique(X), filter_sign(X), and take_N(X), where N is a
decimal integer. No prose and no markdown.

Examples:
input [1,4,9] -> [3,5]
input [2,5,10,11] -> [3,5,1]
"""


def _extract(payload: dict) -> str:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict) and isinstance(value.get("expression"), str):
                    return value["expression"]
    text = payload.get("output_text")
    if isinstance(text, str):
        return text.strip()
    raise ValueError("provider returned no expression")


def request(api_key: str, model: str) -> tuple[str, float]:
    body = {
        "model": model,
        "input": PROMPT + "\nCall submit_program exactly once.",
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_program",
            "description": "Submit the DSL expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "maxLength": 512}},
                "required": ["expression"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        "https://api.prod.adaptionlabs.ai/api/v1/responses",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read())
    return _extract(payload), (time.perf_counter() - started) * 1000


def run(api_key: str, model: str) -> dict[str, object]:
    try:
        expression, latency = request(api_key, model)
        candidate = SynthesizedProgram(parse_expression(expression), len(TRAIN), 0)
        evidence = IndependentSynthVerifier().verify(candidate, HELD_OUT)
        return {
            "model": model,
            "api_calls": 1,
            "accepted": evidence.accepted,
            "exact_held_out": evidence.exact_passed,
            "property_checks": evidence.property_passed,
            "latency_ms": round(latency, 2),
            "reason": evidence.reason,
            "program_is_registry_free": candidate.name == "map_sub(pairwise(input))",
            "status": "completed",
        }
    except Exception as exc:  # aggregate-only failure reporting
        return {
            "model": model,
            "api_calls": 1,
            "accepted": False,
            "status": "unavailable",
            "error_type": type(exc).__name__,
        }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    models = (
        os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"),
        "stack:qwen3-5-397b-1",
    )
    print(json.dumps([run(key, model) for model in models], indent=2, sort_keys=True))