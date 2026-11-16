#!/usr/bin/env python3
"""Qwen proposes both a declarative hypothesis and falsification inputs."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_world_synthesis import SynthesisExample, evaluate, parse_expression  # noqa: E402
from self_test_runtime import HypothesisTask, SelfTestProposal, SelfTestRuntime  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
GRAMMAR = "input, pairwise(X), map_add(X), map_sub(X), sort(X), reverse(X), unique(X), filter_sign(X), take_N(X)"


@dataclass(frozen=True)
class Template:
    name: str
    expression: str
    examples: tuple[tuple[int, ...], ...]


TEMPLATES = (
    Template("adjacent_difference", "map_sub(pairwise(input))", ((1, 4, 9), (2, 5, 10, 11), (-2, 3, 9))),
    Template("adjacent_sum", "map_add(pairwise(input))", ((1, 4, 9), (2, 5, 10, 11), (-2, 3, 9))),
    Template("sorted_unique", "unique(sort(input))", ((4, 1, 4, 2), (9, 2, 9, 3), (-1, 0, -1, 2))),
    Template("positive_sorted", "filter_sign(sort(input))", ((-3, 2, -1, 5), (4, -2, 1, 0), (-5, 8, 3))),
    Template("reverse_unique", "reverse(unique(input))", ((4, 1, 4, 2), (9, 2, 9, 3), (-1, 0, -1, 2))),
)


def _task(template: Template, index: int) -> HypothesisTask:
    expression = parse_expression(template.expression)
    examples = tuple(SynthesisExample(values, evaluate(expression, values)) for values in template.examples)
    execution_input = (7, -2, 5, 5)
    return HypothesisTask(f"self-tested-{index}", examples[:2], (examples[2],), execution_input, evaluate(expression, execution_input))


def _request(key: str, task: HypothesisTask) -> tuple[SelfTestProposal, float]:
    prompt = (
        "Infer one declarative program and choose 2 or 3 falsification inputs "
        "that could distinguish it from simple alternatives. Return only the "
        "function call. Grammar: " + GRAMMAR + "\n"
        + "\n".join(f"input {list(e.input_values)} -> {list(e.expected_output)}" for e in task.training)
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_hypothesis",
            "description": "Submit a program and bounded inputs intended to falsify it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "maxLength": 512},
                    "test_inputs": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "array", "minItems": 1, "maxItems": 16, "items": {"type": "integer"}}},
                },
                "required": ["expression", "test_inputs"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict) and isinstance(value.get("expression"), str) and isinstance(value.get("test_inputs"), list):
                    tests = tuple(tuple(int(v) for v in values) for values in value["test_inputs"])
                    return SelfTestProposal(value["expression"], tests), (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no hypothesis")


def run_one(key: str, template: Template, index: int) -> dict[str, object]:
    task = _task(template, index)
    try:
        proposal, latency = _request(key, task)
        result = SelfTestRuntime().admit(task, proposal)
        return {"task": template.name, "model": MODEL, "status": "completed", "accepted": result.accepted, "expression": result.expression, "tests_used": result.tests_used, "alternatives_separated": result.alternatives_separated, "exact_held_out": result.exact_held_out, "execution_matches": result.execution_matches, "reason": result.reason, "api_calls": 1, "latency_ms": round(latency, 2)}
    except Exception as exc:
        return {"task": template.name, "model": MODEL, "status": "unavailable", "accepted": False, "api_calls": 1, "error_type": type(exc).__name__}


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    return {"mode": "live_qwen_self_tested_operations", "model": MODEL, "results": [run_one(key, template, index) for index, template in enumerate(TEMPLATES)], "raw_responses_saved": False, "api_key_printed": False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
