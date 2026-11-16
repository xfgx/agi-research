#!/usr/bin/env python3
"""Qwen proposes new declarative operations; the runtime independently admits them."""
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

from open_world_synthesis import SynthesisExample, evaluate  # noqa: E402
from operation_discovery_runtime import DiscoveryTask, OperationDiscoveryRuntime  # noqa: E402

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


def _task(template: Template, index: int) -> DiscoveryTask:
    examples = tuple(SynthesisExample(values, evaluate(__import__("open_world_synthesis").parse_expression(template.expression), values)) for values in template.examples)
    return DiscoveryTask(
        task_id=f"generated-{index}",
        training=examples[:2],
        held_out=(examples[2],),
        execution_input=(7, -2, 5, 5),
        expected_output=evaluate(__import__("open_world_synthesis").parse_expression(template.expression), (7, -2, 5, 5)),
    )


def _request(key: str, task: DiscoveryTask) -> tuple[str, float]:
    prompt = (
        "Infer one declarative operation from the examples. Return only a program "
        "in the stated grammar using a function call. Do not return prose. "
        f"Allowed grammar: {GRAMMAR}.\n"
        + "\n".join(
            f"input {list(example.input_values)} -> {list(example.expected_output)}"
            for example in task.training
        )
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_program",
            "description": "Submit one declarative program expression.",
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
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict) and isinstance(value.get("expression"), str):
                    return value["expression"], (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no program")


def run_one(key: str, template: Template, index: int) -> dict[str, object]:
    task = _task(template, index)
    runtime = OperationDiscoveryRuntime()
    try:
        expression, latency = _request(key, task)
        result = runtime.admit_and_apply(task, expression)
        return {
            "task": template.name,
            "model": MODEL,
            "status": "completed",
            "accepted": result.accepted,
            "expression": result.expression,
            "exact_held_out": result.exact_held_out,
            "execution_output_matches": result.output == task.expected_output,
            "registry_free": bool(result.expression),
            "reason": result.reason,
            "api_calls": 1,
            "latency_ms": round(latency, 2),
        }
    except Exception as exc:
        return {"task": template.name, "model": MODEL, "status": "unavailable", "accepted": False, "api_calls": 1, "error_type": type(exc).__name__}


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, template in enumerate(TEMPLATES):
        try:
            results.append(run_one(key, template, index))
        except urllib.error.HTTPError as exc:
            results.append({"task": template.name, "model": MODEL, "status": "unavailable", "accepted": False, "api_calls": 1, "http_status": exc.code})
    return {"mode": "live_qwen_operation_discovery", "model": MODEL, "tasks": [template.name for template in TEMPLATES], "results": results, "raw_responses_saved": False, "api_key_printed": False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
