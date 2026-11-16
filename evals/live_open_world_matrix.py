#!/usr/bin/env python3
"""Bounded live matrix for model-generated typed program compositions.

Each model sees demonstrations for a hidden transformation and proposes one
expression in a generic typed DSL. The local verifier scores held-out inputs.
No model output or credential is printed or persisted.
"""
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

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODELS = ("stack:deepseek-v4-flash-1", "stack:qwen3-5-397b-1")


@dataclass(frozen=True)
class Task:
    name: str
    train: tuple[SynthesisExample, ...]
    held_out: tuple[SynthesisExample, ...]


TASKS = (
    Task(
        "adjacent_difference",
        (
            SynthesisExample((1, 4, 9), (3, 5)),
            SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
        ),
        (
            SynthesisExample((7, 8, 12), (1, 4)),
            SynthesisExample((-2, 3, 3, 9), (5, 0, 6)),
        ),
    ),
    Task(
        "adjacent_sum",
        (
            SynthesisExample((1, 4, 9), (5, 13)),
            SynthesisExample((2, 5, 10, 11), (7, 15, 21)),
        ),
        (
            SynthesisExample((7, 8, 12), (15, 20)),
            SynthesisExample((-2, 3, 3, 9), (1, 6, 12)),
        ),
    ),
    Task(
        "sorted_adjacent_difference",
        (
            SynthesisExample((9, 1, 4), (3, 5)),
            SynthesisExample((11, 2, 10, 5), (3, 5, 1)),
        ),
        (
            SynthesisExample((12, 7, 8), (1, 4)),
            SynthesisExample((9, 3, -2, 3), (5, 0, 6)),
        ),
    ),
)


PROMPT_PREFIX = """You are proposing one program in a small typed DSL. Infer the
transformation from the demonstrations and return exactly one expression via
submit_program. Allowed forms only: input, pairwise(X), map_add(X), map_sub(X),
sort(X), reverse(X), unique(X), filter_sign(X), take_N(X). N is decimal.
Do not use prose, markdown, hidden state, or task-specific names.

"""


def _extract(payload: dict) -> str:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            args = item.get("arguments")
            if isinstance(args, str):
                value = json.loads(args)
                if isinstance(value, dict) and isinstance(value.get("expression"), str):
                    return value["expression"]
    raise ValueError("provider returned no structured expression")


def _format_task(task: Task) -> str:
    lines = [PROMPT_PREFIX, "Demonstrations:"]
    for example in task.train:
        lines.append(f"input {list(example.input_values)} -> {list(example.expected_output)}")
    lines.append("Call submit_program exactly once.")
    return "\n".join(lines)


def request(api_key: str, model: str, task: Task) -> tuple[str, float]:
    body = {
        "model": model,
        "input": _format_task(task),
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_program",
            "description": "Submit one typed DSL expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "maxLength": 512}},
                "required": ["expression"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = json.loads(response.read())
    return _extract(payload), (time.perf_counter() - started) * 1000


def run_one(api_key: str, model: str, task: Task) -> dict[str, object]:
    try:
        expression_text, latency = request(api_key, model, task)
        expression = parse_expression(expression_text)
        passed = sum(
            evaluate(expression, example.input_values) == example.expected_output
            for example in task.held_out
        )
        return {
            "model": model,
            "task": task.name,
            "status": "completed",
            "accepted": passed == len(task.held_out),
            "held_out_passed": passed,
            "held_out_total": len(task.held_out),
            "expression_depth": expression_text.count("(") ,
            "latency_ms": round(latency, 2),
            "api_calls": 1,
        }
    except urllib.error.HTTPError as exc:
        return {"model": model, "task": task.name, "status": "unavailable", "http_status": exc.code, "api_calls": 1}
    except Exception as exc:
        return {"model": model, "task": task.name, "status": "rejected", "error_type": type(exc).__name__, "api_calls": 1}


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = [run_one(key, model, task) for task in TASKS for model in MODELS]
    return {
        "mode": "live_open_world_composition_matrix",
        "models": MODELS,
        "tasks": [task.name for task in TASKS],
        "api_calls": len(results),
        "results": results,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
