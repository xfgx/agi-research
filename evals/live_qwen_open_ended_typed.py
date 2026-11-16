#!/usr/bin/env python3
"""Bounded live Qwen test for model-authored typed capabilities.

Qwen proposes a new capability name and a typed JSON expression tree.  The
local runtime owns parsing, type checking, held-out validation, execution
audit, and capability grants.  The API key and raw responses never enter the
artifact.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_ended_typed import OpenEndedTypedRuntime, evaluate  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
KERNEL_DOC = (
    "Typed pure kernels: input; unary_seq(fn=sort|reverse|unique|abs_each|negate_each,arg); "
    "map_each(fn=add_const|mul_const,value=int,arg) or "
    "map_each(fn=clamp,lo=int,hi=int,arg); "
    "pairwise(arg); map_pair(fn=add|sub|min|max,arg); "
    "filter(predicate=nonnegative|positive|even,arg); take(count=0..256,arg); "
    "concat(left,right). The body must type-check from seq<int> to seq<int>."
)


@dataclass(frozen=True)
class Task:
    name: str
    body: dict
    inputs: tuple[tuple[int, ...], ...]


TASKS = (
    Task(
        "shifted_values",
        {
            "op": "map_each",
            "fn": "add_const",
            "value": 3,
            "arg": {"op": "input"},
        },
        ((-3, 1, -2), (4, -9, 0), (7, 2, 2)),
    ),
    Task(
        "scaled_values",
        {
            "op": "map_each",
            "fn": "mul_const",
            "value": -2,
            "arg": {"op": "input"},
        },
        ((-3, 1, -2), (4, -9, 0), (7, 2, 2)),
    ),
    Task(
        "clamped_values",
        {
            "op": "map_each",
            "fn": "clamp",
            "lo": -2,
            "hi": 3,
            "arg": {"op": "input"},
        },
        ((-9, -1, 2, 8), (4, -9, 0), (7, 2, 2)),
    ),
    Task(
        "absolute_sorted",
        {
            "op": "unary_seq",
            "fn": "sort",
            "arg": {"op": "unary_seq", "fn": "abs_each", "arg": {"op": "input"}},
        },
        ((-3, 1, -2), (4, -9, 0), (-7, 2, 2)),
    ),
    Task(
        "unique_adjacent_difference",
        {
            "op": "map_pair",
            "fn": "sub",
            "arg": {
                "op": "pairwise",
                "arg": {"op": "unary_seq", "fn": "unique", "arg": {"op": "input"}},
            },
        },
        ((1, 1, 4, 9), (3, 3, 8, 8), (-2, -2, 4)),
    ),
    Task(
        "positive_reversed",
        {
            "op": "unary_seq",
            "fn": "reverse",
            "arg": {"op": "filter", "predicate": "positive", "arg": {"op": "input"}},
        },
        ((-2, 4, 0, 3), (5, -1, 2), (-4, -3)),
    ),
    Task(
        "pairwise_maximum",
        {
            "op": "map_pair",
            "fn": "max",
            "arg": {"op": "pairwise", "arg": {"op": "input"}},
        },
        ((1, 4, 2), (-3, -8, 5), (7, 7, 1, 9)),
    ),
    Task(
        "sorted_prefix",
        {
            "op": "take",
            "count": 3,
            "arg": {"op": "unary_seq", "fn": "sort", "arg": {"op": "input"}},
        },
        ((9, 1, 7, 3, 2), (-4, 8, 0, 6), (5, 2, 1)),
    ),
)


def _pairs(task: Task) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    expected = tuple((values, evaluate(task.body, values)) for values in task.inputs)
    return expected


def _request(
    api_key: str,
    task: Task,
    *,
    feedback: str | None = None,
) -> tuple[dict, float]:
    examples = _pairs(task)
    prompt = (
        "Propose one NEW named typed capability. The name must not be a tool "
        "registry name. Infer the transformation from the examples. Return one "
        "submit_capability function call only; no prose. The body is a JSON "
        "expression tree, not Python and not source code. Declare only "
        "['compute.pure'].\n"
        f"{KERNEL_DOC}\n"
        + "\n".join(
            f"input {list(inputs)} -> {list(outputs)}"
            for inputs, outputs in examples[:2]
        )
        + "\nThe third example is withheld; choose a compact body that generalizes."
    )
    if feedback:
        prompt += (
            "\nA local independent checker rejected the previous proposal with "
            f"this bounded diagnostic: {feedback}. Produce a corrected proposal; "
            "do not ask for the withheld output."
        )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_capability",
            "description": "Submit one model-authored typed capability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "maxLength": 64},
                    "body": {"type": "object"},
                    "input_type": {"type": "string", "enum": ["seq<int>"]},
                    "output_type": {"type": "string", "enum": ["seq<int>"]},
                    "capabilities": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["compute.pure"]},
                        "minItems": 1,
                        "maxItems": 1,
                    },
                    "test_inputs": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 1,
                            "maxItems": 16,
                        },
                        "minItems": 1,
                        "maxItems": 3,
                    },
                },
                "required": [
                    "name",
                    "body",
                    "input_type",
                    "output_type",
                    "capabilities",
                    "test_inputs",
                ],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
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
                if isinstance(value, dict):
                    return value, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no capability")


def run_one(api_key: str, task: Task) -> dict[str, object]:
    runtime = OpenEndedTypedRuntime()
    try:
        proposal, latency = _request(api_key, task)
        examples = _pairs(task)
        evidence = runtime.admit(
            proposal,
            examples[:2],
            (examples[2],),
            (7, -2, 5, 5),
            evaluate(task.body, (7, -2, 5, 5)),
        )
        calls = 1
        initial_reason = evidence.reason
        if not evidence.accepted:
            repaired, repair_latency = _request(
                api_key, task, feedback=evidence.reason
            )
            evidence = runtime.admit(
                repaired,
                examples[:2],
                (examples[2],),
                (7, -2, 5, 5),
                evaluate(task.body, (7, -2, 5, 5)),
            )
            latency += repair_latency
            calls = 2
        return {
            "task": task.name,
            "model": MODEL,
            "status": "completed",
            "api_calls": calls,
            "accepted": evidence.accepted,
            "proposal_name": evidence.name,
            "node_count": evidence.node_count,
            "training_passed": evidence.training_passed,
            "held_out_passed": evidence.held_out_passed,
            "execution_matches": evidence.execution_matches,
            "initial_reason": initial_reason,
            "reason": evidence.reason,
            "latency_ms": round(latency, 2),
        }
    except Exception as exc:
        return {
            "task": task.name,
            "model": MODEL,
            "status": "completed",
            "api_calls": 1,
            "accepted": False,
            "reason": type(exc).__name__,
        }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = [run_one(key, task) for task in TASKS]
    return {
        "mode": "live_qwen_open_ended_typed_feedback",
        "model": MODEL,
        "results": results,
        "api_calls": sum(int(result.get("api_calls", 0)) for result in results),
        "max_calls_per_task": 2,
        "raw_responses_saved": False,
        "api_key_printed": False,
        "sandbox_removed": False,
        "fixed_registry_entry_per_task": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))