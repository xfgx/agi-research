#!/usr/bin/env python3
"""Bounded Qwen cross-domain transfer experiment.

The proposal protocol is identical across integer sequences and text. Only
the input/output type and examples change. Admission is local and uses a
single bounded repair attempt after a typed rejection.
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

from cross_domain_capabilities import CrossDomainRuntime, evaluate  # noqa: E402

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"


@dataclass(frozen=True)
class Task:
    name: str
    domain: str
    body: dict
    inputs: tuple[tuple[int, ...] | str, ...]


TASKS = (
    Task(
        "integer_absolute",
        "seq<int>",
        {"op": "seq_unary", "fn": "abs_each", "arg": {"op": "input"}},
        ((-3, 1, -2), (4, -9, 0), (7, 2, 2)),
    ),
    Task(
        "integer_sorted_unique",
        "seq<int>",
        {
            "op": "seq_unary",
            "fn": "unique",
            "arg": {"op": "seq_unary", "fn": "sort", "arg": {"op": "input"}},
        },
        ((4, 1, 4, 2), (9, 2, 9, 3), (-1, 0, -1, 2)),
    ),
    Task(
        "integer_reversed",
        "seq<int>",
        {"op": "seq_unary", "fn": "reverse", "arg": {"op": "input"}},
        ((1, 4, 9), (-2, 5, 7), (8,)),
    ),
    Task(
        "pair_swapped",
        "seq<pair<int,int>>",
        {"op": "pair_unary", "fn": "swap", "arg": {"op": "input"}},
        (((1, 2), (3, 4)), ((-2, 5), (7, 1)), ((8, 0),)),
    ),
    Task(
        "pair_sorted_left",
        "seq<pair<int,int>>",
        {"op": "pair_unary", "fn": "sort_left", "arg": {"op": "input"}},
        (((3, 1), (1, 9), (2, 0)), ((-2, 5), (7, 1)), ((8, 0),)),
    ),
    Task(
        "pair_sorted_right",
        "seq<pair<int,int>>",
        {"op": "pair_unary", "fn": "sort_right", "arg": {"op": "input"}},
        (((3, 1), (1, 9), (2, 0)), ((-2, 5), (7, 1)), ((8, 0),)),
    ),
    Task(
        "text_trim_upper",
        "text",
        {
            "op": "text_unary",
            "fn": "upper",
            "arg": {"op": "text_unary", "fn": "trim", "arg": {"op": "input"}},
        },
        (" hello ", "Qwen ", " agi"),
    ),
    Task(
        "text_reverse_lower",
        "text",
        {
            "op": "text_unary",
            "fn": "lower",
            "arg": {"op": "text_unary", "fn": "reverse", "arg": {"op": "input"}},
        },
        ("AbC", "QWEN", "Agent"),
    ),
    Task(
        "text_replace_spaces",
        "text",
        {"op": "text_replace", "old": " ", "new": "_", "arg": {"op": "input"}},
        ("a b", "hello world", "two words"),
    ),
)


def _pairs(task: Task):
    return tuple((value, evaluate(task.body, value, task.domain)) for value in task.inputs)


def _request(
    key: str,
    task: Task,
    *,
    feedback: str | None = None,
) -> tuple[dict, float]:
    examples = _pairs(task)
    if task.domain == "seq<int>":
        schema = (
            "For seq<int>, use seq_unary(fn=sort|reverse|unique|abs_each,arg)."
        )
    elif task.domain == "seq<pair<int,int>>":
        schema = (
            "For pair sequences, use pair_unary(fn=swap|sort_left|sort_right,arg)."
        )
    else:
        schema = (
            "For text, use text_unary(fn=upper|lower|trim|reverse,arg) or "
            "text_replace(old:string,new:string,arg)."
        )
    prompt = (
        "Propose one NEW named capability. Return exactly one "
        "submit_capability function call and no prose. The body is a JSON "
        "expression tree serialized as a JSON string in body_json, never Python. "
        "For example, a sequence body is "
        "{\"op\":\"seq_unary\",\"fn\":\"reverse\",\"arg\":{\"op\":\"input\"}}; "
        "a text body is "
        "{\"op\":\"text_unary\",\"fn\":\"upper\",\"arg\":{\"op\":\"input\"}}. "
        "Declare capabilities exactly "
        "['compute.pure']. The input and output type are the same.\n"
        f"Domain: {task.domain}. {schema}\n"
        + "\n".join(
            f"input {value!r} -> {expected!r}" for value, expected in examples[:2]
        )
        + "\nThe third example is withheld."
    )
    if feedback:
        prompt += (
            "\nThe local typed checker rejected the previous proposal with "
            f"this diagnostic: {feedback}. Return a corrected proposal."
        )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_capability",
            "description": "Submit a new typed capability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "maxLength": 64},
                    "body_json": {"type": "string", "maxLength": 2048},
                    "input_type": {"type": "string", "enum": [task.domain]},
                    "output_type": {"type": "string", "enum": [task.domain]},
                    "capabilities": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["compute.pure"]},
                        "minItems": 1,
                        "maxItems": 1,
                    },
                },
                "required": [
                    "name",
                    "body_json",
                    "input_type",
                    "output_type",
                    "capabilities",
                ],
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
                if isinstance(value, dict):
                    body_json = value.pop("body_json", None)
                    if not isinstance(body_json, str):
                        raise ValueError("provider returned no body_json")
                    value["body"] = json.loads(body_json)
                    return value, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no capability")


def run_one(key: str, task: Task) -> dict[str, object]:
    runtime = CrossDomainRuntime()
    examples = _pairs(task)
    if task.domain == "seq<int>":
        execution_input = (7, -2, 5, 5)
    elif task.domain == "seq<pair<int,int>>":
        execution_input = ((7, 2), (5, 5), (-1, 8))
    else:
        execution_input = "Qwen AGI"
    expected_execution = evaluate(task.body, execution_input, task.domain)
    try:
        proposal, latency = _request(key, task)
        evidence = runtime.admit(
            proposal, examples[:2], (examples[2],), execution_input, expected_execution
        )
        calls = 1
        initial_reason = evidence.reason
        if not evidence.accepted:
            repaired, repair_latency = _request(key, task, feedback=evidence.reason)
            evidence = runtime.admit(
                repaired, examples[:2], (examples[2],), execution_input, expected_execution
            )
            latency += repair_latency
            calls = 2
        return {
            "task": task.name,
            "domain": task.domain,
            "model": MODEL,
            "status": "completed",
            "api_calls": calls,
            "accepted": evidence.accepted,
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
            "domain": task.domain,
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
        "mode": "live_qwen_cross_domain_transfer",
        "model": MODEL,
        "results": results,
        "api_calls": sum(int(item.get("api_calls", 0)) for item in results),
        "max_calls_per_task": 2,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))