#!/usr/bin/env python3
"""Bounded live check for hypothesis and experiment proposals.

The provider proposes a declarative hypothesis and one experiment input.
Local code then parses the proposal, checks it on held-out data, and runs the
independent active learner against a sealed teacher. Raw provider output is
never printed or persisted.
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

from active_hypothesis import ActiveHypothesisLearner, teacher_from_expression  # noqa: E402
from open_world_synthesis import (  # noqa: E402
    Expr,
    SynthesisExample,
    evaluate,
    parse_expression,
)


DEMONSTRATIONS = (
    SynthesisExample((1, 4, 9), (3, 5)),
    SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
)
HELD_OUT = (
    SynthesisExample((7, 8, 12), (1, 4)),
    SynthesisExample((-2, 3, 3, 9), (5, 0, 6)),
)
HIDDEN = Expr("map_binary", ("sub", Expr("pairwise", (Expr("input"),))))
PROMPT = """Infer a typed DSL hypothesis and an informative experiment.
Return one function call only. The hypothesis must use only:
input, pairwise(X), map_add(X), map_sub(X), sort(X), reverse(X),
unique(X), filter_sign(X), take_N(X). The experiment_input must be a
short integer array not equal to either demonstration input.

Demonstrations:
[1,4,9] -> [3,5]
[2,5,10,11] -> [3,5,1]
"""


def _extract(payload: dict) -> tuple[str, tuple[int, ...]]:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if (
                    isinstance(value, dict)
                    and isinstance(value.get("hypothesis"), str)
                    and isinstance(value.get("experiment_input"), list)
                    and all(isinstance(item, int) for item in value["experiment_input"])
                ):
                    return value["hypothesis"], tuple(value["experiment_input"])
    raise ValueError("provider returned no structured hypothesis")


def request(api_key: str, model: str) -> tuple[str, tuple[int, ...], float]:
    body = {
        "model": model,
        "input": PROMPT + "\nCall submit_hypothesis exactly once.",
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_hypothesis",
            "description": "Submit one DSL hypothesis and one experiment input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hypothesis": {"type": "string", "maxLength": 512},
                    "experiment_input": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1,
                        "maxItems": 16,
                    },
                },
                "required": ["hypothesis", "experiment_input"],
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
    hypothesis, experiment_input = _extract(payload)
    return hypothesis, experiment_input, (time.perf_counter() - started) * 1000


def run(api_key: str, model: str) -> dict[str, object]:
    try:
        hypothesis, experiment_input, latency = request(api_key, model)
    except Exception as exc:
        return {
            "model": model,
            "api_calls": 1,
            "syntax_valid": False,
            "status": "unavailable",
            "error_type": type(exc).__name__,
        }
    try:
        expression = parse_expression(hypothesis)
        held_out_passed = sum(
            expression.render() == "map_sub(pairwise(input))"
            and evaluate(expression, example.input_values) == example.expected_output
            for example in HELD_OUT
        )
        active = ActiveHypothesisLearner().run(
            DEMONSTRATIONS,
            teacher_from_expression(HIDDEN),
            max_tests=6,
        )
        return {
            "model": model,
            "api_calls": 1,
            "syntax_valid": True,
            "model_held_out_passed": held_out_passed,
            "model_test_input_is_novel": experiment_input
            not in {case.input_values for case in DEMONSTRATIONS},
            "local_active_status": active.status.value,
            "local_active_tests": len(active.proposed_tests),
            "local_rejected_overfit": active.rejected_overfit_candidates,
            "latency_ms": round(latency, 2),
            "status": "completed",
        }
    except Exception as exc:
        return {
            "model": model,
            "api_calls": 1,
            "syntax_valid": False,
            "status": "rejected",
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