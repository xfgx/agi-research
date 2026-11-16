#!/usr/bin/env python3
"""Offline baselines for the cross-domain proposal experiment.

The baseline candidates are valid typed programs sampled without model calls.
They are scored by the same held-out and execution gate as the Qwen run.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_domain_capabilities import CrossDomainRuntime, evaluate  # noqa: E402
from live_qwen_cross_domain_transfer import TASKS, _pairs  # noqa: E402


def _body_pool(domain: str) -> tuple[dict, ...]:
    if domain == "seq<int>":
        return (
            {"op": "input"},
            {"op": "seq_unary", "fn": "reverse", "arg": {"op": "input"}},
            {"op": "seq_unary", "fn": "sort", "arg": {"op": "input"}},
            {"op": "seq_unary", "fn": "unique", "arg": {"op": "input"}},
            {"op": "seq_unary", "fn": "abs_each", "arg": {"op": "input"}},
        )
    if domain == "text":
        return (
            {"op": "input"},
            {"op": "text_unary", "fn": "upper", "arg": {"op": "input"}},
            {"op": "text_unary", "fn": "lower", "arg": {"op": "input"}},
            {"op": "text_unary", "fn": "trim", "arg": {"op": "input"}},
            {"op": "text_unary", "fn": "reverse", "arg": {"op": "input"}},
        )
    return (
        {"op": "input"},
        {"op": "pair_unary", "fn": "swap", "arg": {"op": "input"}},
        {"op": "pair_unary", "fn": "sort_left", "arg": {"op": "input"}},
        {"op": "pair_unary", "fn": "sort_right", "arg": {"op": "input"}},
    )


def _spec(task, body: dict) -> dict:
    return {
        "name": f"baseline_{task.name}",
        "body": body,
        "input_type": task.domain,
        "output_type": task.domain,
        "capabilities": ["compute.pure"],
    }


def _execution_input(domain: str):
    if domain == "seq<int>":
        return (7, -2, 5, 5)
    if domain == "text":
        return "Qwen AGI"
    return ((7, 2), (5, 5), (-1, 8))


def _score(task, body: dict) -> bool:
    examples = _pairs(task)
    execution_input = _execution_input(task.domain)
    expected = evaluate(task.body, execution_input, task.domain)
    evidence = CrossDomainRuntime().admit(
        _spec(task, body), examples[:2], (examples[2],), execution_input, expected
    )
    return evidence.accepted


def run() -> dict[str, object]:
    rng = random.Random(29)
    heuristic = {}
    random_results = {}
    for task in TASKS:
        heuristic[task.name] = _score(task, _body_pool(task.domain)[0])
        pool = _body_pool(task.domain)
        random_results[task.name] = _score(task, rng.choice(pool))
    return {
        "mode": "cross_domain_baselines",
        "seed": 29,
        "fresh_runtime_per_task": True,
        "heuristic": {
            "accepted": sum(heuristic.values()),
            "total": len(heuristic),
            "results": heuristic,
        },
        "random": {
            "accepted": sum(random_results.values()),
            "total": len(random_results),
            "results": random_results,
        },
        "note": "These are local baselines scored by the same admission gate; they make no API calls.",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))