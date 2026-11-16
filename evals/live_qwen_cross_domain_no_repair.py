#!/usr/bin/env python3
"""No-repair ablation for the three-domain Qwen transfer experiment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_domain_capabilities import CrossDomainRuntime, evaluate  # noqa: E402
from live_qwen_cross_domain_transfer import TASKS, _pairs, _request  # noqa: E402

MODEL = "stack:qwen3-5-397b-1"


def _execution_input(domain: str):
    if domain == "seq<int>":
        return (7, -2, 5, 5)
    if domain == "seq<pair<int,int>>":
        return ((7, 2), (5, 5), (-1, 8))
    return "Qwen AGI"


def run_one(key: str, task) -> dict[str, object]:
    runtime = CrossDomainRuntime()
    examples = _pairs(task)
    execution_input = _execution_input(task.domain)
    expected = evaluate(task.body, execution_input, task.domain)
    try:
        proposal, latency = _request(key, task)
        evidence = runtime.admit(
            proposal, examples[:2], (examples[2],), execution_input, expected
        )
        return {
            "task": task.name,
            "domain": task.domain,
            "model": MODEL,
            "api_calls": 1,
            "accepted": evidence.accepted,
            "held_out_passed": evidence.held_out_passed,
            "execution_matches": evidence.execution_matches,
            "reason": evidence.reason,
            "latency_ms": round(latency, 2),
        }
    except Exception as exc:
        return {
            "task": task.name,
            "domain": task.domain,
            "model": MODEL,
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
        "mode": "live_qwen_cross_domain_no_repair",
        "model": MODEL,
        "results": results,
        "api_calls": len(results),
        "fresh_runtime_per_task": True,
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))