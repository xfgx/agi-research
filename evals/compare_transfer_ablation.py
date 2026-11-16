#!/usr/bin/env python3
"""Compare transfer conditions without pooling incompatible runs."""
from __future__ import annotations

import json
from pathlib import Path


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _accepted(data: dict) -> int:
    return sum(1 for item in data["results"] if item.get("accepted"))


def run() -> dict[str, object]:
    repair = _load("artifacts/live_qwen_cross_domain_transfer_3domains.json")
    no_repair = _load("artifacts/live_qwen_cross_domain_no_repair_3domains.json")
    baselines = _load("artifacts/cross_domain_baselines.json")
    return {
        "mode": "cross_domain_transfer_ablation",
        "conditions": {
            "qwen_repair": {
                "accepted": _accepted(repair),
                "total": len(repair["results"]),
                "api_calls": repair["api_calls"],
            },
            "qwen_no_repair": {
                "accepted": _accepted(no_repair),
                "total": len(no_repair["results"]),
                "api_calls": no_repair["api_calls"],
            },
            "heuristic": baselines["heuristic"],
            "seeded_random": baselines["random"],
        },
        "interpretation": (
            "The two Qwen conditions use fresh stochastic calls, so equal "
            "scores do not prove repair is useless. The first repair run "
            "improved 7/9 to 9/9, while the independent no-repair run scored "
            "9/9; report variance rather than a causal repair claim."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))