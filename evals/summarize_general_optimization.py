#!/usr/bin/env python3
"""Build a conservative aggregate from the published Qwen optimization runs.

This is deliberately a local reducer, not another model evaluation.  It
keeps invalid/unavailable model responses as failures and excludes only the
two superseded set-cover rows that were produced before the verifier fix.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ROOT / "artifacts/live_qwen_general_optimization_with_maxcut.json",
    ROOT / "artifacts/live_qwen_general_optimization_setcover_fixed.json",
    ROOT / "artifacts/live_qwen_general_optimization_unseen_domains.json",
    ROOT / "artifacts/live_qwen_general_optimization_partition.json",
]


def main() -> None:
    rows: list[dict[str, object]] = []
    for path in RUNS:
        payload = json.loads(path.read_text())
        rows.extend(payload["results"])

    by_domain: dict[str, dict[str, int]] = {}
    for row in rows:
        domain = str(row["domain"])
        summary = by_domain.setdefault(
            domain, {"accepted": 0, "total": 0, "heuristic_exact": 0}
        )
        summary["total"] += 1
        if row.get("claim_accepted") is True:
            summary["accepted"] += 1
        if row.get("heuristic_score") == row.get("exact_optimum"):
            summary["heuristic_exact"] += 1

    output = {
        "mode": "local_aggregate_of_published_qwen_runs",
        "model": "stack:qwen3-5-397b-1",
        "rows": len(rows),
        "qwen_accepted": sum(
            row.get("claim_accepted") is True for row in rows
        ),
        "heuristic_exact": sum(
            row.get("heuristic_score") == row.get("exact_optimum")
            for row in rows
        ),
        "by_domain": by_domain,
        "source_runs": [str(path.relative_to(ROOT)) for path in RUNS],
        "raw_responses_saved": False,
        "api_key_printed": False,
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()