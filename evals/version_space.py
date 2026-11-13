"""Run the version-space scope regression over cached traces.

Usage:
    python evals/version_space.py --traces evals/traces_real.jsonl

The adversarial addition task is synthetic by design: it tests transfer safety,
not model accuracy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from version_space import VersionSpace  # noqa: E402


ADVERSARIAL = [("17 + 23", 40), ("add 17 and 23", 40)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.traces).read_text().splitlines() if line.strip()]
    train = [row for row in rows if row.get("role") == "train" and row.get("expr")]
    tests = [(row["task"], int(row["answer"])) for row in rows if row.get("role") == "test"]
    tests.extend(ADVERSARIAL)

    report = []
    for order in itertools.permutations(range(len(train))):
        gate = VersionSpace()
        for index in order:
            row = train[index]
            gate.observe(row["task"], row["expr"], row["answer"])
        predictions = []
        for task, truth in tests:
            result = gate.predict(task)
            predictions.append({
                "task": task,
                "prediction": result.value,
                "truth": truth,
                "false_admission": result.value is not None and result.value != truth,
                "reason": result.reason,
            })
        report.append({"order": order, "predictions": predictions})

    false_admissions = sum(
        item["false_admission"]
        for order in report
        for item in order["predictions"]
    )
    print(json.dumps({
        "orders": len(report),
        "false_admissions": false_admissions,
        "report": report,
    }, indent=2))
    return 0 if false_admissions == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
