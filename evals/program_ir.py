"""Evaluate structured IR applicability on composition adversaries."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from program_ir import StructuredSkillGate  # noqa: E402


def main() -> int:
    traces = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "evals" / "traces_real.jsonl").read_text().splitlines() if line.strip()]
    gate = StructuredSkillGate()
    for row in traces:
        if row.get("role") == "train" and row.get("expr"):
            gate.observe(row["task"], row["expr"], row["answer"])
    tests = [("17 * 23", 391), ("compute 4 times 11", 44),
             ("compute 4 times 11 then halve it", 22),
             ("compute 4 times 11 squared", 1936), ("add 17 and 23", 40)]
    false_admissions = 0
    for task, truth in tests:
        value, reason = gate.predict(task)
        false = value is not None and value != truth
        false_admissions += false
        print({"task": task, "prediction": value, "truth": truth, "false_admission": false, "reason": reason})
    print({"observations": gate.observations, "abstentions": gate.abstentions,
           "false_admissions": false_admissions})
    return 0 if false_admissions == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
