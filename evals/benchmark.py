"""
Stage 0 benchmark runner.

Runs the agent over evals/tasks.jsonl and reports a score. Deterministic and
offline with --model mock (default); uses the real Adaption model with
--model adaption (requires ADAPTION_API_KEY).

    python evals/benchmark.py                 # offline, MockModel
    python evals/benchmark.py --model adaption # real base model
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent            # noqa: E402
from model_port import MockModel, AdaptionModel  # noqa: E402


def score_one(expect: str, match: str, answer: str | None) -> bool:
    if answer is None:
        return False
    if match == "exact":
        return answer.strip() == expect.strip()
    return expect.lower() in answer.lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "adaption"], default="mock")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks.jsonl"))
    args = ap.parse_args()

    model = MockModel() if args.model == "mock" else AdaptionModel()
    agent = Agent(model=model)

    total = passed = 0
    for line in open(args.tasks, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        t = json.loads(line)
        trace = agent.run(t["task"])
        ok = score_one(t["expect"], t.get("match", "exact"), trace.answer)
        total += 1
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {t['id']}: expect={t['expect']!r} got={trace.answer!r}")

    print(f"\nScore: {passed}/{total} = {passed/total:.0%}  (model={args.model})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
