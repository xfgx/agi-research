"""
Stage 1 evaluation: error-recovery rate of the Critic.

We run a deliberately flaky model (confidently wrong on arithmetic) over the
arithmetic tasks, without and with the Critic, and report:
  - baseline accuracy
  - critic accuracy
  - error_recovery_rate = corrected / initially_wrong

    python evals/recovery.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent              # noqa: E402
from model_port import FlakyMockModel  # noqa: E402


def load_arith(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        t = json.loads(line)
        if t["id"].startswith("calc"):
            out.append(t)
    return out


def main() -> int:
    tasks = load_arith(os.path.join(os.path.dirname(__file__), "tasks.jsonl"))

    base = Agent(model=FlakyMockModel(), use_critic=False)
    crit = Agent(model=FlakyMockModel(), use_critic=True)

    base_ok = crit_ok = wrong_initial = recovered = 0
    for t in tasks:
        b = base.run(t["task"])
        c = crit.run(t["task"])
        base_correct = (b.answer or "").strip() == t["expect"]
        crit_correct = (c.answer or "").strip() == t["expect"]
        base_ok += base_correct
        crit_ok += crit_correct
        if not base_correct:
            wrong_initial += 1
            recovered += crit_correct and c.critic_corrected
        print(f"{t['id']}: base={b.answer!r} crit={c.answer!r} expect={t['expect']!r} "
              f"corrected={c.critic_corrected}")

    n = len(tasks)
    rate = (recovered / wrong_initial) if wrong_initial else 1.0
    print(f"\nbaseline accuracy : {base_ok}/{n} = {base_ok/n:.0%}")
    print(f"critic   accuracy : {crit_ok}/{n} = {crit_ok/n:.0%}")
    print(f"error_recovery_rate: {recovered}/{wrong_initial} = {rate:.0%}")
    return 0 if (crit_ok > base_ok and rate >= 0.9) else 1


if __name__ == "__main__":
    raise SystemExit(main())
