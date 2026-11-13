"""
Stage 3 evaluation: does the skill library cut repeat cost without regressing?

We present each arithmetic task twice (a repeat stream). We count model.generate
calls and accuracy, with the skill library OFF vs ON. With the library, repeats
should be served from cache (fewer model calls) and accuracy must not drop.

    python evals/learning.py
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent              # noqa: E402
from model_port import MockModel     # noqa: E402
from skills import SkillLibrary      # noqa: E402


@dataclass
class CountingModel:
    inner: object
    calls: int = 0

    def generate(self, instructions, messages):
        self.calls += 1
        return self.inner.generate(instructions, messages)


def load_arith(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and json.loads(line)["id"].startswith("calc"):
            out.append(json.loads(line))
    return out


def run(tasks, with_skills):
    model = CountingModel(MockModel())
    lib = SkillLibrary() if with_skills else None
    agent = Agent(model=model, use_critic=True, skills=lib)
    ok = 0
    stream = tasks + tasks  # each task seen twice
    for t in stream:
        ans = agent.run(t["task"]).answer
        ok += (ans or "").strip() == t["expect"]
    return ok, len(stream), model.calls, (lib.hits if lib else 0)


def main() -> int:
    tasks = load_arith(os.path.join(os.path.dirname(__file__), "tasks.jsonl"))

    off_ok, n, off_calls, _ = run(tasks, with_skills=False)
    on_ok, _, on_calls, hits = run(tasks, with_skills=True)

    print(f"skills OFF: accuracy {off_ok}/{n} = {off_ok/n:.0%}, model_calls={off_calls}")
    print(f"skills ON : accuracy {on_ok}/{n} = {on_ok/n:.0%}, model_calls={on_calls}, skill_hits={hits}")
    print(f"\nmodel-call reduction: {off_calls} -> {on_calls} "
          f"({(off_calls-on_calls)/off_calls:.0%} fewer)")

    ok = (on_ok == off_ok == n) and (on_calls < off_calls) and (hits == len(tasks))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
