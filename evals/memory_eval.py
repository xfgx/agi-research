"""
Stage 2 evaluation: does memory enable cross-turn recall?

Scenario: turn 1 states a fact ("Remember that X is Y"); a later turn asks
"What is X?". With a shared Memory bound to remember/recall tools, the agent can
answer. Without memory (no tools), it cannot.

    python evals/memory_eval.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent                 # noqa: E402
from model_port import MockModel        # noqa: E402
from memory import Memory               # noqa: E402
from tools import calculator, make_memory_tools  # noqa: E402

SCENARIOS = [
    ("Remember that the launch code is alpha-42.", "What is the launch code?", "alpha-42"),
    ("Remember that the project owner is Dana.", "What is the project owner?", "Dana"),
]


def run_with_memory():
    mem = Memory()
    tools = {"calculator": calculator, **make_memory_tools(mem)}
    agent = Agent(model=MockModel(), tools=tools)
    ok = 0
    for store, ask, expect in SCENARIOS:
        agent.run(store)
        ans = agent.run(ask).answer
        hit = (ans or "").strip() == expect
        ok += hit
        print(f"[mem]   store={store!r} -> ask={ask!r} got={ans!r} expect={expect!r} {'OK' if hit else 'MISS'}")
    return ok


def run_without_memory():
    agent = Agent(model=MockModel(), tools={"calculator": calculator})
    ok = 0
    for store, ask, expect in SCENARIOS:
        agent.run(store)
        ans = agent.run(ask).answer
        hit = (ans or "").strip() == expect
        ok += hit
        print(f"[nomem] ask={ask!r} got={ans!r} expect={expect!r} {'OK' if hit else 'MISS'}")
    return ok


def main() -> int:
    n = len(SCENARIOS)
    print("--- without memory ---")
    base = run_without_memory()
    print("--- with memory ---")
    mem = run_with_memory()
    print(f"\nrecall accuracy  no-memory: {base}/{n} = {base/n:.0%}")
    print(f"recall accuracy with-memory: {mem}/{n} = {mem/n:.0%}")
    return 0 if mem > base and mem == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
