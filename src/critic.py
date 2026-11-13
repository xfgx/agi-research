"""
Stage 1: Critic — independent self-evaluation and recovery.

The Critic does not trust the agent's FINAL answer blindly. For checkable task
types it re-derives the answer by an independent route and, on mismatch,
corrects it. This turns "confident errors" into "caught-and-fixed" — the thing
Stage 1 must measurably improve.

Current checkers:
- arithmetic: re-evaluate the expression found in the task via the calculator
  tool (a route independent of whatever the model emitted as FINAL).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from tools import calculator

_ARITH = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[-+*/]\s*-?\d+(?:\.\d+)?)+")


@dataclass
class Verdict:
    applicable: bool
    agreed: bool
    corrected: str | None = None
    note: str = ""


def critique(task: str, answer: str | None) -> Verdict:
    expr = _ARITH.search(task.replace("\u00d7", "*").replace("\u00f7", "/"))
    if not expr:
        return Verdict(applicable=False, agreed=True, note="no checkable structure")

    truth = calculator.run({"expression": expr.group(0).replace(" ", "")})
    if answer is not None and answer.strip() == truth:
        return Verdict(applicable=True, agreed=True, note="verified by recompute")
    return Verdict(
        applicable=True,
        agreed=False,
        corrected=truth,
        note=f"recompute disagreed: answer={answer!r} truth={truth!r}",
    )
