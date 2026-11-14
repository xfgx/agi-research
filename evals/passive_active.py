"""Equal-budget comparison of passive replay and active evidence.

This is a sealed, deterministic mechanism test. Both arms receive the same
initial observations and spend exactly one additional evidence unit. The
passive arm receives another aliased example; the active arm asks the probe
selected by QuestionPolicy.

The benchmark deliberately measures a narrow claim: can an information-seeking
question resolve an ambiguity that passive replay leaves unresolved?
"""
from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# ``evals`` also has a replay script named version_space.py. Prefer the
# implementation under src when this file is executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from question_policy import QuestionPolicy
from version_space import VersionSpace


@dataclass(frozen=True)
class HiddenTask:
    operator: str
    left: int
    right: int

    @property
    def text(self) -> str:
        return f"{self.left} {self.operator} {self.right}"

    @property
    def answer(self) -> int:
        if self.operator == "*":
            return self.left * self.right
        if self.operator == "+":
            return self.left + self.right
        raise ValueError(self.operator)


def _observe(gate: VersionSpace, task: HiddenTask) -> None:
    gate.observe(task.text, task.text.replace(" ", ""), task.answer)


def _score(gate: VersionSpace, tests: Iterable[HiddenTask]) -> dict[str, int]:
    rows = [gate.predict(task.text) for task in tests]
    return {
        "cases": len(rows),
        "correct": sum(
            prediction.value == task.answer
            for prediction, task in zip(rows, tests)
        ),
        "abstentions": sum(prediction.value is None for prediction in rows),
        "false_accepts": sum(
            prediction.value is not None and prediction.value != task.answer
            for prediction, task in zip(rows, tests)
        ),
    }


def one_trial(seed: int = 11) -> dict:
    rng = random.Random(seed)
    initial = [
        HiddenTask("*", 5, 5),
        HiddenTask("*", 9, 9),
    ]
    passive_extra = HiddenTask("*", 3, 3)
    holdouts = [
        HiddenTask("*", rng.randint(10, 30), rng.randint(31, 50))
        for _ in range(12)
    ]
    holdouts.append(HiddenTask("+", 17, 23))

    passive = VersionSpace()
    active = VersionSpace()
    for task in initial:
        _observe(passive, task)
        _observe(active, task)

    # Equal evidence budget: one additional observation per arm.
    _observe(passive, passive_extra)
    active_policy = QuestionPolicy(active, probe_domain=range(0, 4))
    decision = active_policy.decide("17 * 23")
    if decision.kind != "ask_probe" or decision.probe is None:
        raise AssertionError("active arm failed to select a discriminating probe")
    probe = decision.probe
    probe_answer = probe.operands[0] * probe.operands[1]
    if not active_policy.apply_verified_probe(probe, probe_answer):
        raise AssertionError("selected probe became stale unexpectedly")

    passive_score = _score(passive, holdouts)
    active_score = _score(active, holdouts)
    return {
        "budget_each": len(initial) + 1,
        "passive": passive_score,
        "active": active_score,
        "probe": probe.task,
    }


def run(repetitions: int = 100, seed: int = 11) -> dict:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    trials = [one_trial(seed + index) for index in range(repetitions)]
    return {
        "repetitions": repetitions,
        "budget_each": trials[0]["budget_each"],
        "passive": {
            key: sum(trial["passive"][key] for trial in trials)
            for key in ("cases", "correct", "abstentions", "false_accepts")
        },
        "active": {
            key: sum(trial["active"][key] for trial in trials)
            for key in ("cases", "correct", "abstentions", "false_accepts")
        },
        "probe_examples": sorted({trial["probe"] for trial in trials}),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))