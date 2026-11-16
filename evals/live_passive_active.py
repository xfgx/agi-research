"""Live equal-budget passive versus active evidence replay.

The task families are generated from a private deterministic seed and are not
printed. The Adaption model supplies native calculator traces for both common
training observations and the branch-specific evidence unit. The local
restricted interpreter verifies every trace before it teaches VersionSpace.

The comparison charges both arms one branch-specific model call after the same
two shared calls. Thus the question is whether the active arm spends the same
evidence budget more informatively, not whether it receives more data.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
from dataclasses import dataclass
from typing import Any, Callable

from live_evidence import (
    NativeAdaptionTransport,
    extract_calculator_call,
)
from question_policy import QuestionPolicy
from restricted_code import restricted_code
from version_space import VersionSpace


@dataclass(frozen=True)
class HiddenTask:
    operator: str
    left: int
    right: int

    @property
    def text(self) -> str:
        if self.operator == "*" and self.left != self.right:
            return (
                f"compute {self.left} times {self.right}"
                if self.left % 2 == 0
                else f"{self.left} * {self.right}"
            )
        if self.operator == "*":
            return f"{self.left} * {self.right}"
        return f"compute {self.left} plus {self.right}"

    @property
    def answer(self) -> int:
        return (
            self.left * self.right
            if self.operator == "*"
            else self.left + self.right
        )


@dataclass(frozen=True)
class Trace:
    verified: bool
    expression: str | None
    cost: float
    attempts: int
    status_code: int | None


def _call_verified(
    transport: NativeAdaptionTransport,
    model: str,
    task: HiddenTask,
    *,
    max_retries: int,
    sleep: Callable[[float], None],
) -> Trace:
    attempts = 0
    while True:
        attempts += 1
        try:
            response = transport.call(model, task.text)
            expression, valid = extract_calculator_call(response)
            usage = response.get("usage")
            cost = (
                float(usage.get("cost", 0.0))
                if isinstance(usage, dict)
                else 0.0
            )
            if not valid or expression is None:
                return Trace(False, None, cost, attempts, 200)
            result = restricted_code.run(expression)
            return Trace(
                result.ok and result.output == str(task.answer),
                expression if result.ok else None,
                cost,
                attempts,
                200,
            )
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {408, 429, 500, 502, 503, 504}
            if not retryable or attempts > max_retries:
                return Trace(False, None, 0.0, attempts, exc.code)
            sleep(0.25 * attempts)
        except (TimeoutError, OSError, ValueError):
            if attempts > max_retries:
                return Trace(False, None, 0.0, attempts, None)
            sleep(0.25 * attempts)


def _teach(gate: VersionSpace, task: HiddenTask, trace: Trace) -> None:
    if trace.verified and trace.expression is not None:
        gate.observe(task.text, trace.expression, task.answer)


def _score(gate: VersionSpace, tasks: list[HiddenTask]) -> dict[str, int]:
    predictions = [gate.predict(task.text) for task in tasks]
    return {
        "cases": len(tasks),
        "correct": sum(
            prediction.value == task.answer
            for prediction, task in zip(predictions, tasks)
        ),
        "abstentions": sum(prediction.value is None for prediction in predictions),
        "false_accepts": sum(
            prediction.value is not None and prediction.value != task.answer
            for prediction, task in zip(predictions, tasks)
        ),
    }


def run_live(
    model: str,
    transport: NativeAdaptionTransport,
    *,
    repetitions: int = 20,
    seed: int = 41,
    max_retries: int = 1,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    totals = {
        "passive": {"cases": 0, "correct": 0, "abstentions": 0, "false_accepts": 0},
        "active": {"cases": 0, "correct": 0, "abstentions": 0, "false_accepts": 0},
    }
    completed = 0
    unavailable_trials = 0
    api_calls = 0
    api_attempts = 0
    cost = 0.0
    statuses: dict[str, int] = {}

    for index in range(repetitions):
        rng = random.Random(seed + index)
        first = rng.randint(5, 20)
        second = rng.randint(21, 40)
        while second == first:
            second = rng.randint(21, 40)
        shared = [HiddenTask("*", first, first), HiddenTask("*", second, second)]
        holdouts = [
            HiddenTask("*", rng.randint(7, 30), rng.randint(31, 50))
            for _ in range(8)
        ]
        holdouts.append(HiddenTask("+", 17, 23))

        passive = VersionSpace()
        active = VersionSpace()
        shared_ok = True
        for task in shared:
            trace = _call_verified(
                transport, model, task,
                max_retries=max_retries, sleep=sleep,
            )
            api_calls += 1
            api_attempts += trace.attempts
            cost += trace.cost
            if trace.status_code is not None and trace.status_code != 200:
                statuses[str(trace.status_code)] = statuses.get(str(trace.status_code), 0) + 1
            if not trace.verified:
                shared_ok = False
            _teach(passive, task, trace)
            _teach(active, task, trace)
        if not shared_ok:
            unavailable_trials += 1
            continue

        passive_extra = HiddenTask("*", 3, 3)
        passive_trace = _call_verified(
            transport, model, passive_extra,
            max_retries=max_retries, sleep=sleep,
        )
        api_calls += 1
        api_attempts += passive_trace.attempts
        cost += passive_trace.cost
        if passive_trace.status_code is not None and passive_trace.status_code != 200:
            statuses[str(passive_trace.status_code)] = statuses.get(str(passive_trace.status_code), 0) + 1
        _teach(passive, passive_extra, passive_trace)

        active_policy = QuestionPolicy(active, probe_domain=range(0, 4))
        decision = active_policy.decide("17 * 23")
        if decision.kind != "ask_probe" or decision.probe is None:
            raise AssertionError("active policy failed to select a probe")
        probe = HiddenTask("*", *decision.probe.operands)
        active_trace = _call_verified(
            transport, model, probe,
            max_retries=max_retries, sleep=sleep,
        )
        api_calls += 1
        api_attempts += active_trace.attempts
        cost += active_trace.cost
        if active_trace.status_code is not None and active_trace.status_code != 200:
            statuses[str(active_trace.status_code)] = statuses.get(str(active_trace.status_code), 0) + 1
        if not active_trace.verified:
            unavailable_trials += 1
            continue
        if not active_policy.apply_verified_probe(probe=decision.probe, answer=probe.answer):
            raise AssertionError("active probe changed before application")

        for arm, gate in (("passive", passive), ("active", active)):
            score = _score(gate, holdouts)
            for key, value in score.items():
                totals[arm][key] += value
        completed += 1

    return {
        "model": model,
        "requested_repetitions": repetitions,
        "completed_repetitions": completed,
        "unavailable_trials": unavailable_trials,
        "api_calls": api_calls,
        "api_attempts": api_attempts,
        "cost": cost,
        "statuses": statuses,
        "branch_calls_per_completed_trial": 1,
        "passive": totals["passive"],
        "active": totals["active"],
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run_live(
        os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"),
        NativeAdaptionTransport(key),
        repetitions=int(os.environ.get("LIVE_PA_REPS", "20")),
    ), indent=2, sort_keys=True))