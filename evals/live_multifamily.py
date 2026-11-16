"""Controlled live replay across sealed non-arithmetic task families."""
from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from family_question_policy import FamilyQuestionPolicy
from family_space import FamilyVersionSpace, _key


TOOL_SPECS = {
    "list_order": {
        "name": "list_transform",
        "properties": {
            "operation": {"type": "string", "enum": ["sort_asc", "reverse", "identity", "sort_desc"]},
            "value": {"type": "array", "items": {"type": "integer"}},
        },
        "target": "sort_asc",
    },
    "string_transform": {
        "name": "string_transform",
        "properties": {
            "operation": {"type": "string", "enum": ["reverse", "identity", "sort_chars"]},
            "value": {"type": "string"},
        },
        "target": "reverse",
    },
    "numeric_summary": {
        "name": "numeric_summary",
        "properties": {
            "operation": {"type": "string", "enum": ["max", "min", "first", "last"]},
            "value": {"type": "array", "items": {"type": "integer"}},
        },
        "target": "max",
    },
}


@dataclass(frozen=True)
class FamilyTask:
    family: str
    value: Any
    target: str


@dataclass(frozen=True)
class Trace:
    verified: bool
    output: Any | None
    cost: float
    attempts: int
    status_code: int | None


def _tool(family: str) -> dict[str, Any]:
    spec = TOOL_SPECS[family]
    return {
        "type": "function",
        "name": spec["name"],
        "description": f"Apply the {family} operation to the supplied value.",
        "parameters": {
            "type": "object",
            "properties": spec["properties"],
            "required": ["operation", "value"],
            "additionalProperties": False,
        },
        "strict": True,
    }


def _extract(response: dict[str, Any], family: str) -> tuple[str | None, Any | None, bool]:
    output = response.get("output")
    spec = TOOL_SPECS[family]
    if not isinstance(output, list):
        return None, None, False
    calls = [
        item for item in output
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    if len(calls) != 1 or calls[0].get("name") != spec["name"]:
        return None, None, False
    try:
        args = json.loads(calls[0]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return None, None, False
    if not isinstance(args, dict) or set(args) != {"operation", "value"}:
        return None, None, False
    return args.get("operation"), args.get("value"), True


class NativeFamilyTransport:
    def __init__(
        self,
        api_key: str,
        url: str = "https://api.prod.adaptionlabs.ai/api/v1/responses",
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.api_key, self.url = api_key, url
        self.opener = opener or urllib.request.urlopen

    def call(self, model: str, task: FamilyTask) -> dict[str, Any]:
        prompt = (
            f"Use the native tool for family {task.family}. Apply operation "
            f"{task.target} to this value: {json.dumps(task.value)}. "
            "Call the tool exactly once and do not answer in prose."
        )
        payload = {
            "model": model,
            "input": prompt,
            "store": False,
            "tools": [_tool(task.family)],
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with self.opener(request, timeout=60) as response:
            return json.loads(response.read())


def _reference_output(family: str, target: str, value: Any) -> Any:
    spec = FamilyVersionSpace().specs[family]
    rules = {rule.name: rule for rule in spec.rules}
    return rules[target].run(value)


def _verified(
    transport: NativeFamilyTransport,
    model: str,
    task: FamilyTask,
    *,
    max_retries: int,
    sleep: Callable[[float], None],
) -> Trace:
    attempts = 0
    while True:
        attempts += 1
        try:
            response = transport.call(model, task)
            operation, value, valid = _extract(response, task.family)
            usage = response.get("usage")
            cost = float(usage.get("cost", 0.0)) if isinstance(usage, dict) else 0.0
            expected = _reference_output(task.family, task.target, task.value)
            verified = (
                valid and operation == task.target
                and _key(value) == _key(task.value)
            )
            return Trace(
                verified,
                expected if verified else None,
                cost,
                attempts,
                200,
            )
        except urllib.error.HTTPError as exc:
            if exc.code not in {408, 429, 500, 502, 503, 504} or attempts > max_retries:
                return Trace(False, None, 0.0, attempts, exc.code)
            sleep(0.25 * attempts)
        except (TimeoutError, OSError, ValueError):
            if attempts > max_retries:
                return Trace(False, None, 0.0, attempts, None)
            sleep(0.25 * attempts)


def _seed(family: str) -> list[FamilyTask]:
    target = TOOL_SPECS[family]["target"]
    values = {
        "list_order": ([1, 2, 3], [2, 3, 4]),
        "string_transform": ("aba", "level"),
        "numeric_summary": ([4, 4], [2, 2]),
    }[family]
    return [FamilyTask(family, value, target) for value in values]


def _passive_extra(family: str) -> FamilyTask:
    target = TOOL_SPECS[family]["target"]
    value = {
        "list_order": [3, 4, 5],
        "string_transform": "radar",
        "numeric_summary": [7, 7],
    }[family]
    return FamilyTask(family, value, target)


def _holdouts(family: str, rng: random.Random) -> list[Any]:
    if family == "list_order":
        return [[3, 1, 2], [4, 1, 3], [2, 4, 1]]
    if family == "string_transform":
        return ["cab", "drawer", "stressed"]
    return [[3, 1], [1, 3], [5, 2]]


def run_live(
    model: str,
    transport: NativeFamilyTransport,
    *,
    repetitions: int = 3,
    seed: int = 71,
    max_retries: int = 1,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    totals = {
        family: {
            "passive": {"cases": 0, "correct": 0, "abstentions": 0, "false_accepts": 0},
            "active": {"cases": 0, "correct": 0, "abstentions": 0, "false_accepts": 0},
            "completed": 0,
        }
        for family in TOOL_SPECS
    }
    calls = attempts = 0
    cost = 0.0
    unavailable = 0
    statuses: dict[str, int] = {}
    for index in range(repetitions):
        rng = random.Random(seed + index)
        for family in TOOL_SPECS:
            passive = FamilyVersionSpace()
            active = FamilyVersionSpace()
            shared_ok = True
            for task in _seed(family):
                trace = _verified(
                    transport, model, task,
                    max_retries=max_retries, sleep=sleep,
                )
                calls += 1
                attempts += trace.attempts
                cost += trace.cost
                if trace.status_code != 200:
                    statuses[str(trace.status_code)] = statuses.get(str(trace.status_code), 0) + 1
                if not trace.verified:
                    shared_ok = False
                elif trace.output is not None:
                    passive.observe(family, task.value, trace.output)
                    active.observe(family, task.value, trace.output)
            if not shared_ok:
                unavailable += 1
                continue

            passive_task = _passive_extra(family)
            passive_trace = _verified(
                transport, model, passive_task,
                max_retries=max_retries, sleep=sleep,
            )
            calls += 1
            attempts += passive_trace.attempts
            cost += passive_trace.cost
            if passive_trace.status_code != 200:
                statuses[str(passive_trace.status_code)] = statuses.get(str(passive_trace.status_code), 0) + 1
            if passive_trace.verified and passive_trace.output is not None:
                passive.observe(family, passive_task.value, passive_trace.output)

            policy = FamilyQuestionPolicy(active)
            decision = policy.decide(family, _holdouts(family, rng)[0])
            if decision.kind != "ask_probe" or decision.probe is None:
                raise AssertionError(f"no active probe for {family}")
            active_task = FamilyTask(family, decision.probe.value, TOOL_SPECS[family]["target"])
            active_trace = _verified(
                transport, model, active_task,
                max_retries=max_retries, sleep=sleep,
            )
            calls += 1
            attempts += active_trace.attempts
            cost += active_trace.cost
            if active_trace.status_code != 200:
                statuses[str(active_trace.status_code)] = statuses.get(str(active_trace.status_code), 0) + 1
            if not active_trace.verified or active_trace.output is None:
                unavailable += 1
                continue
            if not policy.apply_verified_probe(decision.probe, active_trace.output):
                raise AssertionError(f"active probe became stale for {family}")

            tests = _holdouts(family, rng)
            for arm, space in (("passive", passive), ("active", active)):
                predictions = [space.predict(family, value) for value in tests]
                totals[family][arm]["cases"] += len(tests)
                totals[family][arm]["correct"] += sum(
                    prediction.value == _reference_output(
                        family, TOOL_SPECS[family]["target"], value
                    )
                    for prediction, value in zip(predictions, tests)
                )
                totals[family][arm]["abstentions"] += sum(
                    prediction.value is None for prediction in predictions
                )
                totals[family][arm]["false_accepts"] += sum(
                    prediction.value is not None and prediction.value != _reference_output(
                        family, TOOL_SPECS[family]["target"], value
                    )
                    for prediction, value in zip(predictions, tests)
                )
            totals[family]["completed"] += 1
    return {
        "model": model,
        "requested_repetitions": repetitions,
        "api_calls": calls,
        "api_attempts": attempts,
        "cost": cost,
        "unavailable_family_trials": unavailable,
        "statuses": statuses,
        "families": totals,
        "branch_calls_per_completed_family_trial": 1,
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run_live(
        os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"),
        NativeFamilyTransport(key),
        repetitions=int(os.environ.get("LIVE_MULTI_REPS", "3")),
    ), indent=2, sort_keys=True))