"""Bounded live evidence collection through native function calling.

This runner measures the policy on API-generated traces without conflating
model output formatting with tool-use ability. The model must emit a native
``function_call`` item for the registered calculator; the expression is then
verified locally by the restricted arithmetic interpreter before it can teach
VersionSpace.

The runner is intentionally bounded and stores only derived aggregate data.
It never writes the API key or raw model responses.
"""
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
from typing import Any, Callable, Mapping

# When run as ``python evals/live_evidence.py``, Python puts ``evals`` before
# ``src`` on sys.path; both directories contain a version_space.py. Make the
# production implementation unambiguous without requiring a shell-specific
# PYTHONPATH ordering.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from restricted_code import restricted_code
from version_space import VersionSpace


CALCULATOR_TOOL = {
    "type": "function",
    "name": "calculator",
    "description": "Evaluate one bounded arithmetic expression.",
    "parameters": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    "strict": True,
}


@dataclass(frozen=True)
class EvidenceRow:
    operator: str
    task: str
    schema_valid: bool
    tool_called: bool
    verified: bool
    unavailable: bool
    expected: str
    observed: str | None
    cost: float
    latency_ms: float
    attempts: int = 1
    status_code: int | None = None


class NativeAdaptionTransport:
    """Minimal Responses API transport using native function calls."""

    def __init__(
        self,
        api_key: str,
        url: str = "https://api.prod.adaptionlabs.ai/api/v1/responses",
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.api_key = api_key
        self.url = url
        self.opener = opener or urllib.request.urlopen

    def call(self, model: str, task: str) -> dict[str, Any]:
        prompt = (
            "Solve the arithmetic task by calling the native calculator tool. "
            "You must call the tool exactly once and must not answer directly. "
            f"Task: {task}"
        )
        payload = {
            "model": model,
            "input": prompt,
            "store": False,
            "tools": [CALCULATOR_TOOL],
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


def extract_calculator_call(response: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Return the expression and whether the native call shape was valid."""
    output = response.get("output")
    if not isinstance(output, list):
        return None, False
    calls = [
        item for item in output
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    if len(calls) != 1 or calls[0].get("name") != "calculator":
        return None, False
    arguments = calls[0].get("arguments")
    if not isinstance(arguments, str):
        return None, False
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return None, False
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"expression"}
        or not isinstance(parsed["expression"], str)
    ):
        return None, False
    return parsed["expression"], True


def _operands(rng: random.Random) -> tuple[int, int]:
    left, right = rng.randint(1, 99), rng.randint(1, 99)
    while left == right:
        right = rng.randint(1, 99)
    return left, right


def _task(operator: str, index: int, rng: random.Random) -> tuple[str, str]:
    left, right = _operands(rng)
    if operator == "*":
        if index % 2:
            return f"{left} * {right}", str(left * right)
        return f"compute {left} times {right}", str(left * right)
    if operator == "+":
        if index % 2:
            return f"{left} + {right}", str(left + right)
        return f"compute {left} plus {right}", str(left + right)
    raise ValueError(f"unsupported live operator: {operator}")


def _row_from_response(
    operator: str,
    task: str,
    expected: str,
    response: Mapping[str, Any],
    latency_ms: float,
) -> EvidenceRow:
    expression, valid = extract_calculator_call(response)
    observed: str | None = None
    verified = False
    if valid and expression is not None:
        result = restricted_code.run(expression)
        if result.ok:
            observed = result.output
            verified = observed == expected
    usage = response.get("usage")
    cost = float(usage.get("cost", 0.0)) if isinstance(usage, dict) else 0.0
    return EvidenceRow(
        operator, task, valid, valid, verified, False, expected, observed,
        cost, latency_ms, 1, 200,
    )


def collect(
    model: str,
    transport: NativeAdaptionTransport,
    *,
    per_operator: int = 200,
    seed: int = 11,
    max_retries: int = 1,
    sleep: Callable[[float], None] = time.sleep,
    inter_call_delay: float = 0.0,
) -> dict[str, Any]:
    """Collect a fixed number of native traces and replay them locally."""
    if per_operator < 1:
        raise ValueError("per_operator must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")

    rng = random.Random(seed)
    rows: list[EvidenceRow] = []
    for operator in ("*", "+"):
        for index in range(per_operator):
            task, expected = _task(operator, index, rng)
            attempts = 0
            started = time.perf_counter()
            while True:
                attempts += 1
                try:
                    response = transport.call(model, task)
                    rows.append(_row_from_response(
                        operator, task, expected, response,
                        (time.perf_counter() - started) * 1000,
                    ))
                    if inter_call_delay:
                        sleep(inter_call_delay)
                    break
                except urllib.error.HTTPError as exc:
                    retryable = exc.code in {408, 429, 500, 502, 503, 504}
                    if not retryable or attempts > max_retries:
                        rows.append(EvidenceRow(
                            operator, task, False, False, False, True,
                            expected, None, 0.0,
                            (time.perf_counter() - started) * 1000,
                            attempts, exc.code,
                        ))
                        if inter_call_delay:
                            sleep(inter_call_delay)
                        break
                    sleep(0.25 * attempts)
                except (TimeoutError, OSError, ValueError, json.JSONDecodeError):
                    if attempts > max_retries:
                        rows.append(EvidenceRow(
                            operator, task, False, False, False, True,
                            expected, None, 0.0,
                            (time.perf_counter() - started) * 1000,
                            attempts, None,
                        ))
                        if inter_call_delay:
                            sleep(inter_call_delay)
                        break
                    sleep(0.25 * attempts)

    gate = VersionSpace()
    teachable = 0
    for row in rows:
        if row.verified:
            expression = (
                row.task.replace(" times ", "*")
                .replace(" plus ", "+")
                if row.task.startswith("compute ")
                else row.task
            )
            gate.observe(row.task, expression.replace(" ", ""), row.expected)
            teachable += 1

    holdouts = {
        task: gate.predict(task).value
        for task in (
            "17 * 23",
            "compute 4 times 11",
            "17 + 23",
            "compute 17 plus 23",
        )
    }
    return {
        "model": model,
        "requested_per_operator": per_operator,
        "rows": len(rows),
        "attempts": sum(row.attempts for row in rows),
        "schema_valid": sum(row.schema_valid for row in rows),
        "native_tool_calls": sum(row.tool_called for row in rows),
        "verified": sum(row.verified for row in rows),
        "unavailable": sum(row.unavailable for row in rows),
        "teachable": teachable,
        "cost": sum(row.cost for row in rows),
        "latency_ms": sum(row.latency_ms for row in rows),
        "unavailable_statuses": {
            str(status): sum(
                row.unavailable and row.status_code == status for row in rows
            )
            for status in sorted({
                row.status_code for row in rows
                if row.unavailable and row.status_code is not None
            })
        },
        "unavailable_without_status": sum(
            row.unavailable and row.status_code is None for row in rows
        ),
        "holdouts": holdouts,
        "by_operator": {
            operator: {
                "rows": sum(row.operator == operator for row in rows),
                "verified": sum(
                    row.operator == operator and row.verified for row in rows
                ),
                "unavailable": sum(
                    row.operator == operator and row.unavailable for row in rows
                ),
            }
            for operator in ("*", "+")
        },
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    model = os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1")
    n = int(os.environ.get("LIVE_EVIDENCE_N", "200"))
    report = collect(model, NativeAdaptionTransport(key), per_operator=n)
    print(json.dumps(report, indent=2, sort_keys=True))