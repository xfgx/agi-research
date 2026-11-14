"""Controlled live replay over seeded, typed sealed families."""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from family_question_policy import FamilyQuestionPolicy
from family_space import FamilyVersionSpace, _key
from quota import QuotaController, QuotaWindow
from sealed_generation import SealedFamily, family_digest, generate_families


class NativeSealedTransport:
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

    def call(self, model: str, family: SealedFamily, value: Any) -> dict[str, Any]:
        prompt = (
            f"Use the native tool for family {family.name}. Apply operation "
            f"{family.target} to this typed value: {json.dumps(value)}. "
            "Call exactly once; do not answer in prose."
        )
        payload = {
            "model": model,
            "input": prompt,
            "store": False,
            "tools": [family.tool_schema()],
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


def _extract(response: dict[str, Any], family: SealedFamily, value: Any) -> tuple[Any | None, bool]:
    output = response.get("output")
    if not isinstance(output, list):
        return None, False
    calls = [
        item for item in output
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    if len(calls) != 1 or calls[0].get("name") != family.tool_name:
        return None, False
    try:
        args = json.loads(calls[0]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return None, False
    if (
        not isinstance(args, dict)
        or set(args) != {"operation", "value"}
        or args.get("operation") != family.target
        or _key(args.get("value")) != _key(value)
    ):
        return None, False
    return family.output(value), True


def _call_verified(
    transport: NativeSealedTransport,
    model: str,
    family: SealedFamily,
    value: Any,
    quota: QuotaController,
    *,
    estimated_cost: float,
    sleep: Callable[[float], None],
) -> tuple[Any | None, bool, int, float, int | None]:
    window = quota.acquire(estimated_cost)
    if window is None:
        return None, False, 0, 0.0, 429
    started = time.perf_counter()
    try:
        response = transport.call(model, family, value)
        usage = response.get("usage")
        cost = float(usage.get("cost", 0.0)) if isinstance(usage, dict) else 0.0
        quota.record_cost(window, cost)
        output, valid = _extract(response, family, value)
        return output, valid, 1, (time.perf_counter() - started) * 1000, 200
    except urllib.error.HTTPError as exc:
        return None, False, 1, (time.perf_counter() - started) * 1000, exc.code
    except (TimeoutError, OSError, ValueError):
        return None, False, 1, (time.perf_counter() - started) * 1000, None


def _score(space: FamilyVersionSpace, family: SealedFamily) -> dict[str, int]:
    predictions = [
        space.predict(family.name, value) for value in family.holdouts
    ]
    expected = [family.output(value) for value in family.holdouts]
    return {
        "cases": len(predictions),
        "correct": sum(
            _key(prediction.value) == _key(answer)
            for prediction, answer in zip(predictions, expected)
        ),
        "abstentions": sum(prediction.value is None for prediction in predictions),
        "false_accepts": sum(
            prediction.value is not None
            and _key(prediction.value) != _key(answer)
            for prediction, answer in zip(predictions, expected)
        ),
    }


def run_live(
    model: str,
    transport: NativeSealedTransport,
    *,
    seed: int = 101,
    max_calls: int = 16,
    max_cost: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    quota = QuotaController((
        QuotaWindow("sealed-window-1", max_calls=max_calls, max_cost=max_cost),
    ))
    families_report: dict[str, Any] = {}
    attempts = 0
    latency_ms = 0.0
    unavailable = 0
    statuses: dict[str, int] = {}
    for family in generate_families(seed):
        passive = FamilyVersionSpace({family.name: family.spec})
        active = FamilyVersionSpace({family.name: family.spec})
        shared_ok = True
        for value in family.initial:
            output, valid, used, latency, status = _call_verified(
                transport, model, family, value, quota,
                estimated_cost=0.002, sleep=sleep,
            )
            attempts += used
            latency_ms += latency
            if status != 200:
                statuses[str(status)] = statuses.get(str(status), 0) + 1
            if not valid:
                shared_ok = False
            else:
                passive.observe(family.name, value, output)
                active.observe(family.name, value, output)
        if not shared_ok:
            unavailable += 1
            continue

        output, valid, used, latency, status = _call_verified(
            transport, model, family, family.passive_extra, quota,
            estimated_cost=0.002, sleep=sleep,
        )
        attempts += used
        latency_ms += latency
        if status != 200:
            statuses[str(status)] = statuses.get(str(status), 0) + 1
        if valid:
            passive.observe(family.name, family.passive_extra, output)

        policy = FamilyQuestionPolicy(active)
        decision = policy.decide(family.name, family.holdouts[0])
        if decision.kind != "ask_probe" or decision.probe is None:
            raise AssertionError(f"no probe selected for {family.name}")
        output, valid, used, latency, status = _call_verified(
            transport, model, family, decision.probe.value, quota,
            estimated_cost=0.002, sleep=sleep,
        )
        attempts += used
        latency_ms += latency
        if status != 200:
            statuses[str(status)] = statuses.get(str(status), 0) + 1
        if not valid:
            unavailable += 1
            continue
        if not policy.apply_verified_probe(decision.probe, output):
            raise AssertionError(f"stale probe for {family.name}")

        families_report[family.name] = {
            "digest": family_digest(family),
            "passive": _score(passive, family),
            "active": _score(active, family),
        }
    return {
        "model": model,
        "seed": seed,
        "api_attempts": attempts,
        "latency_ms": latency_ms,
        "unavailable_family_trials": unavailable,
        "statuses": statuses,
        "quota": quota.report(),
        "families": families_report,
    }


if __name__ == "__main__":
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    print(json.dumps(run_live(
        os.environ.get("ADAPTION_MODEL", "stack:deepseek-v4-flash-1"),
        NativeSealedTransport(key),
        seed=int(os.environ.get("SEALED_SEED", "101")),
        max_calls=int(os.environ.get("SEALED_MAX_CALLS", "16")),
        max_cost=float(os.environ.get("SEALED_MAX_COST", "0.05")),
    ), indent=2, sort_keys=True))