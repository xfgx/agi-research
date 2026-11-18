#!/usr/bin/env python3
"""Bounded Qwen test for outer objective selection plus inner optimization.

This is not an AGI test.  It asks the model to select one task from a small
portfolio and return a certificate for that task.  The local verifier
enumerates every task/vector pair, so a certificate is accepted only when the
joint objective (selected task, feasible vector) is globally optimal.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from evals.live_qwen_general_optimization import (
    MODEL,
    _balanced_partition,
    _maximum_coverage,
    _max_cut,
)

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MAX_TRANSPORT_RETRIES = 2
SIZE = 6


@dataclass(frozen=True)
class Candidate:
    task_id: str
    prompt: str
    feasible: Callable[[list[int]], bool]
    quality: Callable[[list[int]], float]
    benefit: float
    cost: float
    heuristic_bits: list[int]


def _all_bits() -> list[list[int]]:
    return [list(bits) for bits in itertools.product((0, 1), repeat=SIZE)]


def _candidate(task_id: str, task, benefit: float, cost: float) -> Candidate:
    # Quality is normalized locally so the outer objective is comparable
    # across unrelated inner optimization semantics.
    optimum = max(
        task.evaluate(bits)
        for bits in _all_bits()
        if task.feasible(bits)
    )
    minimum = min(
        task.evaluate(bits)
        for bits in _all_bits()
        if task.feasible(bits)
    )
    span = max(1, optimum - minimum)

    def quality(bits: list[int]) -> float:
        return (task.evaluate(bits) - minimum) / span

    # The cost is an explicit environment-side penalty.  It is not chosen
    # after seeing the model's answer.
    return Candidate(
        task_id=task_id,
        prompt=task.prompt,
        feasible=task.feasible,
        quality=quality,
        benefit=benefit,
        cost=cost,
        heuristic_bits=[
            int(bit)
            for bit in _heuristic_for_task(task)
        ],
    )


def _heuristic_for_task(task) -> list[int]:
    # Generic coordinate ascent, intentionally not exhaustive.
    bits = [0] * SIZE
    if not task.feasible(bits):
        bits = next(bits for bits in _all_bits() if task.feasible(bits))
    while True:
        current = task.evaluate(bits)
        improving = []
        for index in range(SIZE):
            candidate = bits[:]
            candidate[index] = 1 - candidate[index]
            if task.feasible(candidate) and task.evaluate(candidate) > current:
                improving.append(candidate)
        if not improving:
            return bits
        bits = max(improving, key=task.evaluate)


def make_portfolios() -> list[list[Candidate]]:
    return [
        [
            _candidate("coverage", _maximum_coverage(5601), 0.80, 0.18),
            _candidate("partition", _balanced_partition(5702), 0.95, 0.12),
            _candidate("cut", _max_cut(5402), 0.75, 0.20),
        ],
        [
            _candidate("coverage", _maximum_coverage(5602), 0.70, 0.10),
            _candidate("partition", _balanced_partition(5701), 0.85, 0.22),
            _candidate("cut", _max_cut(5401), 0.90, 0.08),
        ],
        [
            _candidate("coverage", _maximum_coverage(5601), 0.92, 0.18),
            _candidate("partition", _balanced_partition(5701), 0.82, 0.16),
            _candidate("cut", _max_cut(5401), 0.78, 0.14),
        ],
    ]


def _utility(candidate: Candidate, bits: list[int]) -> float:
    if len(bits) != SIZE or not candidate.feasible(bits):
        return float("-inf")
    return candidate.benefit * candidate.quality(bits) - candidate.cost


def _oracle(portfolio: list[Candidate]) -> tuple[str, str, float]:
    best: tuple[str, str, float] | None = None
    for candidate in portfolio:
        for bits in _all_bits():
            utility = _utility(candidate, bits)
            result = (candidate.task_id, "".join(map(str, bits)), utility)
            if best is None or utility > best[2]:
                best = result
    assert best is not None
    return best


def _baseline(portfolio: list[Candidate], mode: str) -> tuple[str, str, float]:
    if mode == "heuristic":
        return max(
            (
                (
                    candidate.task_id,
                    "".join(map(str, candidate.heuristic_bits)),
                    _utility(candidate, candidate.heuristic_bits),
                )
                for candidate in portfolio
            ),
            key=lambda row: row[2],
        )
    if mode == "random":
        rng = random.Random(1729 + len(portfolio))
        candidate = rng.choice(portfolio)
        bits = [rng.randrange(2) for _ in range(SIZE)]
        while not candidate.feasible(bits):
            bits = [rng.randrange(2) for _ in range(SIZE)]
        return candidate.task_id, "".join(map(str, bits)), _utility(candidate, bits)
    raise ValueError(mode)


def _find_text(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_text(child, pattern)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_text(child, pattern)
            if found:
                return found
    return None


def _request(key: str, portfolio: list[Candidate]) -> tuple[str, str, float]:
    candidate_text = "\n\n".join(
        f"TASK {candidate.task_id} (outer benefit {candidate.benefit}; "
        f"outer cost {candidate.cost}):\n{candidate.prompt}"
        for candidate in portfolio
    )
    prompt = (
        "Choose exactly one task and solve it. The outer utility is "
        "benefit-weighted normalized task quality minus the explicit outer cost. Return one "
        "task_id and one feasible six-bit vector; the local verifier will "
        "accept only the globally best task/vector pair. Do not return prose.\n\n"
        + candidate_text
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 1200,
        "tools": [{
            "type": "function",
            "name": "submit_meta_optimization_certificate",
            "description": "Submit one selected task and its six-bit certificate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "enum": ["coverage", "partition", "cut"],
                    },
                    "bits": {"type": "string", "maxLength": SIZE},
                },
                "required": ["task_id", "bits"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict):
                    task_id = value.get("task_id")
                    bits = value.get("bits")
                    if isinstance(task_id, str) and isinstance(bits, str):
                        return task_id, bits, (time.perf_counter() - started) * 1000
    found_bits = _find_text(
        payload.get("output", []),
        re.compile(r"(?<![01])[01]{6}(?![01])"),
    )
    found_task = _find_text(
        payload.get("output", []),
        re.compile(r"\b(?:coverage|partition|cut)\b"),
    )
    if found_bits and found_task:
        return found_task, found_bits, (time.perf_counter() - started) * 1000
    if found_bits:
        raise ValueError("vector without task_id")
    raise ValueError("provider returned no meta certificate")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, portfolio in enumerate(make_portfolios(), start=1):
        oracle_task, oracle_bits, oracle_utility = _oracle(portfolio)
        heuristic = _baseline(portfolio, "heuristic")
        random_control = _baseline(portfolio, "random")
        proposal = None
        latency = 0.0
        last_error: Exception | None = None
        calls = 0
        for retry in range(MAX_TRANSPORT_RETRIES):
            calls += 1
            try:
                proposal = _request(key, portfolio)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            if retry + 1 < MAX_TRANSPORT_RETRIES:
                time.sleep(2**retry)
        row: dict[str, object] = {
            "episode": index,
            "oracle_task": oracle_task,
            "oracle_bits": oracle_bits,
            "oracle_utility": round(oracle_utility, 6),
            "heuristic_task": heuristic[0],
            "heuristic_utility": round(heuristic[2], 6),
            "random_task": random_control[0],
            "random_utility": round(random_control[2], 6),
            "api_calls": calls,
        }
        if proposal is None:
            row["status"] = "invalid_model_response"
            row["claim_accepted"] = False
            if isinstance(last_error, urllib.error.HTTPError):
                row["status"] = "unavailable"
                row["http_status"] = last_error.code
            elif last_error is not None:
                row["error_type"] = type(last_error).__name__
        else:
            task_id, bits, latency = proposal
            candidate = next((c for c in portfolio if c.task_id == task_id), None)
            utility = (
                _utility(candidate, [int(bit) for bit in bits])
                if candidate and len(bits) == SIZE and set(bits) <= {"0", "1"}
                else float("-inf")
            )
            row.update({
                "status": "completed",
                "proposal_task": task_id,
                "proposal_bits": bits,
                "proposal_utility": round(utility, 6),
                "claim_accepted": (
                    utility == oracle_utility
                ),
                "latency_ms": round(latency, 2),
            })
        results.append(row)
    return {
        "mode": "live_qwen_meta_objective_selection",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))