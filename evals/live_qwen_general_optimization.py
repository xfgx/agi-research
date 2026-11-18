#!/usr/bin/env python3
"""Bounded cross-domain Qwen optimization evaluation.

The model solves three different finite optimization semantics using one
certificate protocol.  Each instance has an exact local verifier and local
heuristic/random controls.  No model output is accepted on prose alone.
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

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
MAX_TRANSPORT_RETRIES = 2
SIZE = 6


@dataclass(frozen=True)
class Task:
    domain: str
    seed: int
    prompt: str
    size: int
    optimum: int
    evaluate: Callable[[list[int]], int]
    feasible: Callable[[list[int]], bool]
    heuristic_score: int
    random_optimal_probability: float


def _best_binary(
    size: int,
    evaluate: Callable[[list[int]], int],
    feasible: Callable[[list[int]], bool],
) -> tuple[int, int]:
    best = -10**9
    optimal = 0
    for bits in itertools.product((0, 1), repeat=size):
        bits = list(bits)
        if feasible(bits):
            score = evaluate(bits)
            if score > best:
                best, optimal = score, 1
            elif score == best:
                optimal += 1
    return best, optimal


def _knapsack(seed: int) -> Task:
    rng = random.Random(seed)
    weights = [rng.randrange(2, 10) for _ in range(SIZE)]
    values = [rng.randrange(3, 18) for _ in range(SIZE)]
    capacity = 16
    def feasible(bits: list[int]) -> bool:
        return sum(w * b for w, b in zip(weights, bits)) <= capacity
    def evaluate(bits: list[int]) -> int:
        return sum(v * b for v, b in zip(values, bits))
    optimum, count = _best_binary(SIZE, evaluate, feasible)
    order = sorted(range(SIZE), key=lambda i: values[i] / weights[i], reverse=True)
    bits = [0] * SIZE
    used = 0
    for i in order:
        if used + weights[i] <= capacity:
            bits[i] = 1
            used += weights[i]
    return Task(
        "knapsack", seed,
        f"Choose a subset of {SIZE} items. weights={weights}; values={values}; "
        f"capacity={capacity}. Return {SIZE} bits; maximize total value under capacity.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _intervals(seed: int) -> Task:
    rng = random.Random(seed)
    intervals = []
    for _ in range(SIZE):
        start = rng.randrange(0, 16)
        end = start + rng.randrange(2, 7)
        weight = rng.randrange(3, 20)
        intervals.append((start, end, weight))
    def feasible(bits: list[int]) -> bool:
        selected = [intervals[i] for i, bit in enumerate(bits) if bit]
        return all(
            selected[i][1] <= selected[j][0] or selected[j][1] <= selected[i][0]
            for i in range(len(selected)) for j in range(i + 1, len(selected))
        )
    def evaluate(bits: list[int]) -> int:
        return sum(intervals[i][2] * bit for i, bit in enumerate(bits))
    optimum, count = _best_binary(SIZE, evaluate, feasible)
    order = sorted(range(SIZE), key=lambda i: intervals[i][1])
    bits = [0] * SIZE
    last_end = -1
    for i in order:
        if intervals[i][0] >= last_end:
            bits[i] = 1
            last_end = intervals[i][1]
    return Task(
        "interval_scheduling", seed,
        f"Choose non-overlapping intervals. intervals={intervals}. "
        f"Return {SIZE} bits; maximize total interval weight.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _independent_set(seed: int) -> Task:
    rng = random.Random(seed)
    edges = [
        (a, b) for a in range(SIZE) for b in range(a + 1, SIZE)
        if rng.random() < 0.35
    ]
    def feasible(bits: list[int]) -> bool:
        return all(not (bits[a] and bits[b]) for a, b in edges)
    def evaluate(bits: list[int]) -> int:
        return sum(bits)
    optimum, count = _best_binary(SIZE, evaluate, feasible)
    order = sorted(range(SIZE), key=lambda i: sum(i in edge for edge in edges), reverse=True)
    bits = [0] * SIZE
    for i in order:
        if all(not bits[j] for a, b in edges for j in ([b] if a == i else [a] if b == i else [])):
            bits[i] = 1
    return Task(
        "independent_set", seed,
        f"Choose an independent subset of {SIZE} vertices. edges={edges}. "
        f"Return {SIZE} bits; maximize the number of selected vertices.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _max_cut(seed: int) -> Task:
    rng = random.Random(seed)
    edges = [
        (a, b) for a in range(SIZE) for b in range(a + 1, SIZE)
        if rng.random() < 0.45
    ]
    def feasible(bits: list[int]) -> bool:
        return len(bits) == SIZE
    def evaluate(bits: list[int]) -> int:
        return sum(bits[a] != bits[b] for a, b in edges)
    optimum, count = _best_binary(SIZE, evaluate, feasible)
    bits = [0] * SIZE
    improved = True
    while improved:
        improved = False
        current = evaluate(bits)
        for i in range(SIZE):
            candidate = bits[:]
            candidate[i] = 1 - candidate[i]
            if evaluate(candidate) > current:
                bits = candidate
                improved = True
                break
    return Task(
        "max_cut", seed,
        f"Partition {SIZE} vertices into two sides. edges={edges}. "
        f"Return {SIZE} bits; maximize the number of edges crossing sides.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _set_cover(seed: int) -> Task:
    rng = random.Random(seed)
    universe = list(range(8))
    sets = []
    for _ in range(SIZE):
        chosen = {element for element in universe if rng.random() < 0.45}
        if not chosen:
            chosen.add(rng.choice(universe))
        sets.append(sorted(chosen))
    # Ensure coverage is possible without revealing a solution.
    for element in universe:
        if not any(element in values for values in sets):
            sets[element % SIZE].append(element)
    def feasible(bits: list[int]) -> bool:
        covered = {element for i, bit in enumerate(bits) if bit for element in sets[i]}
        return covered == set(universe)
    def evaluate(bits: list[int]) -> int:
        return -sum(bits)
    optimum, count = _best_binary(SIZE, evaluate, feasible)
    order = sorted(range(SIZE), key=lambda i: len(sets[i]), reverse=True)
    bits = [0] * SIZE
    covered: set[int] = set()
    for i in order:
        if covered != set(universe):
            bits[i] = 1
            covered.update(sets[i])
    return Task(
        "set_cover", seed,
        f"Cover universe {universe} using sets={sets}. Return {SIZE} bits; "
        "all elements must be covered and the number of selected sets minimized.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _maximum_coverage(seed: int) -> Task:
    rng = random.Random(seed)
    universe = list(range(8))
    sets = []
    for _ in range(SIZE):
        chosen = {element for element in universe if rng.random() < 0.45}
        if not chosen:
            chosen.add(rng.choice(universe))
        sets.append(sorted(chosen))
    budget = 3

    def feasible(bits: list[int]) -> bool:
        return sum(bits) <= budget

    def evaluate(bits: list[int]) -> int:
        covered = {
            element
            for i, bit in enumerate(bits)
            if bit
            for element in sets[i]
        }
        return len(covered)

    optimum, count = _best_binary(SIZE, evaluate, feasible)
    order = sorted(range(SIZE), key=lambda i: len(sets[i]), reverse=True)
    bits = [0] * SIZE
    covered: set[int] = set()
    for _ in range(budget):
        candidate = max(
            (i for i in range(SIZE) if not bits[i]),
            key=lambda i: len(set(sets[i]) - covered),
        )
        bits[candidate] = 1
        covered.update(sets[candidate])
    return Task(
        "maximum_coverage", seed,
        f"Choose at most {budget} of {SIZE} sets. universe={universe}; "
        f"sets={sets}. Return {SIZE} bits; maximize the number of covered "
        "elements.",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def _balanced_partition(seed: int) -> Task:
    rng = random.Random(seed)
    weights = [rng.randrange(2, 18) for _ in range(SIZE)]
    total = sum(weights)

    def feasible(bits: list[int]) -> bool:
        return len(bits) == SIZE

    def evaluate(bits: list[int]) -> int:
        left = sum(weight * bit for weight, bit in zip(weights, bits))
        # Maximizing the negative imbalance is a minimization problem encoded
        # in the same generic maximize-vector contract.
        return -abs(total - 2 * left)

    optimum, count = _best_binary(SIZE, evaluate, feasible)
    bits = [0] * SIZE
    current = evaluate(bits)
    improved = True
    while improved:
        improved = False
        for i in range(SIZE):
            candidate = bits[:]
            candidate[i] = 1 - candidate[i]
            score = evaluate(candidate)
            if score > current:
                bits, current = candidate, score
                improved = True
                break
    return Task(
        "balanced_partition", seed,
        f"Partition weights={weights} into two sides. Return {SIZE} bits; "
        "maximize the negative absolute difference between side totals "
        "(equivalently minimize the imbalance).",
        SIZE, optimum, evaluate, feasible,
        evaluate(bits), count / 2**SIZE,
    )


def make_tasks() -> list[Task]:
    tasks = [
        _knapsack(5101), _knapsack(5102),
        _intervals(5201), _intervals(5202),
        _independent_set(5301), _independent_set(5302),
        _max_cut(5401), _max_cut(5402),
        _set_cover(5501), _set_cover(5502),
        _maximum_coverage(5601), _maximum_coverage(5602),
        _balanced_partition(5701), _balanced_partition(5702),
    ]
    only_domain = os.environ.get("ONLY_DOMAIN")
    return [task for task in tasks if not only_domain or task.domain == only_domain]


def _find_bits(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_bits(child, pattern)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_bits(child, pattern)
            if found:
                return found
    return None


def _request(key: str, task: Task) -> tuple[str, float]:
    prompt = (
        "Solve this finite optimization task. Return exactly one bit vector "
        f"with {SIZE} bits in item/vertex order. It must be feasible and maximize "
        "the stated objective. Do not return a guessed vector.\n\n" + task.prompt
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 2000,
        "tools": [{
            "type": "function",
            "name": "submit_optimization_certificate",
            "description": f"Submit one {SIZE}-bit optimization certificate.",
            "parameters": {
                "type": "object",
                "properties": {"bits": {"type": "string", "maxLength": SIZE}},
                "required": ["bits"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    pattern = re.compile(r"(?<![01])[01]{" + str(SIZE) + r"}(?![01])")
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                result = json.loads(arguments)
                if isinstance(result, dict) and isinstance(result.get("bits"), str):
                    return result["bits"], (time.perf_counter() - started) * 1000
    found = _find_bits(payload.get("output", []), pattern)
    if found:
        return found, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no optimization certificate")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for task in make_tasks():
        proposal = None
        latency = 0.0
        last_error: Exception | None = None
        calls = 0
        for retry in range(MAX_TRANSPORT_RETRIES):
            calls += 1
            try:
                proposal, latency = _request(key, task)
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
        if proposal is None:
            result: dict[str, object] = {
                "domain": task.domain, "seed": task.seed,
                "status": "invalid_model_response", "api_calls": calls,
                "claim_accepted": False, "exact_optimum": task.optimum,
                "heuristic_score": task.heuristic_score,
                "random_optimal_probability": task.random_optimal_probability,
            }
            if isinstance(last_error, urllib.error.HTTPError):
                result["status"] = "unavailable"
                result["http_status"] = last_error.code
            elif last_error is not None:
                result["error_type"] = type(last_error).__name__
            results.append(result)
            continue
        bits = [int(bit) for bit in proposal] if len(proposal) == SIZE and set(proposal) <= {"0", "1"} else []
        feasible = len(bits) == SIZE and task.feasible(bits)
        score = task.evaluate(bits) if feasible else None
        accepted = feasible and score == task.optimum
        results.append({
            "domain": task.domain, "seed": task.seed, "status": "completed",
            "api_calls": calls, "certificate_accepted": accepted,
            "claim_accepted": accepted, "feasible": feasible,
            "score": score, "exact_optimum": task.optimum,
            "heuristic_score": task.heuristic_score,
            "random_optimal_probability": task.random_optimal_probability,
            "latency_ms": round(latency, 2),
        })
    return {
        "mode": "live_qwen_general_optimization",
        "model": MODEL,
        "results": results,
        "accepted": sum(bool(r["claim_accepted"]) for r in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))