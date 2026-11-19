#!/usr/bin/env python3
"""Bounded Qwen black-box optimization with a score-only query."""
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

MODEL = "stack:qwen3-5-397b-1"
ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
QUERY_BUDGET = 6
VECTOR_SIZE = 6


@dataclass(frozen=True)
class Objective:
    linear: tuple[int, ...]
    interactions: tuple[tuple[int, int, int], ...]

    def score(self, vector: tuple[int, ...]) -> int:
        total = sum(weight * bit for weight, bit in zip(self.linear, vector))
        total += sum(
            weight * vector[left] * vector[right]
            for left, right, weight in self.interactions
        )
        return total


def _objectives() -> list[Objective]:
    return [
        Objective((3, -2, 5, 1, -4, 2), ((0, 1, 4), (1, 4, -5), (2, 3, 3), (3, 5, -2))),
        Objective((-1, 6, 2, -3, 4, 1), ((0, 2, 5), (1, 3, -4), (2, 5, 4), (4, 5, -3))),
        Objective((4, 1, -3, 5, 2, -2), ((0, 5, 6), (1, 2, -5), (2, 4, 4), (3, 4, 3))),
    ]


def _vectors() -> list[tuple[int, ...]]:
    return list(itertools.product((0, 1), repeat=VECTOR_SIZE))


def _oracle(objective: Objective) -> tuple[tuple[int, ...], int]:
    return max(
        ((vector, objective.score(vector)) for vector in _vectors()),
        key=lambda item: item[1],
    )


def _random_baseline(objective: Objective, seed: int) -> int:
    rng = random.Random(seed)
    sampled = rng.sample(_vectors(), QUERY_BUDGET)
    return max(objective.score(vector) for vector in sampled)


def _hillclimb_baseline(objective: Objective) -> int:
    vector = (0,) * VECTOR_SIZE
    best = objective.score(vector)
    queries = 1
    while queries < QUERY_BUDGET:
        candidates = []
        for index in range(VECTOR_SIZE):
            candidate = list(vector)
            candidate[index] = 1 - candidate[index]
            candidates.append(tuple(candidate))
        candidate = max(candidates, key=objective.score)
        score = objective.score(candidate)
        queries += 1
        if score <= best:
            break
        vector, best = candidate, score
    return best


def _find_vector(value: object) -> tuple[int, ...] | None:
    if isinstance(value, str):
        match = re.search(r"(?<![01])[01]{6}(?![01])", value)
        if match:
            return tuple(int(bit) for bit in match.group(0))
    if isinstance(value, dict):
        for child in value.values():
            found = _find_vector(child)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_vector(child)
            if found is not None:
                return found
    return None


def _request(
    key: str,
    history: list[tuple[tuple[int, ...], int]],
    remaining: int,
) -> tuple[int, ...]:
    observed = "\n".join(
        f"vector={''.join(map(str, vector))}; score={score}"
        for vector, score in history
    ) or "No vectors queried yet."
    prompt = (
        "Optimize an unknown binary objective using a score-only query. "
        f"Choose one new six-bit vector to query; {remaining} queries remain. "
        "The objective is fixed but its formula is hidden. Return only the "
        "six-bit vector.\nObserved query history:\n" + observed
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 500,
        "tools": [{
            "type": "function",
            "name": "query_binary_objective",
            "description": "Query the hidden objective on one six-bit vector.",
            "parameters": {
                "type": "object",
                "properties": {"vector": {"type": "string", "maxLength": VECTOR_SIZE}},
                "required": ["vector"],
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
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    found = _find_vector(payload.get("output", []))
    if found is None:
        raise ValueError("provider returned no six-bit vector")
    return found


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, objective in enumerate(_objectives(), start=1):
        oracle_vector, oracle_score = _oracle(objective)
        history: list[tuple[tuple[int, ...], int]] = []
        invalid = 0
        api_calls = 0
        for query_index in range(QUERY_BUDGET):
            try:
                vector = _request(key, history, QUERY_BUDGET - query_index)
                api_calls += 1
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid += 1
                api_calls += 1
                continue
            score = objective.score(vector)
            history.append((vector, score))
        best_observed = max((score for _, score in history), default=-10**9)
        results.append({
            "episode": index,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_observed,
            "model_best_vector": (
                "".join(map(str, max(history, key=lambda item: item[1])[0]))
                if history else None
            ),
            "random_best_score": _random_baseline(objective, 19000 + index),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "unique_queries": len({vector for vector, _ in history}),
            "invalid_queries": invalid,
            "api_calls": api_calls,
            "claim_accepted": best_observed == oracle_score,
            "status": "completed" if history else "invalid_model_response",
        })
    return {
        "mode": "live_qwen_black_box_optimization",
        "model": MODEL,
        "query_budget": QUERY_BUDGET,
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))