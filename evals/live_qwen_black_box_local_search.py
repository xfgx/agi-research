#!/usr/bin/env python3
"""Bounded Qwen local-search controller for hidden binary objectives."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from evals.live_qwen_black_box_optimization import (
    ENDPOINT,
    MODEL,
    QUERY_BUDGET,
    Objective,
    _hillclimb_baseline,
    _objectives,
    _oracle,
    _random_baseline,
)


def _find_index(value: object) -> int | None:
    if isinstance(value, str):
        match = re.search(r"(?<!\d)[0-5](?!\d)", value)
        return int(match.group(0)) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_index(child)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_index(child)
            if found is not None:
                return found
    return None


def _request(
    key: str,
    vector: tuple[int, ...],
    score: int,
    history: list[tuple[int, int, tuple[int, ...], int]],
) -> int:
    observed = "\n".join(
        f"step={step}; flipped_bit={index}; vector={''.join(map(str, state))}; score={value}"
        for step, index, state, value in [
            (step, index, state, value)
            for step, index, state, value in history
        ]
    ) or "No previous mutations."
    prompt = (
        "You control local search over a hidden binary objective. The runtime "
        "will flip exactly one selected bit and report the resulting score. "
        "Choose a bit index from 0 through 5. Use the incumbent and history; "
        "the objective formula is hidden. Return only the bit index.\n"
        f"Incumbent vector={''.join(map(str, vector))}; score={score}\n"
        f"History:\n{observed}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 400,
        "tools": [{
            "type": "function",
            "name": "flip_binary_bit",
            "description": "Choose one bit index to flip.",
            "parameters": {
                "type": "object",
                "properties": {"index": {"type": "integer", "minimum": 0, "maximum": 5}},
                "required": ["index"],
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
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict) and isinstance(value.get("index"), int):
                    return value["index"]
    found = _find_index(payload.get("output", []))
    if found is None:
        raise ValueError("provider returned no bit index")
    return found


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        oracle_vector, oracle_score = _oracle(objective)
        vector = (0,) * 6
        score = objective.score(vector)
        history: list[tuple[int, tuple[int, ...], int]] = []
        invalid = 0
        calls = 0
        for step in range(QUERY_BUDGET):
            try:
                index = _request(key, vector, score, history)
                calls += 1
                candidate = list(vector)
                candidate[index] = 1 - candidate[index]
                vector = tuple(candidate)
                score = objective.score(vector)
                history.append((step, index, vector, score))
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                calls += 1
                invalid += 1
        best = max(history, key=lambda item: item[3]) if history else None
        best_score = best[3] if best else objective.score((0,) * 6)
        results.append({
            "episode": episode,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best[2])) if best else None,
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 22000 + episode),
            "mutations": len(history),
            "invalid_queries": invalid,
            "api_calls": calls,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
        })
    return {
        "mode": "live_qwen_black_box_local_search",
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