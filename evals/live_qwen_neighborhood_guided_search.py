#!/usr/bin/env python3
"""Bounded Qwen search with a runtime-provided one-bit neighbourhood table.

This ablation tests whether the previous failure was mainly an information
bottleneck. Qwen still chooses the move; the runtime exposes all six candidate
scores for the current incumbent and preserves only strict improvements.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from evals.live_qwen_black_box_optimization import (
    ENDPOINT,
    MODEL,
    QUERY_BUDGET,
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
    best_vector: tuple[int, ...],
    best_score: int,
    neighbours: list[tuple[int, tuple[int, ...], int]],
    history: list[dict[str, object]],
) -> int:
    table = "\n".join(
        f"index={index}; candidate={''.join(map(str, candidate))}; candidate_score={candidate_score}"
        for index, candidate, candidate_score in neighbours
    )
    observed = "\n".join(
        "attempt={attempt}; selected_index={index}; selected_score={candidate_score}; accepted={accepted}; "
        "incumbent={incumbent}; incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No previous moves."
    prompt = (
        "You control one step of local search over a hidden binary objective. "
        "The runtime has evaluated every one-bit neighbour of the current vector. "
        "Select the index with the best candidate score; the runtime will preserve "
        "the incumbent if no improvement exists. Return only the bit index.\n"
        f"Current vector={''.join(map(str, vector))}; current_score={score}\n"
        f"Best vector={''.join(map(str, best_vector))}; best_score={best_score}\n"
        f"Neighbour table:\n{table}\n"
        f"History:\n{observed}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 400,
        "tools": [{
            "type": "function",
            "name": "choose_neighbour",
            "description": "Choose one index from the evaluated one-bit neighbourhood.",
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
        best_vector, best_score = vector, score
        history: list[dict[str, object]] = []
        invalid = 0
        accepted_moves = 0
        rejected_moves = 0
        calls = 0
        for attempt in range(QUERY_BUDGET):
            neighbours = []
            for index in range(6):
                candidate = list(vector)
                candidate[index] = 1 - candidate[index]
                candidate_vector = tuple(candidate)
                neighbours.append((index, candidate_vector, objective.score(candidate_vector)))
            try:
                index = _request(key, vector, score, best_vector, best_score, neighbours, history)
                calls += 1
                candidate = list(vector)
                candidate[index] = 1 - candidate[index]
                candidate_vector = tuple(candidate)
                candidate_score = objective.score(candidate_vector)
                accepted = candidate_score > score
                if accepted:
                    vector, score = candidate_vector, candidate_score
                    accepted_moves += 1
                    if score > best_score:
                        best_vector, best_score = vector, score
                else:
                    rejected_moves += 1
                history.append({
                    "attempt": attempt,
                    "index": index,
                    "candidate": "".join(map(str, candidate_vector)),
                    "candidate_score": candidate_score,
                    "accepted": accepted,
                    "incumbent": "".join(map(str, vector)),
                    "incumbent_score": score,
                    "neighbour_scores": [row[2] for row in neighbours],
                })
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                calls += 1
                invalid += 1
        results.append({
            "episode": episode,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best_vector)),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 24000 + episode),
            "accepted_moves": accepted_moves,
            "rejected_moves": rejected_moves,
            "invalid_queries": invalid,
            "api_calls": calls,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
            "trace": history,
        })
    return {
        "mode": "live_qwen_neighborhood_guided_search",
        "model": MODEL,
        "query_budget": QUERY_BUDGET,
        "controller": "runtime_supplies_all_one_bit_neighbor_scores_and_keeps_improvements",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
