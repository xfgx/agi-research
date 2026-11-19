#!/usr/bin/env python3
"""Bounded Qwen local search with an explicit incumbent-preserving controller.

The model chooses only a one-bit mutation. The runtime, not the model, decides
whether to keep the mutation: a non-improving candidate is rolled back. This
is an ablation of the controller boundary, not evidence of AGI.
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
    history: list[dict[str, object]],
) -> int:
    observed = "\n".join(
        "attempt={attempt}; index={index}; candidate={candidate}; candidate_score={candidate_score}; "
        "accepted={accepted}; incumbent={incumbent}; incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No mutation attempts yet."
    prompt = (
        "You control one step of local search over a hidden binary objective. "
        "The runtime will flip exactly one selected bit, score the candidate, "
        "and preserve the incumbent if the candidate is worse. Choose an index "
        "from 0 through 5. Use the complete feedback history; do not assume "
        "the objective is additive. Return only the bit index.\n"
        f"Current vector={''.join(map(str, vector))}; current_score={score}\n"
        f"Best vector={''.join(map(str, best_vector))}; best_score={best_score}\n"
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
        best_vector, best_score = vector, score
        history: list[dict[str, object]] = []
        invalid = 0
        accepted_moves = 0
        rejected_moves = 0
        calls = 0
        for attempt in range(QUERY_BUDGET):
            try:
                index = _request(key, vector, score, best_vector, best_score, history)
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
            "random_best_score": _random_baseline(objective, 23000 + episode),
            "accepted_moves": accepted_moves,
            "rejected_moves": rejected_moves,
            "invalid_queries": invalid,
            "api_calls": calls,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
            "trace": history,
        })
    return {
        "mode": "live_qwen_guarded_local_search",
        "model": MODEL,
        "query_budget": QUERY_BUDGET,
        "controller": "keep_candidate_only_if_score_improves",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
