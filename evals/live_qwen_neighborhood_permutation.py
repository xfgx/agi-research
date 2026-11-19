#!/usr/bin/env python3
"""A/B test for neighbourhood-score ordering in Qwen local search.

Both variants expose bit index + one-bit candidate score, but omit candidate
vector strings. The ordered variant always lists indices 0..5; the permuted
variant randomises row order per step. The runtime still enforces rollback of
non-improving moves.
"""
from __future__ import annotations

import json
import os
import random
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
    best_score: int,
    rows: list[tuple[int, int]],
    history: list[dict[str, object]],
    mode: str,
) -> int:
    table = "\n".join(f"bit_index={index}; candidate_score={candidate_score}" for index, candidate_score in rows)
    observed = "\n".join(
        "attempt={attempt}; selected_index={index}; selected_score={candidate_score}; accepted={accepted}; "
        "incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No previous moves."
    prompt = (
        "You control one step of local search over a hidden binary objective. "
        "The runtime has scored every one-bit neighbour. Choose the bit_index "
        "with the highest candidate_score in the table. The table order may be "
        "arbitrary; do not choose by row position. Return only the bit index.\n"
        f"Presentation={mode}; current_vector={''.join(map(str, vector))}; current_score={score}; best_score={best_score}\n"
        f"Neighbour score table:\n{table}\n"
        f"History:\n{observed}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 400,
        "tools": [{
            "type": "function",
            "name": "choose_bit",
            "description": "Choose the bit_index with the highest candidate score.",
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


def _run_variant(key: str, mode: str, seed_offset: int) -> list[dict[str, object]]:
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
        for attempt in range(QUERY_BUDGET):
            rows = []
            for index in range(6):
                candidate = list(vector)
                candidate[index] = 1 - candidate[index]
                rows.append((index, objective.score(tuple(candidate))))
            if mode == "permuted":
                random.Random(seed_offset + episode * 100 + attempt).shuffle(rows)
            try:
                index = _request(key, vector, score, best_score, rows, history, mode)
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
                    "candidate_score": candidate_score,
                    "accepted": accepted,
                    "incumbent": "".join(map(str, vector)),
                    "incumbent_score": score,
                    "row_order": [row[0] for row in rows],
                })
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid += 1
        results.append({
            "presentation": mode,
            "episode": episode,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best_vector)),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 25000 + seed_offset + episode),
            "accepted_moves": accepted_moves,
            "rejected_moves": rejected_moves,
            "invalid_queries": invalid,
            "api_calls": QUERY_BUDGET,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
            "trace": history,
        })
    return results


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    ordered = _run_variant(key, "ordered", 0)
    permuted = _run_variant(key, "permuted", 26000)
    results = ordered + permuted
    return {
        "mode": "live_qwen_neighborhood_permutation",
        "model": MODEL,
        "query_budget_per_episode": QUERY_BUDGET,
        "variants": ["ordered", "permuted"],
        "result_count": len(results),
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
