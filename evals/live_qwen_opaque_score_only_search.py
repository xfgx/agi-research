#!/usr/bin/env python3
"""Bounded opaque-action search without a neighbourhood score table.

Qwen chooses a stable but per-episode random action label. The runtime applies
that one hidden bit mutation, reports only the resulting score/state summary,
and keeps strict improvements. This tests active action search rather than
reading a precomputed neighbourhood table.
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

LABELS = ("op_rav", "op_tul", "op_mek", "op_siv", "op_nor", "op_zed")


def _find_label(value: object, allowed: set[str]) -> str | None:
    if isinstance(value, str):
        for label in allowed:
            if label in value:
                return label
        match = re.search(r"op_[a-z]{3}", value)
        return match.group(0) if match and match.group(0) in allowed else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_label(child, allowed)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_label(child, allowed)
            if found is not None:
                return found
    return None


def _request(
    key: str,
    vector: tuple[int, ...],
    score: int,
    best_score: int,
    history: list[dict[str, object]],
) -> str:
    observed = "\n".join(
        "step={step}; selected_label={label}; candidate_vector={candidate}; candidate_score={candidate_score}; "
        "accepted={accepted}; incumbent={incumbent}; incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No actions have been tried."
    prompt = (
        "You are exploring a hidden binary objective through opaque actions. "
        "Choose exactly one action_label from the available labels. The runtime "
        "will apply the corresponding hidden mutation and report its consequence. "
        "Labels have no semantic meaning; use the history to avoid unproductive "
        "repetition. Return only one available action_label.\n"
        f"Current_vector={''.join(map(str, vector))}; current_score={score}; best_score={best_score}\n"
        f"Available_labels={', '.join(LABELS)}\nHistory:\n{observed}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 400,
        "tools": [{
            "type": "function",
            "name": "apply_opaque_action",
            "description": "Choose one opaque action label to apply.",
            "parameters": {
                "type": "object",
                "properties": {"action_label": {"type": "string", "enum": list(LABELS)}},
                "required": ["action_label"],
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
    allowed = set(LABELS)
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict) and value.get("action_label") in allowed:
                    return value["action_label"]
    found = _find_label(payload.get("output", []), allowed)
    if found is None:
        raise ValueError("provider returned no valid action label")
    return found


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        oracle_vector, oracle_score = _oracle(objective)
        mapping = dict(zip(LABELS, random.Random(30000 + episode).sample(range(6), 6)))
        vector = (0,) * 6
        score = objective.score(vector)
        best_vector, best_score = vector, score
        history: list[dict[str, object]] = []
        invalid = 0
        accepted_moves = 0
        rejected_moves = 0
        for step in range(QUERY_BUDGET):
            try:
                label = _request(key, vector, score, best_score, history)
                index = mapping[label]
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
                    "step": step,
                    "label": label,
                    "candidate": "".join(map(str, candidate_vector)),
                    "candidate_score": candidate_score,
                    "accepted": accepted,
                    "incumbent": "".join(map(str, vector)),
                    "incumbent_score": score,
                })
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid += 1
        results.append({
            "episode": episode,
            "opaque_mapping": mapping,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best_vector)),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 31000 + episode),
            "accepted_moves": accepted_moves,
            "rejected_moves": rejected_moves,
            "invalid_queries": invalid,
            "api_calls": QUERY_BUDGET,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
            "trace": history,
        })
    return {
        "mode": "live_qwen_opaque_score_only_search",
        "model": MODEL,
        "query_budget": QUERY_BUDGET,
        "information_contract": "one chosen opaque action consequence per call; no neighbourhood table",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
