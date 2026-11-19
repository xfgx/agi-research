#!/usr/bin/env python3
"""Bounded anti-repeat controller ablation for opaque Qwen search.

Qwen chooses an opaque label plus an explicit mode: explore or revisit. The
runtime blocks duplicate labels in explore mode without querying the objective;
a deliberate revisit is allowed. Any executed mutation remains incumbent-safe.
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


def _post(key: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, dict):
        raise ValueError("provider returned non-object payload")
    return payload


def _args(payload: dict[str, object]) -> dict[str, object]:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            raw = item.get("arguments")
            if isinstance(raw, str):
                value = json.loads(raw)
                if isinstance(value, dict):
                    return value
    raise ValueError("provider returned no function call")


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
    tried: set[str],
    history: list[dict[str, object]],
) -> tuple[str, str]:
    observed = "\n".join(
        "step={step}; label={label}; mode={mode}; outcome={outcome}; candidate_score={candidate_score}; "
        "incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No actions have been tried."
    prompt = (
        "You control opaque local search. Choose one action_label and mode. "
        "Use mode=explore for a label not previously tried. The runtime blocks "
        "duplicate explore requests without querying the objective. Use mode=revisit "
        "only when you deliberately need to try a prior label again. Candidate "
        "mutations are committed only if they improve the incumbent. Return one "
        "label and exactly one mode.\n"
        f"Current_vector={''.join(map(str, vector))}; current_score={score}; best_score={best_score}\n"
        f"Available_labels={', '.join(LABELS)}\n"
        f"Previously_tried={', '.join(sorted(tried)) or 'none'}\nHistory:\n{observed}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 400,
        "tools": [{
            "type": "function",
            "name": "choose_opaque_action",
            "description": "Choose an opaque label and whether this is exploration or deliberate revisit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action_label": {"type": "string", "enum": list(LABELS)},
                    "mode": {"type": "string", "enum": ["explore", "revisit"]},
                },
                "required": ["action_label", "mode"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    payload = _post(key, body)
    try:
        value = _args(payload)
        label, mode = value.get("action_label"), value.get("mode")
        if label in LABELS and mode in {"explore", "revisit"}:
            return str(label), str(mode)
    except (ValueError, json.JSONDecodeError):
        pass
    label = _find_label(payload.get("output", []), set(LABELS))
    if label is None:
        raise ValueError("provider returned no valid opaque label")
    text = json.dumps(payload.get("output", []), ensure_ascii=False).lower()
    return label, "revisit" if "revisit" in text else "explore"


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        oracle_vector, oracle_score = _oracle(objective)
        mapping = dict(zip(LABELS, random.Random(34000 + episode).sample(range(6), 6)))
        vector = (0,) * 6
        score = objective.score(vector)
        best_vector, best_score = vector, score
        tried: set[str] = set()
        history: list[dict[str, object]] = []
        invalid = 0
        blocked = 0
        accepted = 0
        rejected = 0
        revisits = 0
        for step in range(QUERY_BUDGET):
            try:
                label, mode = _request(key, vector, score, best_score, tried, history)
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid += 1
                continue
            duplicate = label in tried
            tried.add(label)
            if duplicate and mode == "explore":
                blocked += 1
                history.append({
                    "step": step, "label": label, "mode": mode, "outcome": "blocked_duplicate",
                    "candidate_score": None, "incumbent_score": score,
                })
                continue
            if duplicate:
                revisits += 1
            index = mapping[label]
            candidate_values = list(vector)
            candidate_values[index] = 1 - candidate_values[index]
            candidate = tuple(candidate_values)
            candidate_score = objective.score(candidate)
            improved = candidate_score > score
            if improved:
                vector, score = candidate, candidate_score
                accepted += 1
                if score > best_score:
                    best_vector, best_score = vector, score
            else:
                rejected += 1
            history.append({
                "step": step, "label": label, "mode": mode, "outcome": "executed",
                "candidate_score": candidate_score, "improved": improved,
                "incumbent": "".join(map(str, vector)), "incumbent_score": score,
            })
        results.append({
            "episode": episode,
            "opaque_mapping": mapping,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best_vector)),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 35000 + episode),
            "accepted_moves": accepted,
            "rejected_moves": rejected,
            "blocked_duplicates": blocked,
            "deliberate_revisits": revisits,
            "invalid_queries": invalid,
            "api_calls": QUERY_BUDGET,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "invalid_model_response",
            "trace": history,
        })
    return {
        "mode": "live_qwen_anti_repeat_search",
        "model": MODEL,
        "query_budget": QUERY_BUDGET,
        "controller": "block_duplicate_explore_requests_but_allow_explicit_revisit",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
