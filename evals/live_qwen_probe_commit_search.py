#!/usr/bin/env python3
"""Bounded Qwen probe/commit loop over opaque actions.

A probe reveals one candidate consequence without changing the incumbent. Qwen
then explicitly decides whether to commit or discard that candidate. The
runtime remains fail-closed: a commit cannot lower the incumbent score.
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


def _find_decision(value: object) -> str | None:
    if isinstance(value, str):
        lowered = value.lower()
        if "commit" in lowered:
            return "commit"
        if "discard" in lowered:
            return "discard"
    if isinstance(value, dict):
        for child in value.values():
            found = _find_decision(child)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_decision(child)
            if found is not None:
                return found
    return None


def _function_args(payload: dict[str, object]) -> dict[str, object]:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                parsed = json.loads(arguments)
                if isinstance(parsed, dict):
                    return parsed
    raise ValueError("provider returned no function call")


def _probe(
    key: str,
    vector: tuple[int, ...],
    score: int,
    best_score: int,
    history: list[dict[str, object]],
) -> str:
    observed = "\n".join(
        "round={round}; label={label}; candidate_score={candidate_score}; decision={decision}; "
        "committed={committed}; incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No probe history yet."
    prompt = (
        "You are exploring a hidden binary objective with a probe/commit protocol. "
        "Choose one opaque action_label to PROBE. The probe reveals its candidate "
        "consequence without changing the incumbent. You will then decide whether "
        "to commit or discard it. Labels are arbitrary; use the history and avoid "
        "repeating a label whose consequence was unproductive. Return one label.\n"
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
            "name": "probe_action",
            "description": "Probe one opaque action without committing its state change.",
            "parameters": {
                "type": "object",
                "properties": {"action_label": {"type": "string", "enum": list(LABELS)}},
                "required": ["action_label"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    payload = _post(key, body)
    try:
        value = _function_args(payload)
        label = value.get("action_label")
        if label in LABELS:
            return str(label)
    except (ValueError, json.JSONDecodeError):
        pass
    found = _find_label(payload.get("output", []), set(LABELS))
    if found is None:
        raise ValueError("provider returned no valid probe label")
    return found


def _decide(
    key: str,
    vector: tuple[int, ...],
    score: int,
    label: str,
    candidate: tuple[int, ...],
    candidate_score: int,
    best_score: int,
    history: list[dict[str, object]],
) -> str:
    prompt = (
        "You probed one opaque action. Decide whether to commit the probed "
        "candidate or discard it and preserve the incumbent. Commit only if the "
        "candidate is useful for the hidden objective; the runtime will reject "
        "any score decrease even if you choose commit. Return exactly commit or "
        "discard.\n"
        f"Incumbent_vector={''.join(map(str, vector))}; incumbent_score={score}\n"
        f"Probed_label={label}; candidate_vector={''.join(map(str, candidate))}; candidate_score={candidate_score}\n"
        f"Best_score={best_score}\n"
        f"Previous_rounds={len(history)}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 200,
        "tools": [{
            "type": "function",
            "name": "commit_or_discard",
            "description": "Decide whether to commit the probed candidate.",
            "parameters": {
                "type": "object",
                "properties": {"decision": {"type": "string", "enum": ["commit", "discard"]}},
                "required": ["decision"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    payload = _post(key, body)
    try:
        value = _function_args(payload)
        decision = value.get("decision")
        if decision in {"commit", "discard"}:
            return str(decision)
    except (ValueError, json.JSONDecodeError):
        pass
    found = _find_decision(payload.get("output", []))
    if found is None:
        raise ValueError("provider returned no commit decision")
    return found


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        oracle_vector, oracle_score = _oracle(objective)
        mapping = dict(zip(LABELS, random.Random(32000 + episode).sample(range(6), 6)))
        vector = (0,) * 6
        score = objective.score(vector)
        best_vector, best_score = vector, score
        history: list[dict[str, object]] = []
        invalid_probe = 0
        invalid_decision = 0
        committed = 0
        discarded = 0
        for round_index in range(QUERY_BUDGET):
            try:
                label = _probe(key, vector, score, best_score, history)
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid_probe += 1
                continue
            index = mapping[label]
            candidate_values = list(vector)
            candidate_values[index] = 1 - candidate_values[index]
            candidate = tuple(candidate_values)
            candidate_score = objective.score(candidate)
            try:
                decision = _decide(key, vector, score, label, candidate, candidate_score, best_score, history)
            except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
                invalid_decision += 1
                decision = "discard"
            accepted = decision == "commit" and candidate_score > score
            if accepted:
                vector, score = candidate, candidate_score
                committed += 1
                if score > best_score:
                    best_vector, best_score = vector, score
            else:
                discarded += 1
            history.append({
                "round": round_index,
                "label": label,
                "mapped_index": index,
                "candidate": "".join(map(str, candidate)),
                "candidate_score": candidate_score,
                "decision": decision,
                "committed": accepted,
                "incumbent": "".join(map(str, vector)),
                "incumbent_score": score,
            })
        results.append({
            "episode": episode,
            "opaque_mapping": mapping,
            "oracle_vector": "".join(map(str, oracle_vector)),
            "oracle_score": oracle_score,
            "model_best_score": best_score,
            "model_best_vector": "".join(map(str, best_vector)),
            "hillclimb_best_score": _hillclimb_baseline(objective),
            "random_best_score": _random_baseline(objective, 33000 + episode),
            "committed": committed,
            "discarded": discarded,
            "invalid_probe": invalid_probe,
            "invalid_decision": invalid_decision,
            "provider_calls": (QUERY_BUDGET - invalid_probe) * 2 + invalid_probe,
            "claim_accepted": best_score == oracle_score,
            "status": "completed" if history else "no_completed_round",
            "trace": history,
        })
    return {
        "mode": "live_qwen_probe_commit_search",
        "model": MODEL,
        "probe_round_budget": QUERY_BUDGET,
        "information_contract": "probe consequence without commit, then explicit commit/discard",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
