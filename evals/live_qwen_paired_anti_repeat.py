#!/usr/bin/env python3
"""Paired A/B test of opaque score-only search with and without anti-repeat."""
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
        value = json.loads(response.read())
    if not isinstance(value, dict):
        raise ValueError("provider returned non-object payload")
    return value


def _args(payload: dict[str, object]) -> dict[str, object]:
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            raw = item.get("arguments")
            if isinstance(raw, str):
                value = json.loads(raw)
                if isinstance(value, dict):
                    return value
    raise ValueError("provider returned no function call")


def _find_label(value: object) -> str | None:
    if isinstance(value, str):
        match = re.search(r"op_[a-z]{3}", value)
        return match.group(0) if match and match.group(0) in LABELS else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_label(child)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_label(child)
            if found:
                return found
    return None


def _model_action(
    key: str,
    variant: str,
    vector: tuple[int, ...],
    score: int,
    best_score: int,
    tried: set[str],
    history: list[dict[str, object]],
) -> tuple[str, str]:
    observed = "\n".join(
        "step={step}; label={label}; mode={mode}; outcome={outcome}; candidate_score={candidate_score}; incumbent_score={incumbent_score}".format(**row)
        for row in history
    ) or "No actions have been tried."
    if variant == "baseline":
        instruction = (
            "Choose one opaque action_label. The runtime applies its hidden mutation "
            "and reports the consequence. Labels are arbitrary; use history. Return "
            "only one label."
        )
        tool = {
            "type": "function", "name": "choose_opaque_action",
            "description": "Choose one opaque action label.",
            "parameters": {
                "type": "object",
                "properties": {"action_label": {"type": "string", "enum": list(LABELS)}},
                "required": ["action_label"], "additionalProperties": False,
            }, "strict": True,
        }
    else:
        instruction = (
            "Choose one action_label and mode. Use mode=explore for a label not tried. "
            "The runtime blocks duplicate explore requests without querying the objective. "
            "Use mode=revisit only deliberately. Return both fields."
        )
        tool = {
            "type": "function", "name": "choose_opaque_action",
            "description": "Choose an opaque label and exploration mode.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action_label": {"type": "string", "enum": list(LABELS)},
                    "mode": {"type": "string", "enum": ["explore", "revisit"]},
                },
                "required": ["action_label", "mode"], "additionalProperties": False,
            }, "strict": True,
        }
    prompt = (
        f"{instruction}\nCurrent_vector={''.join(map(str, vector))}; current_score={score}; best_score={best_score}\n"
        f"Available_labels={', '.join(LABELS)}\nPreviously_tried={', '.join(sorted(tried)) or 'none'}\n"
        f"History:\n{observed}"
    )
    payload = _post(key, {
        "model": MODEL, "input": prompt, "store": False, "max_output_tokens": 400,
        "tools": [tool],
    })
    try:
        value = _args(payload)
        label = value.get("action_label")
        mode = value.get("mode", "explore")
        if label in LABELS and mode in {"explore", "revisit"}:
            return str(label), str(mode)
    except (ValueError, json.JSONDecodeError):
        pass
    label = _find_label(payload.get("output", []))
    if label is None:
        raise ValueError("provider returned no valid label")
    return label, "revisit" if variant == "controller" and "revisit" in json.dumps(payload).lower() else "explore"


def _run_episode(key: str, objective, mapping: dict[str, int], variant: str) -> dict[str, object]:
    oracle_vector, oracle_score = _oracle(objective)
    vector = (0,) * 6
    score = objective.score(vector)
    best_vector, best_score = vector, score
    tried: set[str] = set()
    history: list[dict[str, object]] = []
    invalid = blocked = accepted = rejected = revisits = 0
    for step in range(QUERY_BUDGET):
        try:
            label, mode = _model_action(key, variant, vector, score, best_score, tried, history)
        except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            invalid += 1
            continue
        duplicate = label in tried
        tried.add(label)
        if variant == "controller" and duplicate and mode == "explore":
            blocked += 1
            history.append({"step": step, "label": label, "mode": mode, "outcome": "blocked_duplicate", "candidate_score": None, "incumbent_score": score})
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
        history.append({"step": step, "label": label, "mode": mode, "outcome": "executed", "candidate_score": candidate_score, "improved": improved, "incumbent": "".join(map(str, vector)), "incumbent_score": score})
    return {
        "variant": variant,
        "mapping": mapping,
        "oracle_vector": "".join(map(str, oracle_vector)), "oracle_score": oracle_score,
        "model_best_score": best_score, "model_best_vector": "".join(map(str, best_vector)),
        "hillclimb_best_score": _hillclimb_baseline(objective),
        "random_best_score": _random_baseline(objective, 36000 + (0 if variant == "baseline" else 100) + len(history)),
        "accepted_moves": accepted, "rejected_moves": rejected, "blocked_duplicates": blocked,
        "deliberate_revisits": revisits, "invalid_queries": invalid, "api_calls": QUERY_BUDGET,
        "claim_accepted": best_score == oracle_score, "status": "completed" if history else "invalid_model_response", "trace": history,
    }


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        mapping = dict(zip(LABELS, random.Random(37000 + episode).sample(range(6), 6)))
        for variant in ("baseline", "controller"):
            row = _run_episode(key, objective, mapping, variant)
            row["episode"] = episode
            results.append(row)
    return {
        "mode": "live_qwen_paired_anti_repeat",
        "model": MODEL,
        "query_budget_per_variant_episode": QUERY_BUDGET,
        "paired_design": "same objective and opaque mapping; independent live calls",
        "results": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "raw_responses_saved": False, "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
