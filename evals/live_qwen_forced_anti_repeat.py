#!/usr/bin/env python3
"""Forced refusal-path A/B for duplicate opaque actions."""
from __future__ import annotations

import itertools
import json
import os
import random
import urllib.error
import urllib.request

from evals.live_qwen_black_box_optimization import ENDPOINT, MODEL, _objectives
from evals.live_qwen_anti_repeat_stress import ALL_LABELS, ACTIVE_COUNT, CALL_BUDGET, _args, _find_label


def _post(key: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        value = json.loads(response.read())
    if not isinstance(value, dict):
        raise ValueError("provider returned non-object payload")
    return value


def _choose(key: str, variant: str, labels: tuple[str, ...], vector: tuple[int, ...], score: int, tried: set[str], history: list[dict[str, object]]) -> str:
    observed = "\n".join(f"step={r['step']}; label={r['label']}; outcome={r['outcome']}; score={r['candidate_score']}" for r in history) or "No history."
    contract = (
        "The runtime rejects any label already tried in this episode without evaluating it. Choose an untried label whenever possible."
        if variant == "controller" else
        "The runtime applies the chosen label and reports its consequence; repeats are allowed."
    )
    prompt = f"{contract}\nCurrent_vector={''.join(map(str,vector))}; current_score={score}; tried={','.join(sorted(tried)) or 'none'}; available={','.join(labels)}\nHistory:\n{observed}\nReturn only one action label."
    body = {"model":MODEL,"input":prompt,"store":False,"max_output_tokens":300,"tools":[{"type":"function","name":"choose_action","description":"Choose one opaque action label.","parameters":{"type":"object","properties":{"action_label":{"type":"string","enum":list(labels)}},"required":["action_label"],"additionalProperties":False},"strict":True}]}
    payload = _post(key, body)
    try:
        value = _args(payload)
        label = value.get("action_label")
        if label in labels:
            return str(label)
    except (ValueError, json.JSONDecodeError):
        pass
    found = _find_label(payload.get("output", []), set(labels))
    if not found:
        raise ValueError("provider returned no valid label")
    return found


def _restricted_oracle(objective, mapping: dict[str, int]) -> int:
    best = -10**9
    for bits in itertools.product((0, 1), repeat=len(mapping)):
        vector = [0] * 6
        for bit, label in zip(bits, mapping):
            vector[mapping[label]] = bit
        best = max(best, objective.score(tuple(vector)))
    return best


def _run(key: str, objective, mapping: dict[str, int], variant: str) -> dict[str, object]:
    labels = tuple(mapping)
    vector = (0,) * 6
    score = objective.score(vector)
    best_vector, best_score = vector, score
    tried: set[str] = set()
    history = []
    invalid = blocked = accepted = rejected = revisits = 0
    for step in range(CALL_BUDGET):
        try:
            label = _choose(key, variant, labels, vector, score, tried, history)
        except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            invalid += 1
            continue
        duplicate = label in tried
        tried.add(label)
        if variant == "controller" and duplicate:
            blocked += 1
            history.append({"step":step,"label":label,"outcome":"blocked_duplicate","candidate_score":None,"incumbent_score":score})
            continue
        if duplicate:
            revisits += 1
        index = mapping[label]
        candidate = list(vector)
        candidate[index] = 1 - candidate[index]
        candidate_vector = tuple(candidate)
        candidate_score = objective.score(candidate_vector)
        improved = candidate_score > score
        if improved:
            vector, score = candidate_vector, candidate_score
            accepted += 1
            if score > best_score:
                best_vector, best_score = vector, score
        else:
            rejected += 1
        history.append({"step":step,"label":label,"outcome":"executed","candidate_score":candidate_score,"improved":improved,"incumbent":"".join(map(str,vector)),"incumbent_score":score})
    return {"variant":variant,"mapping":mapping,"restricted_oracle_score":_restricted_oracle(objective,mapping),"model_best_score":best_score,"model_best_vector":"".join(map(str,best_vector)),"accepted_moves":accepted,"rejected_moves":rejected,"blocked_duplicates":blocked,"revisits":revisits,"invalid_calls":invalid,"api_calls":CALL_BUDGET,"trace":history}


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        mapping = dict(zip(ALL_LABELS[:ACTIVE_COUNT], random.Random(39000 + episode).sample(range(6), ACTIVE_COUNT)))
        for variant in ("baseline", "controller"):
            row = _run(key, objective, mapping, variant)
            row["episode"] = episode
            row["claim_accepted"] = row["model_best_score"] == row["restricted_oracle_score"]
            results.append(row)
    return {"mode":"live_qwen_forced_anti_repeat","model":MODEL,"active_label_count":ACTIVE_COUNT,"call_budget":CALL_BUDGET,"paired_design":"same objective and mapping; controller has no revisit option","results":results,"raw_responses_saved":False,"api_key_printed":False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
