#!/usr/bin/env python3
"""Stress anti-repeat by forcing a small action vocabulary.

Only two opaque labels are available for six calls, so after both labels have
been explored any further request must be a revisit or be blocked. This measures
controller activation separately from unrestricted search quality.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import re
import urllib.error
import urllib.request

from evals.live_qwen_black_box_optimization import ENDPOINT, MODEL, _objectives, _oracle

ALL_LABELS = ("op_rav", "op_tul", "op_mek", "op_siv", "op_nor", "op_zed")
ACTIVE_COUNT = 2
CALL_BUDGET = 6


def _post(key: str, body: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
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


def _find_label(value: object, labels: set[str]) -> str | None:
    if isinstance(value, str):
        for label in labels:
            if label in value:
                return label
        match = re.search(r"op_[a-z]{3}", value)
        return match.group(0) if match and match.group(0) in labels else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find_label(child, labels)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find_label(child, labels)
            if found:
                return found
    return None


def _choose(key: str, variant: str, labels: tuple[str, ...], vector: tuple[int, ...], score: int, tried: set[str], history: list[dict[str, object]]) -> tuple[str, str]:
    observed = "\n".join(f"step={r['step']}; label={r['label']}; mode={r['mode']}; outcome={r['outcome']}; score={r['candidate_score']}" for r in history) or "No history."
    if variant == "baseline":
        prompt = ("Choose one opaque action label from the available labels. The runtime applies its hidden bit mutation and keeps only strict score improvements. Labels are arbitrary. Return only the label.\n")
        tool = {"type":"function","name":"choose_action","description":"Choose one opaque action label.","parameters":{"type":"object","properties":{"action_label":{"type":"string","enum":list(labels)}},"required":["action_label"],"additionalProperties":False},"strict":True}
    else:
        prompt = ("Choose one opaque action label and mode. Use explore for a label not tried. The runtime blocks duplicate explore requests; use revisit only when deliberately repeating a label. Return both fields.\n")
        tool = {"type":"function","name":"choose_action","description":"Choose an opaque label and mode.","parameters":{"type":"object","properties":{"action_label":{"type":"string","enum":list(labels)},"mode":{"type":"string","enum":["explore","revisit"]}},"required":["action_label","mode"],"additionalProperties":False},"strict":True}
    prompt += f"Current_vector={''.join(map(str,vector))}; current_score={score}; tried={','.join(sorted(tried)) or 'none'}; available={','.join(labels)}\nHistory:\n{observed}"
    payload = _post(key, {"model":MODEL,"input":prompt,"store":False,"max_output_tokens":300,"tools":[tool]})
    try:
        value = _args(payload)
        label, mode = value.get("action_label"), value.get("mode", "explore")
        if label in labels and mode in {"explore","revisit"}:
            return str(label), str(mode)
    except (ValueError, json.JSONDecodeError):
        pass
    label = _find_label(payload.get("output", []), set(labels))
    if label is None:
        raise ValueError("provider returned no valid label")
    return label, "revisit" if variant == "controller" and "revisit" in json.dumps(payload).lower() else "explore"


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
    restricted_oracle = _restricted_oracle(objective, mapping)
    vector = (0,) * 6
    score = objective.score(vector)
    best_vector, best_score = vector, score
    tried: set[str] = set()
    history: list[dict[str, object]] = []
    blocked = revisits = invalid = accepted = rejected = 0
    for step in range(CALL_BUDGET):
        try:
            label, mode = _choose(key, variant, labels, vector, score, tried, history)
        except (urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            invalid += 1
            continue
        duplicate = label in tried
        tried.add(label)
        if variant == "controller" and duplicate and mode == "explore":
            blocked += 1
            history.append({"step":step,"label":label,"mode":mode,"outcome":"blocked_duplicate","candidate_score":None,"incumbent_score":score})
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
        history.append({"step":step,"label":label,"mode":mode,"outcome":"executed","candidate_score":candidate_score,"improved":improved,"incumbent":"".join(map(str,vector)),"incumbent_score":score})
    return {"variant":variant,"mapping":mapping,"restricted_oracle_score":restricted_oracle,"model_best_score":best_score,"model_best_vector":"".join(map(str,best_vector)),"accepted_moves":accepted,"rejected_moves":rejected,"blocked_duplicates":blocked,"revisits":revisits,"invalid_calls":invalid,"api_calls":CALL_BUDGET,"claim_accepted":best_score==restricted_oracle,"trace":history}


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for episode, objective in enumerate(_objectives(), start=1):
        indices = random.Random(38000 + episode).sample(range(6), ACTIVE_COUNT)
        mapping = dict(zip(ALL_LABELS[:ACTIVE_COUNT], indices))
        for variant in ("baseline", "controller"):
            row = _run(key, objective, mapping, variant)
            row["episode"] = episode
            results.append(row)
    return {"mode":"live_qwen_anti_repeat_stress","model":MODEL,"active_label_count":ACTIVE_COUNT,"call_budget":CALL_BUDGET,"paired_design":"same objective and two-label mapping","results":results,"raw_responses_saved":False,"api_key_printed":False}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
