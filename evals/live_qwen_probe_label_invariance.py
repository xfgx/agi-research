#!/usr/bin/env python3
"""Bounded Qwen test for probe-label/order invariance."""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request

from evals.live_qwen_sequential_probe_planning import (
    ENDPOINT,
    MODEL,
    Episode,
    Probe,
    _heuristic,
    _plan_utility,
    _random_control,
    _oracle,
)

MAX_TRANSPORT_RETRIES = 2


def _episodes() -> list[Episode]:
    # The underlying outcome/cost structures are new; probe labels and
    # presentation order are independently permuted per episode.
    raw = [
        (
            (0.19, 0.14, 0.23, 0.16, 0.18, 0.10),
            [
                (0.75, (0, 1, 1, 0, 1, 0)),
                (1.20, (1, 0, 1, 1, 0, 0)),
                (0.65, (0, 0, 0, 1, 1, 1)),
                (1.45, (0, 1, 0, 1, 0, 1)),
            ],
            7101,
        ),
        (
            (0.27, 0.09, 0.17, 0.20, 0.12, 0.15),
            [
                (1.35, (1, 0, 0, 1, 0, 1)),
                (0.70, (0, 1, 1, 0, 1, 0)),
                (1.05, (0, 0, 1, 1, 0, 1)),
                (0.90, (1, 1, 0, 0, 1, 0)),
            ],
            7102,
        ),
        (
            (0.10, 0.30, 0.12, 0.18, 0.16, 0.14),
            [
                (1.05, (0, 1, 0, 1, 0, 1)),
                (1.30, (1, 1, 0, 0, 1, 0)),
                (0.80, (0, 0, 1, 1, 1, 0)),
                (0.60, (0, 1, 1, 0, 0, 1)),
            ],
            7103,
        ),
        (
            (0.15, 0.21, 0.16, 0.19, 0.11, 0.18),
            [
                (0.85, (1, 0, 1, 0, 1, 0)),
                (1.55, (0, 0, 0, 1, 1, 1)),
                (0.95, (0, 1, 1, 1, 0, 0)),
                (0.65, (1, 1, 0, 0, 0, 1)),
            ],
            7104,
        ),
    ]
    labels = ["probe_alpha", "probe_beta", "probe_gamma", "probe_delta"]
    episodes = []
    for prior, values, seed in raw:
        rng = random.Random(seed)
        shuffled_labels = labels[:]
        rng.shuffle(shuffled_labels)
        shuffled_values = values[:]
        rng.shuffle(shuffled_values)
        probes = tuple(
            Probe(label, cost, outcomes)
            for label, (cost, outcomes) in zip(shuffled_labels, shuffled_values)
        )
        episodes.append(Episode(prior, probes))
    return episodes


def _find(value: object, pattern: re.Pattern[str]) -> list[str]:
    if isinstance(value, str):
        return pattern.findall(value)
    if isinstance(value, dict):
        result: list[str] = []
        for child in value.values():
            result.extend(_find(child, pattern))
        return result
    if isinstance(value, list):
        result = []
        for child in value:
            result.extend(_find(child, pattern))
        return result
    return []


def _request(key: str, episode: Episode) -> tuple[tuple[str, str], float]:
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    prompt = (
        "Choose exactly two distinct probes before observing outcomes. "
        "Maximize joint expected information gain per total cost. Probe names "
        "are arbitrary labels; do not use their spelling or position as a "
        "shortcut. Return only the two identifiers in order.\n"
        f"Prior: {prior}\n{table}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 800,
        "tools": [{
            "type": "function",
            "name": "submit_probe_plan",
            "description": "Submit two distinct probe identifiers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "first_probe": {
                        "type": "string",
                        "enum": ["probe_alpha", "probe_beta", "probe_gamma", "probe_delta"],
                    },
                    "second_probe": {
                        "type": "string",
                        "enum": ["probe_alpha", "probe_beta", "probe_gamma", "probe_delta"],
                    },
                },
                "required": ["first_probe", "second_probe"],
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
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if isinstance(item, dict) and item.get("type") == "function_call":
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                value = json.loads(arguments)
                if isinstance(value, dict):
                    first = value.get("first_probe")
                    second = value.get("second_probe")
                    if isinstance(first, str) and isinstance(second, str):
                        return (first, second), (time.perf_counter() - started) * 1000
    found = _find(
        payload.get("output", []),
        re.compile(r"\bprobe_(?:alpha|beta|gamma|delta)\b"),
    )
    if len(found) >= 2:
        return (found[0], found[1]), (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no two-probe plan")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, episode in enumerate(_episodes(), start=1):
        oracle_plan, oracle_utility = _oracle(episode)
        heuristic_plan, heuristic_utility = _heuristic(episode)
        random_plan, random_utility = _random_control(episode, index + 500)
        proposal = None
        last_error: Exception | None = None
        calls = 0
        for retry in range(MAX_TRANSPORT_RETRIES):
            calls += 1
            try:
                proposal = _request(key, episode)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            if retry + 1 < MAX_TRANSPORT_RETRIES:
                time.sleep(2**retry)
        row: dict[str, object] = {
            "episode": index,
            "presented_order": [probe.probe_id for probe in episode.probes],
            "oracle_plan": oracle_plan,
            "oracle_utility": round(oracle_utility, 6),
            "heuristic_plan": heuristic_plan,
            "heuristic_utility": round(heuristic_utility, 6),
            "random_plan": random_plan,
            "random_utility": round(random_utility, 6),
            "api_calls": calls,
        }
        if proposal is None:
            row.update({
                "status": "invalid_model_response",
                "claim_accepted": False,
                "error_type": type(last_error).__name__ if last_error else None,
            })
        else:
            plan, latency = proposal
            probes = {probe.probe_id: probe for probe in episode.probes}
            utility = (
                _plan_utility(episode, (probes[plan[0]], probes[plan[1]]))
                if plan[0] in probes and plan[1] in probes
                else float("-inf")
            )
            row.update({
                "status": "completed",
                "proposal_plan": plan,
                "proposal_utility": round(utility, 6),
                "claim_accepted": utility == oracle_utility,
                "latency_ms": round(latency, 2),
            })
        results.append(row)
    return {
        "mode": "live_qwen_probe_label_invariance",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))