#!/usr/bin/env python3
"""Bounded calculator-assisted ablation for sequential probe planning."""
from __future__ import annotations

import itertools
import json
import os
import re
import time
import urllib.error
import urllib.request

from evals.live_qwen_sequential_probe_planning import (
    ENDPOINT,
    MODEL,
    Episode,
    Probe,
    _plan_utility,
    _oracle,
)

MAX_TRANSPORT_RETRIES = 2


def _episodes() -> list[Episode]:
    return [
        Episode(
            prior=(0.18, 0.12, 0.23, 0.17, 0.20, 0.10),
            probes=(
                Probe("probe_alpha", 0.82, (0, 1, 1, 0, 1, 0)),
                Probe("probe_beta", 1.18, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.69, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.37, (0, 1, 0, 1, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.25, 0.09, 0.16, 0.21, 0.13, 0.16),
            probes=(
                Probe("probe_alpha", 1.31, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.71, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 1.03, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 0.93, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.11, 0.28, 0.12, 0.22, 0.15, 0.12),
            probes=(
                Probe("probe_alpha", 0.64, (0, 1, 0, 1, 0, 1)),
                Probe("probe_beta", 1.29, (1, 1, 0, 0, 1, 0)),
                Probe("probe_gamma", 0.91, (0, 0, 1, 1, 1, 0)),
                Probe("probe_delta", 1.52, (0, 1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.15, 0.20, 0.14, 0.22, 0.12, 0.17),
            probes=(
                Probe("probe_alpha", 1.14, (1, 0, 1, 0, 1, 0)),
                Probe("probe_beta", 0.77, (0, 0, 0, 1, 1, 1)),
                Probe("probe_gamma", 0.98, (0, 1, 1, 1, 0, 0)),
                Probe("probe_delta", 0.62, (1, 1, 0, 0, 0, 1)),
            ),
        ),
    ]


def _find(value: object) -> list[str]:
    if isinstance(value, str):
        return re.findall(r"\bprobe_(?:alpha|beta|gamma|delta)\b", value)
    if isinstance(value, dict):
        result: list[str] = []
        for child in value.values():
            result.extend(_find(child))
        return result
    if isinstance(value, list):
        result = []
        for child in value:
            result.extend(_find(child))
        return result
    return []


def _request(key: str, episode: Episode, scores: list[tuple[str, str, float]]):
    score_text = "\n".join(
        f"{first},{second}: utility={utility:.6f}"
        for first, second, utility in scores
    )
    prompt = (
        "A verified calculator evaluated every ordered pair of distinct probes. "
        "Select the pair with maximum utility. Return only two probe identifiers "
        "in order; do not recompute or invent scores.\n\n" + score_text
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 600,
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
                    first, second = value.get("first_probe"), value.get("second_probe")
                    if isinstance(first, str) and isinstance(second, str):
                        return (first, second), (time.perf_counter() - started) * 1000
    found = _find(payload.get("output", []))
    if len(found) >= 2:
        return (found[0], found[1]), (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no pair")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, episode in enumerate(_episodes(), start=1):
        pairs = [
            (first.probe_id, second.probe_id, _plan_utility(episode, (first, second)))
            for first, second in itertools.permutations(episode.probes, 2)
        ]
        oracle_plan, oracle_utility = _oracle(episode)
        proposal = None
        last_error: Exception | None = None
        calls = 0
        for retry in range(MAX_TRANSPORT_RETRIES):
            calls += 1
            try:
                proposal = _request(key, episode, pairs)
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
            "oracle_plan": oracle_plan,
            "oracle_utility": round(oracle_utility, 6),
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
            by_id = {probe.probe_id: probe for probe in episode.probes}
            utility = (
                _plan_utility(episode, (by_id[plan[0]], by_id[plan[1]]))
                if plan[0] in by_id and plan[1] in by_id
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
        "mode": "live_qwen_probe_calculator_ablation",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))