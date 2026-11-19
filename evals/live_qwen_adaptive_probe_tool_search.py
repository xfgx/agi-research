#!/usr/bin/env python3
"""Bounded Qwen search with a score-only probe-pair tool."""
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
QUERIES_PER_EPISODE = 4


def _episodes() -> list[Episode]:
    return [
        Episode(
            prior=(0.20, 0.13, 0.22, 0.16, 0.18, 0.11),
            probes=(
                Probe("probe_alpha", 0.79, (0, 1, 1, 0, 1, 0)),
                Probe("probe_beta", 1.22, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.68, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.31, (0, 1, 0, 1, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.23, 0.12, 0.18, 0.20, 0.11, 0.16),
            probes=(
                Probe("probe_alpha", 1.34, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.73, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 1.02, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 0.88, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.09, 0.31, 0.10, 0.21, 0.16, 0.13),
            probes=(
                Probe("probe_alpha", 0.63, (0, 1, 0, 1, 0, 1)),
                Probe("probe_beta", 1.26, (1, 1, 0, 0, 1, 0)),
                Probe("probe_gamma", 0.89, (0, 0, 1, 1, 1, 0)),
                Probe("probe_delta", 1.49, (0, 1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.16, 0.19, 0.15, 0.22, 0.12, 0.16),
            probes=(
                Probe("probe_alpha", 1.12, (1, 0, 1, 0, 1, 0)),
                Probe("probe_beta", 0.76, (0, 0, 0, 1, 1, 1)),
                Probe("probe_gamma", 0.97, (0, 1, 1, 1, 0, 0)),
                Probe("probe_delta", 0.61, (1, 1, 0, 0, 0, 1)),
            ),
        ),
    ]


def _find(value: object) -> list[str]:
    if isinstance(value, str):
        return re.findall(r"\bprobe_(?:alpha|beta|gamma|delta)\b", value)
    if isinstance(value, dict):
        out: list[str] = []
        for child in value.values():
            out.extend(_find(child))
        return out
    if isinstance(value, list):
        out = []
        for child in value:
            out.extend(_find(child))
        return out
    return []


def _request(
    key: str,
    episode: Episode,
    history: list[tuple[tuple[str, str], float]],
    remaining: int,
) -> tuple[str, str]:
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    observations = "\n".join(
        f"queried {pair[0]},{pair[1]} -> verified utility={score:.6f}"
        for pair, score in history
    ) or "No pair has been queried yet."
    prompt = (
        "You are searching for the best two-distinct-probe plan. You have a "
        "score-only calculator: each previous query returns the exact utility "
        "for that pair, but never reveals unqueried scores or the optimum. "
        f"Choose one new pair to query; {remaining} query opportunities remain. "
        "Return only two probe identifiers in order.\n"
        f"Prior: {prior}\nProbe descriptions:\n{table}\n"
        f"Calculator history:\n{observations}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 600,
        "tools": [{
            "type": "function",
            "name": "query_probe_pair",
            "description": "Request the exact utility of one ordered pair.",
            "parameters": {
                "type": "object",
                "properties": {
                    "first_probe": {"type": "string"},
                    "second_probe": {"type": "string"},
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
                        return first, second
    found = _find(payload.get("output", []))
    if len(found) >= 2:
        return found[0], found[1]
    raise ValueError("provider returned no pair")


def _bounded_request(key: str, episode: Episode, history, remaining):
    last_error: Exception | None = None
    for retry in range(MAX_TRANSPORT_RETRIES):
        try:
            return _request(key, episode, history, remaining), None, retry + 1
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                break
        except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
        if retry + 1 < MAX_TRANSPORT_RETRIES:
            time.sleep(2**retry)
    return None, last_error, MAX_TRANSPORT_RETRIES


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, episode in enumerate(_episodes(), start=1):
        oracle_plan, oracle_utility = _oracle(episode)
        probes = {probe.probe_id: probe for probe in episode.probes}
        history: list[tuple[tuple[str, str], float]] = []
        calls = 0
        errors = 0
        best_plan: tuple[str, str] | None = None
        best_score = float("-inf")
        for query_index in range(QUERIES_PER_EPISODE):
            proposal, error, used_calls = _bounded_request(
                key, episode, history, QUERIES_PER_EPISODE - query_index
            )
            calls += used_calls
            if proposal is None:
                errors += 1
                continue
            first, second = proposal
            if first not in probes or second not in probes or first == second:
                errors += 1
                continue
            score = _plan_utility(episode, (probes[first], probes[second]))
            history.append(((first, second), score))
            if score > best_score:
                best_plan, best_score = (first, second), score
        results.append({
            "episode": index,
            "oracle_plan": oracle_plan,
            "oracle_utility": round(oracle_utility, 6),
            "best_model_plan": best_plan,
            "best_model_utility": round(best_score, 6),
            "unique_queries": len(history),
            "invalid_queries": errors,
            "api_calls": calls,
            "claim_accepted": best_score == oracle_utility,
            "status": "completed" if history else "invalid_model_response",
        })
    return {
        "mode": "live_qwen_adaptive_probe_tool_search",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))