#!/usr/bin/env python3
"""Bounded Qwen few-shot transfer test for sequential probe planning."""
from __future__ import annotations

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
    _heuristic,
    _plan_utility,
    _random_control,
    _oracle,
)

MAX_TRANSPORT_RETRIES = 2


def _holdout() -> list[Episode]:
    return [
        Episode(
            prior=(0.21, 0.10, 0.24, 0.17, 0.16, 0.12),
            probes=(
                Probe("probe_alpha", 0.85, (0, 1, 1, 0, 1, 0)),
                Probe("probe_beta", 1.25, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.70, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.10, (0, 1, 0, 1, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.13, 0.29, 0.09, 0.18, 0.14, 0.17),
            probes=(
                Probe("probe_alpha", 1.45, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.72, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 1.05, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 0.92, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.26, 0.15, 0.19, 0.08, 0.20, 0.12),
            probes=(
                Probe("probe_alpha", 0.65, (0, 1, 0, 1, 0, 1)),
                Probe("probe_beta", 1.30, (1, 1, 0, 0, 1, 0)),
                Probe("probe_gamma", 0.90, (0, 0, 1, 1, 1, 0)),
                Probe("probe_delta", 1.55, (0, 1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.17, 0.20, 0.11, 0.23, 0.16, 0.13),
            probes=(
                Probe("probe_alpha", 1.15, (1, 0, 1, 0, 1, 0)),
                Probe("probe_beta", 0.78, (0, 0, 0, 1, 1, 1)),
                Probe("probe_gamma", 1.00, (0, 1, 1, 1, 0, 0)),
                Probe("probe_delta", 0.60, (1, 1, 0, 0, 0, 1)),
            ),
        ),
    ]


def _format_episode(episode: Episode) -> str:
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    return f"Prior: {prior}\n{table}"


def _request(key: str, demonstration: list[Episode], episode: Episode):
    examples = []
    for index, demo in enumerate(demonstration, start=1):
        plan, utility = _oracle(demo)
        examples.append(
            f"DEMO {index}:\n{_format_episode(demo)}\n"
            f"optimal_plan={plan}; exact_utility={utility:.6f}"
        )
    prompt = (
        "Infer the general rule from the demonstrations. For the test episode, "
        "select two distinct probes before observing outcomes. Maximize joint "
        "expected information gain per total cost. Return only two probe "
        "identifiers in order.\n\n"
        + "\n\n".join(examples)
        + "\n\nTEST:\n"
        + _format_episode(episode)
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 900,
        "tools": [{
            "type": "function",
            "name": "submit_probe_plan",
            "description": "Submit two distinct intervention identifiers.",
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
    text = json.dumps(payload.get("output", []))
    found = re.findall(r"\bprobe_(?:alpha|beta|gamma|delta)\b", text)
    if len(found) >= 2:
        return (found[0], found[1]), (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no two-probe plan")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    # Use two previously generated episodes as demonstrations, and keep the
    # four test episodes entirely separate from them.
    demonstrations = [
        Episode(
            prior=(0.20, 0.20, 0.20, 0.15, 0.15, 0.10),
            probes=(
                Probe("probe_alpha", 0.8, (0, 1, 1, 0, 0, 1)),
                Probe("probe_beta", 1.1, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.7, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.4, (0, 1, 0, 1, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.25, 0.10, 0.15, 0.20, 0.18, 0.12),
            probes=(
                Probe("probe_alpha", 1.3, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.7, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 1.0, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 1.2, (1, 1, 0, 0, 1, 0)),
            ),
        ),
    ]
    results = []
    for index, episode in enumerate(_holdout(), start=1):
        oracle_plan, oracle_utility = _oracle(episode)
        heuristic_plan, heuristic_utility = _heuristic(episode)
        random_plan, random_utility = _random_control(episode, index + 300)
        proposal = None
        last_error: Exception | None = None
        calls = 0
        for retry in range(MAX_TRANSPORT_RETRIES):
            calls += 1
            try:
                proposal = _request(key, demonstrations, episode)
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
        "mode": "live_qwen_probe_strategy_transfer",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))