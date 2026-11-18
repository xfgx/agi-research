#!/usr/bin/env python3
"""Bounded Qwen test for two-step information-seeking plans."""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

MODEL = "stack:qwen3-5-397b-1"
ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MAX_TRANSPORT_RETRIES = 2


@dataclass(frozen=True)
class Probe:
    probe_id: str
    cost: float
    outcomes: tuple[int, ...]


@dataclass(frozen=True)
class Episode:
    prior: tuple[float, ...]
    probes: tuple[Probe, ...]


def _entropy(probabilities: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def _plan_utility(episode: Episode, plan: tuple[Probe, Probe]) -> float:
    if plan[0].probe_id == plan[1].probe_id:
        return float("-inf")
    prior_entropy = _entropy(list(episode.prior))
    posterior_entropy = 0.0
    observations: dict[tuple[int, int], float] = {}
    for probability, first, second in zip(
        episode.prior, plan[0].outcomes, plan[1].outcomes
    ):
        observations[(first, second)] = observations.get((first, second), 0.0) + probability
    for observation, mass in observations.items():
        posterior = [
            probability / mass
            if (first, second) == observation
            else 0.0
            for probability, first, second in zip(
                episode.prior, plan[0].outcomes, plan[1].outcomes
            )
        ]
        posterior_entropy += mass * _entropy(posterior)
    return (prior_entropy - posterior_entropy) / (plan[0].cost + plan[1].cost)


def _episodes() -> list[Episode]:
    return [
        Episode(
            prior=(0.12, 0.18, 0.25, 0.15, 0.20, 0.10),
            probes=(
                Probe("probe_alpha", 0.8, (0, 1, 1, 0, 0, 1)),
                Probe("probe_beta", 1.2, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.7, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.5, (0, 1, 0, 1, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.24, 0.11, 0.16, 0.19, 0.17, 0.13),
            probes=(
                Probe("probe_alpha", 1.4, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.65, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 0.95, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 1.1, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.08, 0.29, 0.13, 0.21, 0.17, 0.12),
            probes=(
                Probe("probe_alpha", 1.0, (0, 1, 0, 1, 0, 1)),
                Probe("probe_beta", 1.35, (1, 1, 0, 0, 1, 0)),
                Probe("probe_gamma", 0.75, (0, 0, 1, 1, 1, 0)),
                Probe("probe_delta", 0.9, (0, 1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.16, 0.21, 0.14, 0.18, 0.12, 0.19),
            probes=(
                Probe("probe_alpha", 0.6, (1, 0, 1, 0, 1, 0)),
                Probe("probe_beta", 1.6, (0, 1, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.85, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.25, (1, 1, 0, 0, 0, 1)),
            ),
        ),
    ]


def _oracle(episode: Episode) -> tuple[tuple[str, str], float]:
    plans = itertools.permutations(episode.probes, 2)
    best = max(plans, key=lambda plan: _plan_utility(episode, plan))
    return (best[0].probe_id, best[1].probe_id), _plan_utility(episode, best)


def _heuristic(episode: Episode) -> tuple[tuple[str, str], float]:
    # Rank by unweighted outcome partition per cost and take the top two.
    ranked = sorted(
        episode.probes,
        key=lambda probe: (len(set(probe.outcomes)) - 1) / probe.cost,
        reverse=True,
    )
    plan = (ranked[0], ranked[1])
    return (plan[0].probe_id, plan[1].probe_id), _plan_utility(episode, plan)


def _random_control(episode: Episode, index: int) -> tuple[tuple[str, str], float]:
    rng = random.Random(12000 + index)
    plan = tuple(rng.sample(list(episode.probes), 2))
    return (plan[0].probe_id, plan[1].probe_id), _plan_utility(episode, plan)


def _find(value: object, pattern: re.Pattern[str]) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.extend(pattern.findall(value))
    elif isinstance(value, dict):
        for child in value.values():
            found.extend(_find(child, pattern))
    elif isinstance(value, list):
        for child in value:
            found.extend(_find(child, pattern))
    return found


def _request(key: str, episode: Episode) -> tuple[tuple[str, str], float]:
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    prompt = (
        "Plan exactly two distinct interventions before observing outcomes. "
        "Choose the ordered pair maximizing expected joint information gain "
        "per total cost. Return only the two probe identifiers in order.\n"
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
        random_plan, random_utility = _random_control(episode, index)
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
            if plan[0] not in probes or plan[1] not in probes:
                utility = float("-inf")
            else:
                utility = _plan_utility(episode, (probes[plan[0]], probes[plan[1]]))
            row.update({
                "status": "completed",
                "proposal_plan": plan,
                "proposal_utility": round(utility, 6),
                "claim_accepted": utility == oracle_utility,
                "latency_ms": round(latency, 2),
            })
        results.append(row)
    return {
        "mode": "live_qwen_sequential_probe_planning",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))