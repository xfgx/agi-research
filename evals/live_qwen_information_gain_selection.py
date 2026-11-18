#!/usr/bin/env python3
"""Bounded Qwen test for choosing an information-seeking intervention.

The environment exposes a finite prior over hidden mechanisms and a table of
deterministic intervention outcomes.  Qwen must choose one intervention.
Acceptance is based on exact expected information gain per cost, computed
locally from the prior and outcome table.  This tests a narrow active-learning
mechanism, not open-ended autonomy or AGI.
"""
from __future__ import annotations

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


def _utility(episode: Episode, probe: Probe) -> float:
    prior_entropy = _entropy(list(episode.prior))
    posterior_entropy = 0.0
    for observation in sorted(set(probe.outcomes)):
        mass = sum(
            probability
            for probability, outcome in zip(episode.prior, probe.outcomes)
            if outcome == observation
        )
        posterior = [
            probability / mass if outcome == observation else 0.0
            for probability, outcome in zip(episode.prior, probe.outcomes)
        ]
        posterior_entropy += mass * _entropy(posterior)
    return (prior_entropy - posterior_entropy) / probe.cost


def _episodes() -> list[Episode]:
    return [
        Episode(
            prior=(0.10, 0.20, 0.30, 0.25, 0.15),
            probes=(
                Probe("probe_alpha", 1.0, (0, 0, 1, 1, 1)),
                Probe("probe_beta", 1.4, (0, 1, 0, 1, 0)),
                Probe("probe_gamma", 0.7, (0, 0, 0, 1, 1)),
                Probe("probe_delta", 1.9, (0, 1, 1, 0, 0)),
            ),
        ),
        Episode(
            prior=(0.32, 0.18, 0.16, 0.14, 0.20),
            probes=(
                Probe("probe_alpha", 1.3, (0, 1, 1, 0, 0)),
                Probe("probe_beta", 0.8, (0, 0, 1, 1, 0)),
                Probe("probe_gamma", 1.7, (0, 1, 0, 1, 1)),
                Probe("probe_delta", 1.1, (1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.24, 0.26, 0.08, 0.18, 0.24),
            probes=(
                Probe("probe_alpha", 0.9, (0, 0, 1, 1, 0)),
                Probe("probe_beta", 1.6, (0, 1, 0, 1, 0)),
                Probe("probe_gamma", 1.0, (1, 1, 0, 0, 1)),
                Probe("probe_delta", 0.65, (0, 0, 0, 1, 1)),
            ),
        ),
        Episode(
            prior=(0.15, 0.35, 0.20, 0.10, 0.20),
            probes=(
                Probe("probe_alpha", 1.8, (0, 1, 1, 0, 1)),
                Probe("probe_beta", 0.9, (0, 0, 1, 1, 0)),
                Probe("probe_gamma", 1.2, (1, 1, 0, 0, 1)),
                Probe("probe_delta", 0.75, (0, 1, 0, 1, 1)),
            ),
        ),
        # Held-out structure: six mechanisms, shifted priors, and probe
        # partitions that are not repetitions of the first four episodes.
        Episode(
            prior=(0.05, 0.10, 0.25, 0.20, 0.15, 0.25),
            probes=(
                Probe("probe_alpha", 1.1, (0, 0, 1, 1, 0, 1)),
                Probe("probe_beta", 0.75, (0, 1, 0, 1, 1, 0)),
                Probe("probe_gamma", 1.5, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 0.9, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.28, 0.07, 0.13, 0.22, 0.18, 0.12),
            probes=(
                Probe("probe_alpha", 0.65, (0, 1, 1, 0, 0, 1)),
                Probe("probe_beta", 1.4, (0, 0, 1, 1, 1, 0)),
                Probe("probe_gamma", 0.95, (1, 1, 0, 0, 1, 0)),
                Probe("probe_delta", 1.8, (0, 1, 0, 1, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.11, 0.19, 0.31, 0.09, 0.17, 0.13),
            probes=(
                Probe("probe_alpha", 1.7, (0, 1, 0, 1, 1, 0)),
                Probe("probe_beta", 0.85, (1, 1, 0, 0, 0, 1)),
                Probe("probe_gamma", 1.05, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 0.7, (0, 1, 1, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.22, 0.16, 0.14, 0.18, 0.12, 0.18),
            probes=(
                Probe("probe_alpha", 0.9, (1, 0, 1, 0, 1, 0)),
                Probe("probe_beta", 1.2, (0, 1, 1, 1, 0, 0)),
                Probe("probe_gamma", 0.6, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 1.55, (1, 1, 0, 0, 0, 1)),
            ),
        ),
    ]


def _oracle(episode: Episode) -> tuple[str, float]:
    best = max(episode.probes, key=lambda probe: _utility(episode, probe))
    return best.probe_id, _utility(episode, best)


def _heuristic(episode: Episode) -> tuple[str, float]:
    # Cheap proxy: maximize the unweighted number of outcome partitions per
    # cost, ignoring the prior. This is intentionally not the exact oracle.
    best = max(
        episode.probes,
        key=lambda probe: (len(set(probe.outcomes)) - 1) / probe.cost,
    )
    return best.probe_id, _utility(episode, best)


def _random_control(episode: Episode, index: int) -> tuple[str, float]:
    probe = random.Random(9000 + index).choice(episode.probes)
    return probe.probe_id, _utility(episode, probe)


def _find(value: object, pattern: re.Pattern[str]) -> str | None:
    if isinstance(value, str):
        match = pattern.search(value)
        return match.group(0) if match else None
    if isinstance(value, dict):
        for child in value.values():
            found = _find(child, pattern)
            if found:
                return found
    if isinstance(value, list):
        for child in value:
            found = _find(child, pattern)
            if found:
                return found
    return None


def _request(key: str, episode: Episode) -> tuple[str, float]:
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    prompt = (
        "Choose exactly one intervention. Hidden mechanism H is distributed "
        "according to the prior. Each intervention produces the listed binary "
        "outcome for each H. Maximize expected information gain per unit cost. "
        "Return only the probe_id; do not return prose.\n"
        f"Prior: {prior}\n{table}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 600,
        "tools": [{
            "type": "function",
            "name": "submit_information_probe",
            "description": "Submit one intervention identifier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "probe_id": {
                        "type": "string",
                        "enum": [
                            "probe_alpha",
                            "probe_beta",
                            "probe_gamma",
                            "probe_delta",
                        ],
                    }
                },
                "required": ["probe_id"],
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
                if isinstance(value, dict) and isinstance(value.get("probe_id"), str):
                    return value["probe_id"], (time.perf_counter() - started) * 1000
    found = _find(
        payload.get("output", []),
        re.compile(r"\bprobe_(?:alpha|beta|gamma|delta)\b"),
    )
    if found:
        return found, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no probe identifier")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    results = []
    for index, episode in enumerate(_episodes(), start=1):
        oracle_id, oracle_utility = _oracle(episode)
        heuristic_id, heuristic_utility = _heuristic(episode)
        random_id, random_utility = _random_control(episode, index)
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
            "oracle_probe": oracle_id,
            "oracle_utility": round(oracle_utility, 6),
            "heuristic_probe": heuristic_id,
            "heuristic_utility": round(heuristic_utility, 6),
            "random_probe": random_id,
            "random_utility": round(random_utility, 6),
            "api_calls": calls,
        }
        if proposal is None:
            row["status"] = "invalid_model_response"
            row["claim_accepted"] = False
            if isinstance(last_error, urllib.error.HTTPError):
                row["status"] = "unavailable"
                row["http_status"] = last_error.code
            elif last_error is not None:
                row["error_type"] = type(last_error).__name__
        else:
            probe_id, latency = proposal
            probe = next((item for item in episode.probes if item.probe_id == probe_id), None)
            utility = _utility(episode, probe) if probe else float("-inf")
            row.update({
                "status": "completed",
                "proposal_probe": probe_id,
                "proposal_utility": round(utility, 6),
                "claim_accepted": utility == oracle_utility,
                "latency_ms": round(latency, 2),
            })
        results.append(row)
    return {
        "mode": "live_qwen_information_gain_selection",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))