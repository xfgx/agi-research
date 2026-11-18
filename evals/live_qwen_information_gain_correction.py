#!/usr/bin/env python3
"""Bounded Qwen self-correction test on held-out information-gain tables."""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request

MODEL = "stack:qwen3-5-397b-1"
ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MAX_TRANSPORT_RETRIES = 2


class Probe:
    def __init__(self, probe_id: str, cost: float, outcomes: tuple[int, ...]):
        self.probe_id, self.cost, self.outcomes = probe_id, cost, outcomes


class Episode:
    def __init__(self, prior: tuple[float, ...], probes: tuple[Probe, ...]):
        self.prior, self.probes = prior, probes


def _entropy(probabilities: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def _utility(episode: Episode, probe: Probe | None) -> float:
    if probe is None:
        return float("-inf")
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


def _oracle(episode: Episode) -> tuple[str, float]:
    probe = max(episode.probes, key=lambda item: _utility(episode, item))
    return probe.probe_id, _utility(episode, probe)


def _heuristic(episode: Episode) -> tuple[str, float]:
    probe = max(
        episode.probes,
        key=lambda item: (len(set(item.outcomes)) - 1) / item.cost,
    )
    return probe.probe_id, _utility(episode, probe)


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


def _episodes() -> list[Episode]:
    return [
        Episode(
            prior=(0.18, 0.12, 0.25, 0.15, 0.20, 0.10),
            probes=(
                Probe("probe_alpha", 1.0, (0, 1, 1, 0, 0, 1)),
                Probe("probe_beta", 0.8, (1, 0, 1, 1, 0, 0)),
                Probe("probe_gamma", 1.4, (0, 0, 0, 1, 1, 1)),
                Probe("probe_delta", 0.7, (0, 1, 0, 1, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.30, 0.08, 0.16, 0.21, 0.10, 0.15),
            probes=(
                Probe("probe_alpha", 1.3, (1, 0, 0, 1, 0, 1)),
                Probe("probe_beta", 0.9, (0, 1, 1, 0, 1, 0)),
                Probe("probe_gamma", 0.65, (0, 0, 1, 1, 0, 1)),
                Probe("probe_delta", 1.6, (1, 1, 0, 0, 1, 0)),
            ),
        ),
        Episode(
            prior=(0.09, 0.27, 0.11, 0.23, 0.16, 0.14),
            probes=(
                Probe("probe_alpha", 0.75, (0, 1, 0, 1, 0, 1)),
                Probe("probe_beta", 1.5, (1, 1, 0, 0, 1, 0)),
                Probe("probe_gamma", 0.95, (0, 0, 1, 1, 1, 0)),
                Probe("probe_delta", 1.1, (0, 1, 1, 0, 0, 1)),
            ),
        ),
        Episode(
            prior=(0.14, 0.22, 0.18, 0.13, 0.19, 0.14),
            probes=(
                Probe("probe_alpha", 1.7, (1, 0, 1, 0, 0, 1)),
                Probe("probe_beta", 0.6, (0, 0, 0, 1, 1, 1)),
                Probe("probe_gamma", 1.0, (0, 1, 1, 1, 0, 0)),
                Probe("probe_delta", 0.85, (1, 1, 0, 0, 1, 0)),
            ),
        ),
    ]


def _request(key: str, episode: Episode, feedback: str | None = None) -> tuple[str, float]:
    prior = ", ".join(f"H{i}={p:.3f}" for i, p in enumerate(episode.prior))
    table = "\n".join(
        f"{probe.probe_id}: cost={probe.cost}; outcomes={list(probe.outcomes)}"
        for probe in episode.probes
    )
    prefix = (
        "Choose one intervention maximizing expected information gain per cost. "
        "Return only probe_id.\n"
    )
    if feedback:
        prefix += (
            f"\nFeedback on your previous choice: {feedback}\n"
            "Recompute the candidates and return a revised probe_id. "
            "The optimal probe is not revealed.\n"
        )
    prompt = prefix + f"Prior: {prior}\n{table}"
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


def _bounded_request(key: str, episode: Episode, feedback: str | None = None):
    last_error: Exception | None = None
    for retry in range(MAX_TRANSPORT_RETRIES):
        try:
            return _request(key, episode, feedback), None, retry + 1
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
        oracle_id, oracle_utility = _oracle(episode)
        heuristic_id, heuristic_utility = _heuristic(episode)
        random_id, random_utility = _random_control(episode, index + 100)
        first, first_error, first_calls = _bounded_request(key, episode)
        correction = None
        correction_error = None
        correction_calls = 0
        if first is not None:
            first_id = first[0]
            correction, correction_error, correction_calls = _bounded_request(
                key,
                episode,
                "The previous probe was not utility-optimal. Try again.",
            )
        row: dict[str, object] = {
            "episode": index,
            "oracle_probe": oracle_id,
            "oracle_utility": round(oracle_utility, 6),
            "heuristic_probe": heuristic_id,
            "heuristic_utility": round(heuristic_utility, 6),
            "random_probe": random_id,
            "random_utility": round(random_utility, 6),
            "first_api_calls": first_calls,
            "correction_api_calls": correction_calls,
        }
        if first is None:
            row.update({
                "status": "invalid_first_response",
                "claim_accepted": False,
                "error_type": type(first_error).__name__ if first_error else None,
            })
        else:
            first_id, first_latency = first
            first_probe = next(
                (probe for probe in episode.probes if probe.probe_id == first_id),
                None,
            )
            first_utility = _utility(episode, first_probe) if first_probe else float("-inf")
            row.update({
                "first_probe": first_id,
                "first_utility": round(first_utility, 6),
                "first_latency_ms": round(first_latency, 2),
            })
            if correction is None:
                row.update({
                    "status": "invalid_correction_response",
                    "claim_accepted": False,
                    "correction_error_type": (
                        type(correction_error).__name__ if correction_error else None
                    ),
                })
            else:
                correction_id, correction_latency = correction
                correction_probe = next(
                    (
                        probe for probe in episode.probes
                        if probe.probe_id == correction_id
                    ),
                    None,
                )
                correction_utility = (
                    _utility(episode, correction_probe)
                    if correction_probe
                    else float("-inf")
                )
                row.update({
                    "correction_probe": correction_id,
                    "correction_utility": round(correction_utility, 6),
                    "correction_latency_ms": round(correction_latency, 2),
                    "claim_accepted": correction_utility == oracle_utility,
                    "status": "completed",
                })
        results.append(row)
    return {
        "mode": "live_qwen_information_gain_correction",
        "model": MODEL,
        "episodes": results,
        "accepted": sum(bool(row["claim_accepted"]) for row in results),
        "total": len(results),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))