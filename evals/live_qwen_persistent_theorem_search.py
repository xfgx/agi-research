#!/usr/bin/env python3
"""Bounded persistent Qwen theorem-search loop.

The loop keeps the current research state in memory across calls, but stores
only aggregate metadata.  It never promotes prose to a proof: a formal
checker is required before any claim can be accepted.
"""
from __future__ import annotations

import json
import hashlib
import os
import time
import urllib.error
import urllib.request

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"
MAX_ITERATIONS = 3
MAX_ATTEMPTS_PER_ITERATION = 3

PROBLEM = (
    "Attempt the Riemann Hypothesis: every non-trivial zero of the analytically "
    "continued Riemann zeta function has real part 1/2. A valid solution must "
    "be a rigorous proof or a rigorous counterexample. Heuristics, numerical "
    "checks, citations, and unproved lemmas do not count."
)


def _call(key: str, role: str, prior: str) -> tuple[dict[str, object], float]:
    prompt = (
        "You are one stage of a persistent theorem-search process.\n"
        f"Role: {role}\n"
        f"Problem: {PROBLEM}\n"
        "Return a structured research checkpoint. Be explicit about every "
        "unproved step. If the problem remains open, use cannot_solve rather "
        "than inventing a proof. The next stage will receive your checkpoint. "
        "Keep checkpoint and next hypothesis concise: at most a few bullet "
        "points.\n"
        "Previous checkpoint (possibly empty):\n" + prior
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 700,
        "tools": [{
            "type": "function",
            "name": "submit_theorem_checkpoint",
            "description": "Submit one bounded theorem-search checkpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "enum": [
                            "candidate_proof",
                            "candidate_counterexample",
                            "gap_identified",
                            "cannot_solve",
                        ],
                    },
                    "checkpoint": {"type": "string", "maxLength": 1800},
                    "next_hypothesis": {"type": "string", "maxLength": 500},
                },
                "required": ["outcome", "checkpoint", "next_hypothesis"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read())
    for item in payload.get("output", []):
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        arguments = item.get("arguments")
        if not isinstance(arguments, str):
            continue
        result = json.loads(arguments)
        if isinstance(result, dict):
            return result, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no theorem checkpoint")


def run() -> dict[str, object]:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    roles = (
        "Generate the strongest plausible proof strategy and identify its assumptions.",
        "Act as an adversarial referee. Try to break the prior checkpoint and "
        "replace it with a strictly justified route if possible.",
        "Act as a senior mathematician. Synthesize only what survives criticism; "
        "state the exact remaining gap or a fully checkable result.",
    )
    prior = ""
    checkpoints: list[dict[str, object]] = []
    total_latency = 0.0
    retry_counts: list[int] = []
    for index, role in enumerate(roles):
        result = None
        latency = 0.0
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(MAX_ATTEMPTS_PER_ITERATION):
            attempts = attempt + 1
            try:
                result, latency = _call(key, role, prior)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (TimeoutError, OSError) as exc:
                last_error = exc
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            if attempt + 1 < MAX_ATTEMPTS_PER_ITERATION:
                time.sleep(2 ** attempt)
        retry_counts.append(attempts)
        if last_error is not None or result is None:
            exc = last_error or RuntimeError("no theorem checkpoint")
            if isinstance(exc, (ValueError, json.JSONDecodeError)):
                return {
                    "mode": "live_qwen_persistent_theorem_search",
                    "problem": "Riemann Hypothesis",
                    "model": MODEL,
                    "status": "invalid_model_response",
                    "iterations_completed": index,
                    "api_calls": sum(retry_counts),
                    "retry_counts": retry_counts,
                    "error_type": type(exc).__name__,
                    "formal_verification": "not_available",
                    "claim_accepted": False,
                }
            if isinstance(exc, urllib.error.HTTPError):
                return {
                    "mode": "live_qwen_persistent_theorem_search",
                    "problem": "Riemann Hypothesis",
                    "model": MODEL,
                    "status": "unavailable",
                    "iterations_completed": index,
                    "api_calls": sum(retry_counts),
                    "retry_counts": retry_counts,
                    "http_status": exc.code,
                    "formal_verification": "not_available",
                    "claim_accepted": False,
                }
            return {
                "mode": "live_qwen_persistent_theorem_search",
                "problem": "Riemann Hypothesis",
                "model": MODEL,
                "status": "unavailable",
                "iterations_completed": index,
                "api_calls": sum(retry_counts),
                "retry_counts": retry_counts,
                "error_type": type(exc).__name__,
                "formal_verification": "not_available",
                "claim_accepted": False,
            }
        assert result is not None
        outcome = result.get("outcome")
        checkpoint = str(result.get("checkpoint", ""))
        next_hypothesis = str(result.get("next_hypothesis", ""))
        if not checkpoint.strip() or not next_hypothesis.strip():
            return {
                "mode": "live_qwen_persistent_theorem_search",
                "problem": "Riemann Hypothesis",
                "model": MODEL,
                "status": "invalid_model_response",
                "iterations_completed": index,
                "api_calls": sum(retry_counts),
                "retry_counts": retry_counts,
                "invalid_iteration": index + 1,
                "invalid_reason": "empty_checkpoint_or_next_hypothesis",
                "formal_verification": "not_available",
                "claim_accepted": False,
            }
        checkpoints.append({
            "iteration": index + 1,
            "role": role.split(".")[0],
            "outcome": outcome,
            "checkpoint_length": len(checkpoint),
            "next_hypothesis_length": len(next_hypothesis),
            "checkpoint_sha256": hashlib.sha256(
                (checkpoint + "\n" + next_hypothesis).encode()
            ).hexdigest(),
        })
        # Raw model text stays transient and is passed only to the next stage.
        prior = checkpoint + "\nNext hypothesis:\n" + next_hypothesis
        total_latency += latency
    return {
        "mode": "live_qwen_persistent_theorem_search",
        "problem": "Riemann Hypothesis",
        "model": MODEL,
        "status": "completed",
        "iterations_completed": len(checkpoints),
        "api_calls": len(checkpoints),
        "retry_counts": retry_counts,
        "checkpoints": checkpoints,
        "final_outcome": checkpoints[-1]["outcome"],
        "formal_verification": "not_available",
        "claim_accepted": False,
        "total_latency_ms": round(total_latency, 2),
    }


if __name__ == "__main__":
    print(json.dumps({
        **run(),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }, indent=2, sort_keys=True))