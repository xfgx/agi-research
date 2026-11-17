#!/usr/bin/env python3
"""Bounded persistent correction loop for an exactly verifiable math task.

This is deliberately not an unbounded agent.  It gives Qwen a small, explicit
number of attempts and accepts a result only when two local implementations
agree with it.  The model never receives the verifier's numeric answer.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evals.live_qwen_math_challenge import (  # noqa: E402
    MODEL,
    PROBLEM,
    solve_iterative,
    solve_recursive,
)

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MAX_ATTEMPTS = 3
MAX_TRANSPORT_RETRIES = 2


def _request(key: str, attempt: int, prior_answer: int | None) -> tuple[dict[str, object], float]:
    if attempt == 1:
        instruction = (
            "Solve from first principles. Do not guess. Return a candidate "
            "integer and a compact recurrence that another program could inspect."
        )
    else:
        instruction = (
            "This is a correction pass. The prior candidate was rejected by an "
            "independent exact verifier, but its numeric answer is intentionally "
            "not disclosed. Recompute independently, look for errors in state "
            "initialization, divisibility handling, and terminal constraints. "
            "Return a new candidate, not a defense of the old one."
        )
    prompt = (
        "You are continuing a bounded exact-mathematics search.\n"
        f"Attempt: {attempt}/{MAX_ATTEMPTS}\n"
        f"{instruction}\n"
        f"Prior candidate (not trusted): {prior_answer if prior_answer is not None else 'none'}\n\n"
        f"Problem:\n{PROBLEM}"
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "max_output_tokens": 700,
        "tools": [{
            "type": "function",
            "name": "submit_exact_candidate",
            "description": "Submit a candidate for an independently verifiable count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "integer"},
                    "recurrence": {"type": "string", "maxLength": 1600},
                },
                "required": ["answer", "recurrence"],
                "additionalProperties": False,
            },
            "strict": True,
        }],
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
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
    raise ValueError("provider returned no exact candidate")


def run() -> dict[str, object]:
    expected_a = solve_iterative()
    expected_b = solve_recursive()
    if expected_a != expected_b:
        raise RuntimeError("independent local verifiers disagree")
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    prior_answer: int | None = None
    attempts: list[dict[str, object]] = []
    api_calls = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        proposal: dict[str, object] | None = None
        latency = 0.0
        last_error: Exception | None = None
        for retry in range(MAX_TRANSPORT_RETRIES):
            api_calls += 1
            try:
                proposal, latency = _request(key, attempt, prior_answer)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    break
            except (TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            if retry + 1 < MAX_TRANSPORT_RETRIES:
                time.sleep(2 ** retry)
        if last_error is not None or proposal is None:
            result: dict[str, object] = {
                "mode": "live_qwen_iterative_math_search",
                "model": MODEL,
                "status": "unavailable",
                "attempts_completed": len(attempts),
                "api_calls": api_calls,
                "local_verifiers_agree": True,
                "claim_accepted": False,
            }
            if isinstance(last_error, urllib.error.HTTPError):
                result["http_status"] = last_error.code
            elif isinstance(last_error, (ValueError, json.JSONDecodeError)):
                result["status"] = "invalid_model_response"
                result["error_type"] = type(last_error).__name__
            elif last_error is not None:
                result["error_type"] = type(last_error).__name__
            return result
        answer = proposal.get("answer")
        valid = isinstance(answer, int) and not isinstance(answer, bool)
        matches = valid and answer == expected_a
        attempts.append({
            "attempt": attempt,
            "answer_type_valid": valid,
            "verifier_match": matches,
            "recurrence_length": len(str(proposal.get("recurrence", ""))),
            "latency_ms": round(latency, 2),
        })
        if valid:
            prior_answer = answer
        if matches:
            return {
                "mode": "live_qwen_iterative_math_search",
                "model": MODEL,
                "status": "completed",
                "attempts_completed": attempt,
                "api_calls": api_calls,
                "attempts": attempts,
                "local_verifiers_agree": True,
                "claim_accepted": True,
                "raw_responses_saved": False,
            }
    return {
        "mode": "live_qwen_iterative_math_search",
        "model": MODEL,
        "status": "completed",
        "attempts_completed": len(attempts),
        "api_calls": api_calls,
        "attempts": attempts,
        "local_verifiers_agree": True,
        "claim_accepted": False,
        "raw_responses_saved": False,
    }


if __name__ == "__main__":
    print(json.dumps({**run(), "api_key_printed": False}, indent=2, sort_keys=True))