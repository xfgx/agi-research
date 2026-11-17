#!/usr/bin/env python3
"""Bounded Qwen math challenge with an independent exact verifier."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

ENDPOINT = "https://api.prod.adaptionlabs.ai/api/v1/responses"
MODEL = "stack:qwen3-5-397b-1"

PROBLEM = (
    "Let d_1,...,d_16 be decimal digits in {0,...,9}; leading zeroes are "
    "allowed. Count sequences satisfying all four conditions: (1) no two "
    "adjacent digits are equal; (2) d_1+...+d_16 = 72; (3) exactly 8 "
    "digits are even; (4) the base-10 integer d_1...d_16 is divisible by 37. "
    "Return the exact integer count."
)


def solve_iterative() -> int:
    """Independent bounded DP over (last, sum, parity-count, remainder)."""

    # last=-1 is represented by 10; leading zero remains a valid digit.
    state: dict[tuple[int, int, int, int], int] = {(10, 0, 0, 0): 1}
    for _ in range(16):
        next_state: dict[tuple[int, int, int, int], int] = {}
        for (last, total, evens, remainder), count in state.items():
            for digit in range(10):
                if digit == last:
                    continue
                new_total = total + digit
                new_evens = evens + int(digit % 2 == 0)
                if new_total > 108 or new_evens > 12:
                    continue
                key = (
                    digit,
                    new_total,
                    new_evens,
                    (remainder * 10 + digit) % 37,
                )
                next_state[key] = next_state.get(key, 0) + count
        state = next_state
    return sum(
        count
        for (last, total, evens, remainder), count in state.items()
        if total == 72 and evens == 8 and remainder == 0
    )


def solve_recursive() -> int:
    """Independent memoized recurrence used as a cross-check."""

    @lru_cache(maxsize=None)
    def count(position: int, last: int, total: int, evens: int, remainder: int) -> int:
        if position == 16:
            return int(total == 72 and evens == 8 and remainder == 0)
        result = 0
        for digit in range(10):
            if digit == last:
                continue
            new_total = total + digit
            new_evens = evens + int(digit % 2 == 0)
            if new_total > 108 or new_evens > 12:
                continue
            result += count(
                position + 1,
                digit,
                new_total,
                new_evens,
                (remainder * 10 + digit) % 37,
            )
        return result

    return count(0, 10, 0, 0, 0)


def _request(key: str) -> tuple[dict[str, object], float]:
    prompt = (
        "Solve the following exact combinatorics problem. Do not use external "
        "tools. Return the exact integer and a concise derivation or DP "
        "recurrence that another verifier could inspect. Do not guess.\n\n"
        + PROBLEM
    )
    body = {
        "model": MODEL,
        "input": prompt,
        "store": False,
        "tools": [{
            "type": "function",
            "name": "submit_math_solution",
            "description": "Submit an exact answer and a concise derivation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "integer"},
                    "derivation": {"type": "string", "maxLength": 4000},
                },
                "required": ["answer", "derivation"],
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
        proposal = json.loads(arguments)
        if isinstance(proposal, dict):
            return proposal, (time.perf_counter() - started) * 1000
    raise ValueError("provider returned no math solution")


def run() -> dict[str, object]:
    expected_iterative = solve_iterative()
    expected_recursive = solve_recursive()
    if expected_iterative != expected_recursive:
        raise RuntimeError("independent local verifiers disagree")
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        raise SystemExit("ADAPTION_API_KEY is not set")
    try:
        proposal, latency = _request(key)
        answer = proposal.get("answer")
        return {
            "mode": "live_qwen_math_challenge",
            "model": MODEL,
            "status": "completed",
            "api_calls": 1,
            "answer_type_valid": isinstance(answer, int) and not isinstance(answer, bool),
            "answer_matches_independent_verifier": answer == expected_iterative,
            "derivation_length": len(str(proposal.get("derivation", ""))),
            "independent_verifiers_agree": True,
            "complexity": {
                "sequence_length": 16,
                "digit_alphabet": 10,
                "sum_target": 72,
                "even_digit_target": 8,
                "modulus": 37,
            },
            "latency_ms": round(latency, 2),
        }
    except urllib.error.HTTPError as exc:
        return {
            "mode": "live_qwen_math_challenge",
            "model": MODEL,
            "status": "unavailable",
            "api_calls": 1,
            "http_status": exc.code,
            "independent_verifiers_agree": True,
        }
    except (TimeoutError, OSError) as exc:
        return {
            "mode": "live_qwen_math_challenge",
            "model": MODEL,
            "status": "unavailable",
            "api_calls": 1,
            "error_type": type(exc).__name__,
            "independent_verifiers_agree": True,
        }
    except (ValueError, json.JSONDecodeError) as exc:
        return {
            "mode": "live_qwen_math_challenge",
            "model": MODEL,
            "status": "invalid_model_response",
            "api_calls": 1,
            "error_type": type(exc).__name__,
            "independent_verifiers_agree": True,
        }


if __name__ == "__main__":
    print(json.dumps({
        **run(),
        "raw_responses_saved": False,
        "api_key_printed": False,
    }, indent=2, sort_keys=True))