"""Small bounded retry helper for live model replay.

Only transient HTTP-like statuses are retryable. The helper never retries
malformed requests, schema failures, authentication failures, or arbitrary
exceptions unless the caller explicitly maps them to a retryable status.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, TypeVar


T = TypeVar("T")
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryResult:
    value: T | None
    attempts: int
    status_code: int | None
    unavailable: bool
    error: str | None = None


def bounded_call(
    call: Callable[[], T],
    *,
    max_retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    backoff_seconds: float = 0.25,
) -> RetryResult[T]:
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    attempts = 0
    while True:
        attempts += 1
        try:
            return RetryResult(call(), attempts, None, False)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            retryable = status in RETRYABLE_STATUSES
            if not retryable or attempts > max_retries:
                return RetryResult(
                    None,
                    attempts,
                    status if isinstance(status, int) else None,
                    True,
                    f"{type(exc).__name__}: {str(exc)[:240]}",
                )
            sleep(backoff_seconds * (2 ** (attempts - 1)))