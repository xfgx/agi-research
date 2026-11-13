import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bounded_retry import bounded_call  # noqa: E402


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(str(status_code))
        self.status_code = status_code


def test_retry_retries_429_then_succeeds():
    calls = []

    def call():
        calls.append(1)
        if len(calls) < 3:
            raise StatusError(429)
        return "ok"

    result = bounded_call(call, max_retries=2, sleep=lambda _: None)
    assert result.value == "ok"
    assert result.attempts == 3
    assert result.unavailable is False


def test_non_retryable_error_stops_immediately():
    calls = []

    def call():
        calls.append(1)
        raise StatusError(401)

    result = bounded_call(call, max_retries=2, sleep=lambda _: None)
    assert result.value is None
    assert result.attempts == 1
    assert result.status_code == 401
    assert len(calls) == 1


def test_retry_budget_exhaustion_is_unavailable():
    calls = []

    def call():
        calls.append(1)
        raise StatusError(503)

    result = bounded_call(call, max_retries=2, sleep=lambda _: None)
    assert result.unavailable is True
    assert result.attempts == 3
    assert len(calls) == 3