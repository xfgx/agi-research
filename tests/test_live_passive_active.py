import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from live_passive_active import run_live  # noqa: E402


class FakeTransport:
    def call(self, model, task):
        import re

        numbers = [int(value) for value in re.findall(r"\d+", task)]
        operator = "*" if ("*" in task or "times" in task) else "+"
        expression = f"{numbers[0]}{operator}{numbers[1]}"
        return {
            "output": [{
                "type": "function_call",
                "name": "calculator",
                "arguments": json.dumps({"expression": expression}),
            }],
            "usage": {"cost": 0.01},
        }


def test_live_protocol_comparison_keeps_equal_branch_budget():
    result = run_live(
        "fake",
        FakeTransport(),
        repetitions=5,
        max_retries=0,
        sleep=lambda _: None,
    )
    assert result["completed_repetitions"] == 5
    assert result["api_calls"] == 20
    assert result["passive"]["false_accepts"] == 0
    assert result["active"]["false_accepts"] == 0
    assert result["active"]["correct"] == 40
    assert result["passive"]["correct"] == 0