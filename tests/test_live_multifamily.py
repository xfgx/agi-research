import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from live_multifamily import NativeFamilyTransport, run_live  # noqa: E402


class FakeTransport:
    def call(self, model, task):
        target = task.target
        value = task.value
        return {
            "output": [{
                "type": "function_call",
                "name": {
                    "list_order": "list_transform",
                    "string_transform": "string_transform",
                    "numeric_summary": "numeric_summary",
                }[task.family],
                "arguments": json.dumps({"operation": target, "value": value}),
            }],
            "usage": {"cost": 0.01},
        }


def test_live_multifamily_equal_budget_smoke():
    result = run_live(
        "fake", FakeTransport(), repetitions=2, max_retries=0, sleep=lambda _: None
    )
    assert result["api_calls"] == 24
    for family in result["families"].values():
        assert family["completed"] == 2
        assert family["active"]["false_accepts"] == 0
        assert family["passive"]["false_accepts"] == 0
        assert family["active"]["correct"] > family["passive"]["correct"]