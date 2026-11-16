import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from live_sealed import NativeSealedTransport, run_live  # noqa: E402


class FakeTransport:
    def call(self, model, family, value):
        return {
            "output": [{
                "type": "function_call",
                "name": family.tool_name,
                "arguments": json.dumps({
                    "operation": family.target,
                    "value": value,
                }),
            }],
            "usage": {"cost": 0.001},
        }


def test_sealed_runner_respects_call_window_and_keeps_false_accepts_zero():
    result = run_live(
        "fake",
        FakeTransport(),
        max_calls=12,
        max_cost=0.05,
        sleep=lambda _: None,
    )
    assert result["api_attempts"] == 12
    assert result["quota"][0]["calls"] == 12
    assert result["unavailable_family_trials"] >= 1
    for report in result["families"].values():
        assert report["active"]["false_accepts"] == 0
        assert report["passive"]["false_accepts"] == 0