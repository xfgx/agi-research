from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from live_vertical import LiveHTTPModel

def test_native_function_call_extractor_is_structured():
    payload = {"output": [{"type": "function_call", "name": "submit_plan", "arguments": '{"goal":"x","steps":[]}'}]}
    assert LiveHTTPModel._text(payload) == '{"goal":"x","steps":[]}'

def test_cost_extractor_is_fail_closed():
    assert LiveHTTPModel._cost({}) == 0.0
    assert LiveHTTPModel._cost({"usage": {"cost": "0.001"}}) == 0.001
