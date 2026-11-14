import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from live_evidence import extract_calculator_call  # noqa: E402


def test_extracts_only_one_strict_native_calculator_call():
    response = {
        "output": [{
            "type": "function_call",
            "name": "calculator",
            "arguments": json.dumps({"expression": "7*8"}),
        }]
    }
    assert extract_calculator_call(response) == ("7*8", True)


def test_rejects_text_protocol_and_extra_arguments():
    assert extract_calculator_call({
        "output_text": 'ACTION: calculator {"expression":"7*8"}'
    }) == (None, False)
    assert extract_calculator_call({
        "output": [{
            "type": "function_call",
            "name": "calculator",
            "arguments": json.dumps({"expression": "7*8", "unsafe": True}),
        }]
    }) == (None, False)


def test_rejects_multiple_calls_and_unknown_tools():
    assert extract_calculator_call({
        "output": [{
            "type": "function_call",
            "name": "calculator",
            "arguments": '{"expression":"1+1"}',
        }, {
            "type": "function_call",
            "name": "shell",
            "arguments": '{"command":"id"}',
        }]
    }) == (None, False)