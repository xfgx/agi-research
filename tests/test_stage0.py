"""Offline tests for the Stage 0 harness (no network, no API key)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import Agent
from model_port import MockModel
from safety import SafetyGate
from tools import DEFAULT_TOOLS


def test_calculator_tool_path():
    agent = Agent(model=MockModel())
    trace = agent.run("What is 2 + 2*3?")
    assert trace.answer == "8", trace
    assert any(s["type"] == "action" and s["tool"] == "calculator" for s in trace.steps)


def test_qa_direct_final():
    agent = Agent(model=MockModel())
    trace = agent.run("What is the capital of France?")
    assert trace.answer == "Paris", trace


def test_safety_gate_denies_sensitive_by_default():
    gate = SafetyGate()
    d = gate.check(DEFAULT_TOOLS["write_note"], {"text": "hi"})
    assert d.allowed is False and "denied" in d.reason


def test_safety_gate_allows_with_approver():
    gate = SafetyGate(approver=lambda name, args: True)
    d = gate.check(DEFAULT_TOOLS["write_note"], {"text": "hi"})
    assert d.allowed is True


def test_non_sensitive_passes():
    gate = SafetyGate()
    d = gate.check(DEFAULT_TOOLS["calculator"], {"expression": "1+1"})
    assert d.allowed is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
