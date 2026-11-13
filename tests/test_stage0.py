"""Offline tests for Stage 0 + Stage 1 + Stage 2 + Stage 3 (no network, no key)."""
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


# --- Stage 1: Critic -------------------------------------------------------

def test_critic_recovers_wrong_arithmetic():
    from model_port import FlakyMockModel
    base = Agent(model=FlakyMockModel(), use_critic=False).run("What is 2 + 2*3?")
    crit = Agent(model=FlakyMockModel(), use_critic=True).run("What is 2 + 2*3?")
    assert base.answer != "8"
    assert crit.answer == "8"
    assert crit.critic_corrected is True


def test_critic_not_applicable_on_qa():
    crit = Agent(model=MockModel(), use_critic=True).run("What is the capital of France?")
    assert crit.answer == "Paris"
    assert crit.critic_applicable is False
    assert crit.critic_corrected is False


# --- Stage 2: Memory -------------------------------------------------------

def test_memory_enables_cross_turn_recall():
    from memory import Memory
    from tools import calculator, make_memory_tools
    mem = Memory()
    tools = {"calculator": calculator, **make_memory_tools(mem)}
    agent = Agent(model=MockModel(), tools=tools)
    agent.run("Remember that the launch code is alpha-42.")
    ans = agent.run("What is the launch code?").answer
    assert ans == "alpha-42", ans


def test_no_memory_cannot_recall():
    from tools import calculator
    agent = Agent(model=MockModel(), tools={"calculator": calculator})
    agent.run("Remember that the launch code is alpha-42.")
    ans = agent.run("What is the launch code?").answer
    assert ans != "alpha-42"


# --- Stage 3: Skill library ------------------------------------------------

def test_skill_reuse_serves_from_cache():
    from skills import SkillLibrary
    lib = SkillLibrary()
    agent = Agent(model=MockModel(), use_critic=True, skills=lib)
    first = agent.run("What is 2 + 2*3?")
    assert first.answer == "8" and first.from_skill is False
    second = agent.run("What is 2 + 2*3?")
    assert second.answer == "8" and second.from_skill is True
    assert lib.hits == 1


def test_skill_signature_normalizes():
    from skills import signature
    assert signature(" What is 2 + 2*3? ") == signature("what is 2 + 2*3")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
