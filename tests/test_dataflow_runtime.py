from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitive_loop import TaskExecutor
from episodic_trace import EpisodicStore
from memory import Memory
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskGraphError, TaskStep
from tools import assert_equal, calculator, make_memory_tools


def make_tools():
    memory = Memory()
    tools = {"calculator": calculator, "assert_equal": assert_equal}
    tools.update(make_memory_tools(memory))
    return tools, memory


def test_multi_step_dataflow_and_memory() -> None:
    tools, memory = make_tools()
    goal = "Calculate, remember, recall, and verify 2 + 3 equals 5."
    graph = TaskGraph(
        goal,
        (
            TaskStep("calc", "calculate", "calculator", {"expression": "2 + 3"}),
            TaskStep(
                "store",
                "remember result",
                "remember",
                {"key": "answer", "value": {"$ref": "calc"}},
                ("calc",),
            ),
            TaskStep(
                "load",
                "recall result",
                "recall",
                {"key": "answer"},
                ("store",),
            ),
            TaskStep(
                "check",
                "verify result",
                "assert_equal",
                {"left": {"$ref": "load"}, "right": "5"},
                ("load",),
            ),
        ),
    )
    report = TaskExecutor(tools, SafetyGate(), PlanVerifier(), EpisodicStore()).execute(graph)
    assert report.accepted, report.reason
    assert report.results[-1].output == "assertion passed"
    assert memory.recall("answer") == "5"


def test_reference_requires_declared_dependency() -> None:
    try:
        TaskGraph(
            "bad graph",
            (
                TaskStep("calc", "calculate", "calculator", {"expression": "2 + 3"}),
                TaskStep(
                    "store",
                    "remember result",
                    "remember",
                    {"key": "answer", "value": {"$ref": "calc"}},
                    (),
                ),
            ),
        )
    except TaskGraphError as exc:
        assert "undeclared dependency" in str(exc)
    else:
        raise AssertionError("undeclared reference was accepted")


def test_failed_assertion_abstains() -> None:
    tools, _ = make_tools()
    graph = TaskGraph(
        "verify wrong value",
        (
            TaskStep("calc", "calculate", "calculator", {"expression": "2 + 3"}),
            TaskStep(
                "check",
                "verify result",
                "assert_equal",
                {"left": {"$ref": "calc"}, "right": "6"},
                ("calc",),
            ),
        ),
    )
    report = TaskExecutor(tools, SafetyGate(), PlanVerifier()).execute(graph)
    assert not report.accepted
    assert report.reason == "step failed: check"
    assert report.results[-1].output == "tool output failed verification"


if __name__ == "__main__":
    for test in (
        test_multi_step_dataflow_and_memory,
        test_reference_requires_declared_dependency,
        test_failed_assertion_abstains,
    ):
        test()
        print(f"PASS {test.__name__}")
