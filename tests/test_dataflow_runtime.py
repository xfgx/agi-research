from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cognitive_loop import TaskExecutor
from cognitive_loop import ConcurrentTaskExecutor
from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from episodic_trace import EpisodicStore
from memory import Memory
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskGraphError, TaskStep
from tools import (
    Tool,
    assert_equal,
    calculator,
    echo_text,
    make_memory_tools,
    text_length,
    uppercase_text,
)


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


def test_concurrent_executor_runs_independent_branches_and_exposes_multiple_sinks() -> None:
    graph = TaskGraph(
        "produce an uppercase value and its length",
        (
            TaskStep("source", "create text", "echo_text", {"text": "hello"}),
            TaskStep(
                "upper",
                "uppercase branch",
                "uppercase_text",
                {"text": {"$ref": "source"}},
                ("source",),
            ),
            TaskStep(
                "length",
                "length branch",
                "text_length",
                {"text": {"$ref": "source"}},
                ("source",),
            ),
        ),
    )
    report = ConcurrentTaskExecutor(
        {
            "echo_text": echo_text,
            "uppercase_text": uppercase_text,
            "text_length": text_length,
        },
        SafetyGate(),
        PlanVerifier(),
        max_workers=2,
    ).execute(graph)
    assert report.accepted, report.reason
    assert graph.sink_ids() == ("length", "upper")
    assert [(item.step_id, item.output) for item in report.sink_results] == [
        ("length", "5"),
        ("upper", "HELLO"),
    ]
    assert report.executor == "concurrent"
    assert report.parallel_batches == (("length", "upper"),)


def test_concurrent_executor_really_overlaps_parallel_safe_branches() -> None:
    import threading

    barrier = threading.Barrier(2, timeout=1.0)

    def wait_a(_args: dict) -> str:
        barrier.wait()
        return "a"

    def wait_b(_args: dict) -> str:
        barrier.wait()
        return "b"

    def no_args(_args: dict) -> str:
        return "seed"

    seed = Tool(
        "seed",
        "seed",
        no_args,
        validate_args=lambda args: (_ for _ in ()).throw(
            ValueError("seed takes no args")
        ) if args else None,
        verify_output=lambda output: output == "seed",
        parallel_safe=True,
    )
    branch_a = Tool(
        "wait_a",
        "wait",
        wait_a,
        validate_args=lambda args: None,
        verify_output=lambda output: output == "a",
        parallel_safe=True,
    )
    branch_b = Tool(
        "wait_b",
        "wait",
        wait_b,
        validate_args=lambda args: None,
        verify_output=lambda output: output == "b",
        parallel_safe=True,
    )
    graph = TaskGraph(
        "overlap two branches",
        (
            TaskStep("seed", "seed", "seed", {}),
            TaskStep("a", "branch a", "wait_a", {}, ("seed",)),
            TaskStep("b", "branch b", "wait_b", {}, ("seed",)),
        ),
    )
    report = ConcurrentTaskExecutor(
        {"seed": seed, "wait_a": branch_a, "wait_b": branch_b},
        SafetyGate(),
        PlanVerifier(),
        max_workers=2,
    ).execute(graph)
    assert report.accepted, report.reason
    assert report.parallel_batches == (("a", "b"),)


def test_concurrent_executor_fails_closed_when_one_branch_fails() -> None:
    def fail(_args: dict) -> str:
        raise ValueError("expected failure")

    failing = Tool(
        "fail",
        "fail",
        fail,
        validate_args=lambda args: None,
        parallel_safe=True,
    )
    graph = TaskGraph(
        "keep an independent branch isolated from a failure",
        (
            TaskStep("bad", "bad", "fail", {}),
            TaskStep("good", "good", "uppercase_text", {"text": "ok"}),
            TaskStep(
                "join",
                "join",
                "concat_text",
                {"left": {"$ref": "bad"}, "right": {"$ref": "good"}},
                ("bad", "good"),
            ),
        ),
    )
    report = ConcurrentTaskExecutor(
        {"fail": failing, "uppercase_text": uppercase_text},
        SafetyGate(),
        PlanVerifier(),
    ).execute(graph)
    assert not report.accepted
    assert report.sink_results[0].step_id == "join"
    assert report.sink_results[0].output == "dependency failed"
    assert report.results[1].ok


def test_agent_task_runtime_uses_concurrent_executor_for_multiple_sinks() -> None:
    goal = "fork text into uppercase and length"

    class PlannerModel:
        def generate(self, instructions, messages):
            return (
                '{"goal":"fork text into uppercase and length","steps":['
                '{"step_id":"s0","action":"source","tool":"echo_text",'
                '"args":{"text":"fork join"},"depends_on":[]},'
                '{"step_id":"s1","action":"upper","tool":"uppercase_text",'
                '"args":{"text":{"$ref":"s0"}},"depends_on":["s0"]},'
                '{"step_id":"s2","action":"length","tool":"text_length",'
                '"args":{"text":{"$ref":"s0"}},"depends_on":["s0"]}'
                ']}'
            )

    runtime = AgentTaskRuntime(
        PlannerModel(),
        {
            "echo_text": echo_text,
            "uppercase_text": uppercase_text,
            "text_length": text_length,
        },
        episodes=EpisodicStore(),
        max_workers=2,
    )
    result = runtime.run(goal, "integration")
    assert result.accepted
    assert dict(result.sink_results) == {"s1": "FORK JOIN", "s2": "9"}
    assert result.parallel_batches == (("s1", "s2"),)


if __name__ == "__main__":
    for test in (
        test_multi_step_dataflow_and_memory,
        test_reference_requires_declared_dependency,
        test_failed_assertion_abstains,
    ):
        test()
        print(f"PASS {test.__name__}")
