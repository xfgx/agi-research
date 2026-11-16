from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from process_executor import (
    ProcessIsolatedTaskExecutor,
    ProcessLimits,
    make_process_tools,
    run_isolated,
)
from agent_task_runtime import AgentTaskRuntime
from episodic_trace import EpisodicStore
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskStep


LIMITS = ProcessLimits(timeout_seconds=2.0, memory_bytes=128 * 1024 * 1024)


def test_worker_round_trip_uses_versioned_json_ipc() -> None:
    result = run_isolated("uppercase_text", {"text": "fork join"}, LIMITS)
    assert result.ok, result.error
    assert result.output == "FORK JOIN"
    assert result.memory_limit_enforced


def test_worker_timeout_is_independent_and_killable() -> None:
    result = run_isolated(
        "sleep_text",
        {"text": "late", "milliseconds": 200},
        ProcessLimits(timeout_seconds=0.02, memory_bytes=128 * 1024 * 1024),
    )
    assert not result.ok
    assert result.timed_out
    assert result.error == "worker timeout"


def test_worker_memory_limit_rejects_large_allocation() -> None:
    result = run_isolated(
        "allocate_bytes",
        {"bytes": 256 * 1024 * 1024},
        ProcessLimits(timeout_seconds=2.0, memory_bytes=64 * 1024 * 1024),
    )
    assert not result.ok
    assert result.memory_limit_enforced
    assert "memory" in result.error.lower() or "timeout" in result.error.lower()


def _unseen_graph() -> TaskGraph:
    text = "  Parallel Text  With Branches  "
    return TaskGraph(
        "apply a broad unseen text primitive set",
        (
            TaskStep("source", "source", "echo_text", {"text": text}),
            TaskStep("upper", "upper", "uppercase_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("lower", "lower", "lowercase_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("fold", "fold", "casefold_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("trim", "trim", "trim_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("reverse", "reverse", "reverse_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("length", "length", "text_length", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("words", "words", "word_count", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("spaces", "spaces", "replace_spaces", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep("hash", "hash", "sha256_text", {"text": {"$ref": "source"}}, ("source",)),
            TaskStep(
                "prefix",
                "prefix",
                "prefix_text",
                {"text": {"$ref": "source"}, "prefix": "P:"},
                ("source",),
            ),
            TaskStep(
                "suffix",
                "suffix",
                "suffix_text",
                {"text": {"$ref": "source"}, "suffix": ":S"},
                ("source",),
            ),
        ),
    )


def test_process_executor_returns_multiple_sinks_and_matches_sequential() -> None:
    tools = make_process_tools()
    graph = _unseen_graph()
    sequential = ProcessIsolatedTaskExecutor(
        tools,
        SafetyGate(),
        PlanVerifier(),
        limits=LIMITS,
        max_workers=1,
    )
    concurrent = ProcessIsolatedTaskExecutor(
        tools,
        SafetyGate(),
        PlanVerifier(),
        limits=LIMITS,
        max_workers=4,
    )
    started = time.perf_counter()
    sequential_report = sequential.execute(graph)
    sequential_seconds = time.perf_counter() - started
    started = time.perf_counter()
    concurrent_report = concurrent.execute(graph)
    concurrent_seconds = time.perf_counter() - started

    assert sequential_report.accepted, sequential_report.reason
    assert concurrent_report.accepted, concurrent_report.reason
    assert len(sequential_report.sink_results) == 11
    assert len(concurrent_report.sink_results) == 11
    assert {
        (item.step_id, item.output) for item in sequential_report.sink_results
    } == {
        (item.step_id, item.output) for item in concurrent_report.sink_results
    }
    assert concurrent_report.parallel_batches
    print(
        f"PASS process benchmark sequential={sequential_seconds:.3f}s "
        f"concurrent={concurrent_seconds:.3f}s"
    )


def test_agent_runtime_can_select_process_executor() -> None:
    goal = "process fork"

    class PlannerModel:
        def generate(self, instructions, messages):
            return (
                '{"goal":"process fork","steps":['
                '{"step_id":"s0","action":"source","tool":"echo_text",'
                '"args":{"text":"fork join"},"depends_on":[]},'
                '{"step_id":"s1","action":"upper","tool":"uppercase_text",'
                '"args":{"text":{"$ref":"s0"}},"depends_on":["s0"]},'
                '{"step_id":"s2","action":"length","tool":"text_length",'
                '"args":{"text":{"$ref":"s0"}},"depends_on":["s0"]}'
                ']}'
            )

    result = AgentTaskRuntime(
        PlannerModel(),
        make_process_tools(("echo_text", "uppercase_text", "text_length")),
        episodes=EpisodicStore(),
        max_workers=2,
        process_isolated=True,
        process_limits=LIMITS,
    ).run(goal, "process-integration")
    assert result.accepted
    assert dict(result.sink_results) == {"s1": "FORK JOIN", "s2": "9"}
    assert result.parallel_batches == (("s1", "s2"),)


if __name__ == "__main__":
    test_worker_round_trip_uses_versioned_json_ipc()
    test_worker_timeout_is_independent_and_killable()
    test_worker_memory_limit_rejects_large_allocation()
    test_process_executor_returns_multiple_sinks_and_matches_sequential()