#!/usr/bin/env python3
"""Compare sequential and process-concurrent execution on broad primitives."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from process_executor import ProcessIsolatedTaskExecutor, ProcessLimits, make_process_tools
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskStep


def graph() -> TaskGraph:
    text = "  Parallel Text  With Branches  "
    operations = (
        ("upper", "uppercase_text", {"text": {"$ref": "source"}}),
        ("lower", "lowercase_text", {"text": {"$ref": "source"}}),
        ("fold", "casefold_text", {"text": {"$ref": "source"}}),
        ("trim", "trim_text", {"text": {"$ref": "source"}}),
        ("reverse", "reverse_text", {"text": {"$ref": "source"}}),
        ("length", "text_length", {"text": {"$ref": "source"}}),
        ("words", "word_count", {"text": {"$ref": "source"}}),
        ("spaces", "replace_spaces", {"text": {"$ref": "source"}}),
        ("hash", "sha256_text", {"text": {"$ref": "source"}}),
        ("prefix", "prefix_text", {"text": {"$ref": "source"}, "prefix": "P:"}),
        ("suffix", "suffix_text", {"text": {"$ref": "source"}, "suffix": ":S"}),
    )
    return TaskGraph(
        "benchmark broad process-isolated text primitives",
        (
            TaskStep("source", "source", "echo_text", {"text": text}),
            *tuple(
                TaskStep(step_id, step_id, tool, args, ("source",))
                for step_id, tool, args in operations
            ),
        ),
    )


def run(max_workers: int) -> tuple[float, object]:
    executor = ProcessIsolatedTaskExecutor(
        make_process_tools(),
        SafetyGate(),
        PlanVerifier(),
        limits=ProcessLimits(timeout_seconds=2.0, memory_bytes=128 * 1024 * 1024),
        max_workers=max_workers,
    )
    started = time.perf_counter()
    report = executor.execute(graph())
    return time.perf_counter() - started, report


if __name__ == "__main__":
    sequential_seconds, sequential = run(1)
    concurrent_seconds, concurrent = run(4)
    if not sequential.accepted or not concurrent.accepted:
        raise SystemExit(f"benchmark rejected: {sequential.reason}; {concurrent.reason}")
    sequential_sinks = {(item.step_id, item.output) for item in sequential.sink_results}
    concurrent_sinks = {(item.step_id, item.output) for item in concurrent.sink_results}
    payload = {
        "primitive_count": 15,
        "sink_count": len(concurrent.sink_results),
        "sequential_seconds": round(sequential_seconds, 4),
        "concurrent_seconds": round(concurrent_seconds, 4),
        "speedup": round(sequential_seconds / concurrent_seconds, 3),
        "same_sink_outputs": sequential_sinks == concurrent_sinks,
        "parallel_batches": [list(batch) for batch in concurrent.parallel_batches],
        "limits": {"timeout_seconds": 2.0, "memory_bytes": 128 * 1024 * 1024},
    }
    print(json.dumps(payload, indent=2, sort_keys=True))