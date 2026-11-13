"""Held-out multi-step benchmark over local, non-network tools."""
from __future__ import annotations

import json

from cognitive_loop import TaskExecutor
from episodic_trace import EpisodicStore
from memory import Memory
from safety import SafetyGate
from task_graph import PlanVerifier, TaskGraph, TaskStep
from tools import calculator, make_memory_tools, write_note


def cases():
    memory = Memory()
    memory_tools = make_memory_tools(memory)
    tools = {"calculator": calculator, **memory_tools, "write_note": write_note}
    return tools, (
        TaskGraph(
            goal="remember and recall",
            steps=(
                TaskStep("remember", "remember", tool="remember",
                         args={"key": "color", "value": "blue"}),
                TaskStep("recall", "recall", tool="recall",
                         args={"key": "color"}, depends_on=("remember",)),
            ),
        ),
        TaskGraph(
            goal="calculate twice",
            steps=(
                TaskStep("first", "calculate", tool="calculator",
                         args={"expression": "4*11"}),
                TaskStep("second", "calculate", tool="calculator",
                         args={"expression": "5+7"}, depends_on=("first",)),
            ),
        ),
        TaskGraph(
            goal="write note",
            steps=(TaskStep("write", "write", tool="write_note",
                            args={"text": "held-out"}, sensitive=True),),
        ),
    )


def run() -> dict[str, int]:
    tools, graphs = cases()
    episodes = EpisodicStore()
    executor = TaskExecutor(tools, SafetyGate(), PlanVerifier(), episodes)
    accepted = 0
    refused = 0
    for index, graph in enumerate(graphs):
        report = executor.execute(graph, f"held-out-{index}")
        if report.accepted:
            accepted += 1
        else:
            refused += 1
    return {"cases": len(graphs), "accepted": accepted, "refused": refused}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))