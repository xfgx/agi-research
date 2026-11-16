"""Proposal-only planner and SafetyGate-backed task executor.

The planner deliberately has no authority to execute anything. This module
connects a proposed TaskGraph to the existing tool and safety layers, then
records an episode only after deterministic verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from episodic_trace import Episode, EpisodicStore
from safety import SafetyGate
from task_graph import PlanVerifier, StepResult, TaskGraph
from tools import Tool


def _resolve_args(value, outputs):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            ref = value["$ref"]
            if not isinstance(ref, str) or ref not in outputs:
                raise ValueError(f"unavailable step reference: {ref}")
            return outputs[ref]
        return {key: _resolve_args(child, outputs) for key, child in value.items()}
    if isinstance(value, list):
        return [_resolve_args(child, outputs) for child in value]
    return value


class Planner(Protocol):
    def propose(self, goal: str) -> TaskGraph | None: ...


@dataclass
class StaticPlanner:
    """Offline planner used for deterministic tests and replay."""

    plans: dict[str, TaskGraph]

    def propose(self, goal: str) -> TaskGraph | None:
        return self.plans.get(goal)


@dataclass(frozen=True)
class ExecutionReport:
    graph: TaskGraph
    results: tuple[StepResult, ...]
    accepted: bool
    reason: str
    episode_id: str | None = None


@dataclass
class TaskExecutor:
    tools: dict[str, Tool]
    gate: SafetyGate
    verifier: PlanVerifier
    episodes: EpisodicStore | None = None

    def execute(self, graph: TaskGraph, episode_id: str | None = None) -> ExecutionReport:
        results: list[StepResult] = []
        completed: set[str] = set()
        outputs: dict[str, str] = {}
        for step_id in graph.topological_order():
            step = graph.step(step_id)
            if any(dependency not in completed for dependency in step.depends_on):
                results.append(StepResult(step_id, False, "dependency failed"))
                continue
            if step.tool is None:
                results.append(StepResult(step_id, False, "step has no executable tool"))
                continue
            tool = self.tools.get(step.tool)
            if tool is None:
                results.append(StepResult(step_id, False, f"unknown tool: {step.tool}"))
                continue
            try:
                resolved_args = _resolve_args(dict(step.args), outputs)
                if tool.validate_args is not None:
                    tool.validate_args(resolved_args)
            except (TypeError, ValueError) as exc:
                results.append(StepResult(step_id, False, f"invalid tool arguments: {exc}"))
                continue
            decision = self.gate.check(tool, resolved_args)
            if not decision.allowed:
                results.append(StepResult(step_id, False, decision.reason))
                continue
            try:
                output = tool.run(resolved_args)
            except Exception as exc:
                results.append(StepResult(step_id, False, f"tool error: {exc}"))
                continue
            if not isinstance(output, str):
                results.append(StepResult(step_id, False, "tool output must be text"))
                continue
            if tool.verify_output is not None and not tool.verify_output(output):
                results.append(StepResult(step_id, False, "tool output failed verification"))
                continue
            results.append(
                StepResult(
                    step_id,
                    True,
                    output,
                    approved=decision.allowed if tool.sensitive else True,
                )
            )
            completed.add(step_id)
            outputs[step_id] = output

        result_tuple = tuple(results)
        verification = self.verifier.verify(graph, result_tuple)
        stored_id = None
        if self.episodes is not None and episode_id is not None:
            self.episodes.append(
                Episode(
                    episode_id,
                    graph.goal,
                    graph,
                    result_tuple,
                    verification.accepted,
                    provenance=("TaskExecutor",),
                )
            )
            stored_id = episode_id
        return ExecutionReport(
            graph,
            result_tuple,
            verification.accepted,
            verification.reason,
            stored_id,
        )