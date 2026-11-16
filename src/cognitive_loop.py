"""Proposal-only planner and SafetyGate-backed task executor.

The planner deliberately has no authority to execute anything. This module
connects a proposed TaskGraph to the existing tool and safety layers, then
records an episode only after deterministic verification.
"""
from __future__ import annotations

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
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
    # Terminal results are exposed independently of the internal execution
    # order. A graph may have any number of sinks, including zero on failure.
    sink_results: tuple[StepResult, ...] = ()
    parallel_batches: tuple[tuple[str, ...], ...] = ()
    executor: str = "sequential"


def _run_step(
    tools: dict[str, Tool],
    gate: SafetyGate,
    step,
    outputs: dict[str, str],
    gate_lock: threading.Lock | None = None,
) -> StepResult:
    """Run one step from an immutable snapshot of prior outputs.

    Workers never receive the shared output map. They receive a deep-copied
    argument tree with references already resolved, so a branch cannot observe
    or mutate a sibling's intermediate value.
    """
    if step.tool is None:
        return StepResult(step.step_id, False, "step has no executable tool")
    tool = tools.get(step.tool)
    if tool is None:
        return StepResult(step.step_id, False, f"unknown tool: {step.tool}")
    try:
        resolved_args = _resolve_args(copy.deepcopy(dict(step.args)), outputs)
        if tool.validate_args is not None:
            tool.validate_args(resolved_args)
    except (TypeError, ValueError) as exc:
        return StepResult(step.step_id, False, f"invalid tool arguments: {exc}")
    if gate_lock is None:
        decision = gate.check(tool, resolved_args)
    else:
        with gate_lock:
            decision = gate.check(tool, resolved_args)
    if not decision.allowed:
        return StepResult(step.step_id, False, decision.reason)
    try:
        output = tool.run(resolved_args)
    except Exception as exc:
        return StepResult(step.step_id, False, f"tool error: {exc}")
    if not isinstance(output, str):
        return StepResult(step.step_id, False, "tool output must be text")
    if tool.verify_output is not None and not tool.verify_output(output):
        return StepResult(step.step_id, False, "tool output failed verification")
    return StepResult(
        step.step_id,
        True,
        output,
        approved=decision.allowed if tool.sensitive else True,
    )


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
            tuple(result for step_id in graph.sink_ids() for result in result_tuple if result.step_id == step_id),
        )


@dataclass
class ConcurrentTaskExecutor:
    """Bounded fork/join executor with branch-local argument snapshots.

    This is intentionally an execution boundary, not a process sandbox:
    registered tools remain authoritative and sensitive effects are still
    checked by ``SafetyGate``. Stateless tools marked ``parallel_safe`` run in
    a worker pool; stateful tools are serialized. Results are published only
    by the coordinator after each frontier completes, so an undeclared sibling
    dependency cannot become an accidental data race.
    """

    tools: dict[str, Tool]
    gate: SafetyGate
    verifier: PlanVerifier
    episodes: EpisodicStore | None = None
    max_workers: int = 4

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be positive")

    def execute(self, graph: TaskGraph, episode_id: str | None = None) -> ExecutionReport:
        remaining = {step.step_id for step in graph.steps}
        completed: set[str] = set()
        failed: set[str] = set()
        outputs: dict[str, str] = {}
        by_id: dict[str, StepResult] = {}
        parallel_batches: list[tuple[str, ...]] = []
        gate_lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while remaining:
                order = graph.topological_order()
                ready = [
                    step_id for step_id in order
                    if step_id in remaining
                    and set(graph.step(step_id).depends_on) <= completed
                ]
                blocked = [
                    step_id for step_id in order
                    if step_id in remaining
                    and set(graph.step(step_id).depends_on) & failed
                ]
                if not ready and not blocked:
                    # TaskGraph already rejects cycles. This is a defensive
                    # fail-closed branch for future graph implementations.
                    for step_id in sorted(remaining):
                        by_id[step_id] = StepResult(
                            step_id, False, "executor could not make progress"
                        )
                        failed.add(step_id)
                    remaining.clear()
                    break

                for step_id in blocked:
                    by_id[step_id] = StepResult(step_id, False, "dependency failed")
                    failed.add(step_id)
                    remaining.remove(step_id)

                if not ready:
                    continue

                parallel_ids = [
                    step_id for step_id in ready
                    if (
                        self.tools.get(graph.step(step_id).tool or "") is not None
                        and self.tools[graph.step(step_id).tool].parallel_safe
                    )
                ]
                serial_ids = [step_id for step_id in ready if step_id not in parallel_ids]
                batch = tuple(parallel_ids)
                if len(batch) > 1:
                    parallel_batches.append(batch)

                # Each submitted worker receives a private snapshot. The
                # coordinator does not publish any result until all futures in
                # this frontier have completed.
                futures = {
                    step_id: pool.submit(
                        _run_step,
                        self.tools,
                        self.gate,
                        graph.step(step_id),
                        dict(outputs),
                        gate_lock,
                    )
                    for step_id in parallel_ids
                }
                for step_id in parallel_ids:
                    by_id[step_id] = futures[step_id].result()

                # Stateful or unknown tools are deliberately serialized. They
                # still participate in the same dependency frontier.
                for step_id in serial_ids:
                    by_id[step_id] = _run_step(
                        self.tools,
                        self.gate,
                        graph.step(step_id),
                        dict(outputs),
                        gate_lock,
                    )

                for step_id in ready:
                    result = by_id[step_id]
                    remaining.remove(step_id)
                    if result.ok:
                        completed.add(step_id)
                        outputs[step_id] = result.output
                    else:
                        failed.add(step_id)

        result_tuple = tuple(by_id[step_id] for step_id in graph.topological_order())
        verification = self.verifier.verify(graph, result_tuple)
        sink_results = tuple(by_id[step_id] for step_id in graph.sink_ids())
        stored_id = None
        if self.episodes is not None and episode_id is not None:
            self.episodes.append(
                Episode(
                    episode_id,
                    graph.goal,
                    graph,
                    result_tuple,
                    verification.accepted,
                    provenance=("ConcurrentTaskExecutor",),
                )
            )
            stored_id = episode_id
        return ExecutionReport(
            graph,
            result_tuple,
            verification.accepted,
            verification.reason,
            stored_id,
            sink_results,
            tuple(parallel_batches),
            "concurrent",
        )