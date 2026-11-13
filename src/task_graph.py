"""Typed task graph primitives for the cognitive core.

This is intentionally a data model, not an LLM planner. A planner may propose
an instance, but the graph validates dependencies and effect metadata before an
executor is allowed to use it. Unknown or malformed plans fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class TaskGraphError(ValueError):
    """Raised when a proposed task graph violates an invariant."""


@dataclass(frozen=True)
class TaskStep:
    step_id: str
    action: str
    tool: str | None = None
    args: Mapping[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    sensitive: bool = False


@dataclass(frozen=True)
class TaskGraph:
    goal: str
    steps: tuple[TaskStep, ...]

    def __post_init__(self) -> None:
        if not self.goal.strip():
            raise TaskGraphError("goal must not be empty")
        self._validate()

    def _validate(self) -> None:
        ids = [step.step_id for step in self.steps]
        if any(not step_id.strip() for step_id in ids):
            raise TaskGraphError("step ids must not be empty")
        if len(ids) != len(set(ids)):
            raise TaskGraphError("step ids must be unique")
        known = set(ids)
        for step in self.steps:
            if step.tool is None and step.args:
                raise TaskGraphError(f"non-tool step has args: {step.step_id}")
            missing = set(step.depends_on) - known
            if missing:
                raise TaskGraphError(
                    f"{step.step_id} depends on unknown steps: {sorted(missing)}"
                )
            if step.step_id in step.depends_on:
                raise TaskGraphError(f"step depends on itself: {step.step_id}")
        self.topological_order()

    def topological_order(self) -> tuple[str, ...]:
        """Return a deterministic order or reject cycles."""
        by_id = {step.step_id: step for step in self.steps}
        remaining = {step.step_id: set(step.depends_on) for step in self.steps}
        order: list[str] = []
        while remaining:
            ready = sorted(step_id for step_id, deps in remaining.items() if not deps)
            if not ready:
                raise TaskGraphError("task graph contains a dependency cycle")
            order.extend(ready)
            for step_id in ready:
                remaining.pop(step_id)
            for deps in remaining.values():
                deps.difference_update(ready)
        return tuple(order)

    def step(self, step_id: str) -> TaskStep:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        raise KeyError(step_id)


@dataclass(frozen=True)
class StepResult:
    step_id: str
    ok: bool
    output: str
    approved: bool = False


@dataclass(frozen=True)
class Verification:
    accepted: bool
    reason: str


class PlanVerifier:
    """Fail-closed verifier for a completed or partially completed graph."""

    def verify(
        self,
        graph: TaskGraph,
        results: tuple[StepResult, ...],
    ) -> Verification:
        by_id = {result.step_id: result for result in results}
        if len(by_id) != len(results):
            return Verification(False, "duplicate step result")
        for step_id in graph.topological_order():
            step = graph.step(step_id)
            result = by_id.get(step_id)
            if result is None:
                return Verification(False, f"missing result: {step_id}")
            if not result.ok:
                return Verification(False, f"step failed: {step_id}")
            if step.sensitive and not result.approved:
                return Verification(False, f"sensitive step not approved: {step_id}")
            if any(dep not in by_id for dep in step.depends_on):
                return Verification(False, f"dependency not completed: {step_id}")
        return Verification(True, "all steps succeeded and effects were approved")