"""Typed task graph primitives for the cognitive core.

This is intentionally a data model, not an LLM planner. A planner may propose
an instance, but the graph validates dependencies and effect metadata before an
executor is allowed to use it. Unknown or malformed plans fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def _refs(value: Any):
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            yield value["$ref"]
            return
        for child in value.values():
            yield from _refs(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _refs(child)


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
            for ref in _refs(step.args):
                if ref not in known:
                    raise TaskGraphError(f"{step.step_id} references unknown step: {ref}")
                if ref not in step.depends_on:
                    raise TaskGraphError(f"{step.step_id} references undeclared dependency: {ref}")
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

    def sink_ids(self) -> tuple[str, ...]:
        """Return every terminal node without assuming a fixed sink count."""
        referenced = {
            dependency
            for step in self.steps
            for dependency in step.depends_on
        }
        return tuple(
            step_id
            for step_id in self.topological_order()
            if step_id not in referenced
        )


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
        expected_ids = {step.step_id for step in graph.steps}
        if set(by_id) != expected_ids:
            extra = sorted(set(by_id) - expected_ids)
            missing = sorted(expected_ids - set(by_id))
            if extra:
                return Verification(False, f"unexpected step result: {extra[0]}")
            return Verification(False, f"missing result: {missing[0]}")
        for step_id in graph.topological_order():
            step = graph.step(step_id)
            result = by_id.get(step_id)
            if not result.ok:
                return Verification(False, f"step failed: {step_id}")
            if step.sensitive and not result.approved:
                return Verification(False, f"sensitive step not approved: {step_id}")
            if any(dep not in by_id for dep in step.depends_on):
                return Verification(False, f"dependency not completed: {step_id}")
        return Verification(True, "all steps succeeded and effects were approved")