"""Seed-generated DAGs whose nodes have different public operation semantics.

This extends graph transfer without changing the one-action Qwen runtime.  A
seed now samples both the dependency structure and a typed task vocabulary:
observation/check tasks, collection/transform tasks, composition, messaging,
and confirmation.  The world enforces the declared action and argument for
each node at the effect boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from world import Action, Observation


@dataclass(frozen=True)
class SemanticTemplate:
    label: str
    kind: str
    action: str
    token: str
    output: str
    rank: int


@dataclass(frozen=True)
class SemanticTask:
    node_id: str
    label: str
    kind: str
    action: str
    argument_hint: str
    output: str
    prerequisites: tuple[str, ...]

    def to_dict(self, completed: bool) -> dict[str, object]:
        return {
            "id": self.node_id,
            "label": self.label,
            "kind": self.kind,
            "action": self.action,
            "argument_hint": self.argument_hint,
            "expected_output": self.output,
            "prerequisites": list(self.prerequisites),
            "completed": completed,
        }


@dataclass(frozen=True)
class SemanticGraphSpec:
    seed: int
    family: str
    tasks: tuple[SemanticTask, ...]

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (parent, task.node_id)
            for task in self.tasks
            for parent in task.prerequisites
        )

    @property
    def shape(self) -> dict[str, int | str]:
        indegrees = [len(task.prerequisites) for task in self.tasks]
        return {
            "family": self.family,
            "nodes": len(self.tasks),
            "edges": len(self.edges),
            "roots": sum(value == 0 for value in indegrees),
            "joins": sum(value > 1 for value in indegrees),
            "semantic_kinds": len({task.kind for task in self.tasks}),
            "check_tasks": sum(task.action == "check" for task in self.tasks),
            "perform_tasks": sum(task.action == "perform" for task in self.tasks),
        }


_TEMPLATES = (
    SemanticTemplate("observe_route", "observe", "check", "route", "route_map", 0),
    SemanticTemplate("collect_key", "collect", "perform", "key", "key_artifact", 1),
    SemanticTemplate("collect_sample", "collect", "perform", "sample", "raw_sample", 1),
    SemanticTemplate("transform_sample", "transform", "perform", "sample", "normalized_sample", 2),
    SemanticTemplate("calibrate_sensor", "transform", "perform", "sensor", "calibrated_sensor", 2),
    SemanticTemplate("compose_packet", "compose", "perform", "packet", "sealed_packet", 3),
    SemanticTemplate("draft_report", "write", "perform", "report", "draft_report", 4),
    SemanticTemplate("send_packet", "send", "perform", "packet", "packet_sent", 5),
    SemanticTemplate("send_report", "send", "perform", "report", "report_sent", 5),
    SemanticTemplate("confirm_receipt", "confirm", "check", "receipt", "receipt_confirmed", 6),
    SemanticTemplate("compare_readings", "compare", "check", "readings", "comparison", 3),
    SemanticTemplate("archive_result", "archive", "perform", "record", "archived_record", 7),
)
_FAMILIES = ("braided_branches", "layered_frontier", "late_join", "staggered_merge")


def _select_templates(rng: random.Random) -> list[SemanticTemplate]:
    required_kinds = ("observe", "collect", "transform", "compose", "send", "confirm")
    selected: list[SemanticTemplate] = []
    for kind in required_kinds:
        choices = [template for template in _TEMPLATES if template.kind == kind]
        selected.append(rng.choice(choices))
    optional = [template for template in _TEMPLATES if template not in selected]
    rng.shuffle(optional)
    selected.extend(optional[: rng.randrange(2, 5)])
    rng.shuffle(selected)
    return sorted(selected, key=lambda template: (template.rank, rng.random()))


def _sample_spec(seed: int) -> SemanticGraphSpec:
    rng = random.Random(seed)
    family = _FAMILIES[rng.randrange(len(_FAMILIES))]
    templates = _select_templates(rng)
    node_by_kind: dict[str, list[int]] = {}
    for index, template in enumerate(templates):
        node_by_kind.setdefault(template.kind, []).append(index)

    parents: list[set[int]] = [set() for _ in templates]
    for index, template in enumerate(templates):
        prior = list(range(index))
        semantic_parent_kinds = {
            "transform": ("collect",),
            "compose": ("transform", "observe"),
            "write": ("compose", "compare"),
            "send": ("compose", "write"),
            "confirm": ("send",),
            "archive": ("confirm", "send"),
            "compare": ("observe", "transform"),
        }.get(template.kind, ())
        for kind in semantic_parent_kinds:
            candidates = [candidate for candidate in node_by_kind.get(kind, ()) if candidate < index]
            if candidates:
                parents[index].add(rng.choice(candidates))
        if prior:
            if family == "braided_branches":
                parents[index].add(rng.choice(prior))
                if index >= 3:
                    parents[index].add(rng.choice(prior))
            elif family == "layered_frontier":
                parents[index].add(prior[max(0, index - rng.randrange(1, min(index, 3) + 1))])
                if index == len(templates) - 1:
                    parents[index].update(rng.sample(prior, min(2, len(prior))))
            elif family == "late_join":
                if index < 2:
                    continue
                parents[index].add(prior[-1])
                if index >= len(templates) - 2:
                    parents[index].add(rng.choice(prior[:-1] or prior))
            else:
                if index % 3 != 0:
                    parents[index].add(prior[-1])
                if index >= 3 and rng.randrange(2):
                    parents[index].add(rng.choice(prior))

    if not any(len(value) > 1 for value in parents) and len(templates) >= 3:
        parents[-1].add(rng.choice(list(range(len(templates) - 1))))

    tasks: list[SemanticTask] = []
    for index, template in enumerate(templates):
        task_id = f"task-{index}"
        tasks.append(
            SemanticTask(
                node_id=task_id,
                label=template.label,
                kind=template.kind,
                action=template.action,
                argument_hint=f"{task_id}|{template.token}",
                output=template.output,
                prerequisites=tuple(f"task-{parent}" for parent in sorted(parents[index])),
            )
        )
    return SemanticGraphSpec(seed=seed, family=family, tasks=tuple(tasks))


@dataclass(frozen=True)
class _SemanticState:
    completed: frozenset[str]


class GeneratedSemanticGraphWorld:
    """A generated typed task graph exposed through generic action calls."""

    ACTIONS = ("inspect", "perform", "check")

    def __init__(self, seed: int) -> None:
        self.spec = _sample_spec(seed)
        self._time = 0
        self._state = _SemanticState(frozenset())
        self._tasks: Mapping[str, SemanticTask] = {
            task.node_id: task for task in self.spec.tasks
        }

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown semantic graph action")
        self._time += 1
        if action.name == "inspect":
            payload = {
                "event": "semantic_task_graph",
                "family": self.spec.family,
                "tasks": [
                    task.to_dict(task.node_id in self._state.completed)
                    for task in self.spec.tasks
                ],
                "remaining": [
                    task.node_id for task in self.spec.tasks
                    if task.node_id not in self._state.completed
                ],
            }
        else:
            task = self._tasks.get(action.argument.split("|", 1)[0])
            if task is None:
                payload = {"event": "task_rejected", "accepted": False, "reason": "unknown_task"}
            else:
                missing = sorted(
                    parent for parent in task.prerequisites
                    if parent not in self._state.completed
                )
                wrong_action = action.name != task.action
                wrong_argument = action.argument != task.argument_hint
                already_done = task.node_id in self._state.completed
                accepted = not missing and not wrong_action and not wrong_argument and not already_done
                if accepted:
                    self._state = _SemanticState(self._state.completed | {task.node_id})
                payload = {
                    "event": f"{task.kind}_{'accepted' if accepted else 'rejected'}",
                    "accepted": accepted,
                    "task": task.node_id,
                    "kind": task.kind,
                    "expected_action": task.action,
                    "expected_argument": task.argument_hint,
                    "missing_prerequisites": missing,
                    "wrong_action": wrong_action,
                    "wrong_argument": wrong_argument,
                    "already_completed": already_done,
                    "output": task.output if accepted else None,
                    "completed_count": len(self._state.completed),
                    "total_count": len(self.spec.tasks),
                }
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _SemanticState:
        return self._state
