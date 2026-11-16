"""Seed-generated task graphs for the persistent action runtime.

The graph is not a hand-written mission template.  A seed samples a DAG over a
small vocabulary of public task labels.  The agent must discover the graph,
respect prerequisites, and finish every node using the unchanged one-action-at-
a-time runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from world import Action, Observation


@dataclass(frozen=True)
class TaskNode:
    node_id: str
    label: str
    prerequisites: tuple[str, ...]

    def to_dict(self, completed: bool) -> dict[str, object]:
        return {
            "id": self.node_id,
            "label": self.label,
            "prerequisites": list(self.prerequisites),
            "completed": completed,
        }


@dataclass(frozen=True)
class GeneratedGraphSpec:
    seed: int
    family: str
    nodes: tuple[TaskNode, ...]

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (prerequisite, node.node_id)
            for node in self.nodes
            for prerequisite in node.prerequisites
        )

    @property
    def shape(self) -> dict[str, int | str]:
        indegrees = [len(node.prerequisites) for node in self.nodes]
        return {
            "family": self.family,
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "roots": sum(value == 0 for value in indegrees),
            "joins": sum(value > 1 for value in indegrees),
            "max_prerequisites": max(indegrees, default=0),
        }


_LABELS = (
    "map_site",
    "retrieve_key",
    "open_vault",
    "calibrate_scanner",
    "extract_sample",
    "pack_sample",
    "open_channel",
    "draft_report",
    "dispatch_sample",
    "send_report",
    "read_ack",
    "archive_receipt",
)
_FAMILIES = ("dual_branch", "wide_frontier", "staggered_merge")


def _sample_spec(seed: int) -> GeneratedGraphSpec:
    rng = random.Random(seed)
    family = _FAMILIES[rng.randrange(len(_FAMILIES))]
    count = 7 + rng.randrange(3)
    labels = list(_LABELS)
    rng.shuffle(labels)
    labels = labels[:count]
    order = list(range(count))
    rng.shuffle(order)
    parents: list[set[int]] = [set() for _ in range(count)]

    if family == "dual_branch":
        root_count = 2
        for position in range(root_count, count):
            prior = order[:position]
            parents[order[position]].add(rng.choice(prior))
            if position == count - 1 or rng.randrange(2):
                parents[order[position]].add(rng.choice(prior))
    elif family == "wide_frontier":
        root_count = min(3, count - 1)
        for position in range(root_count, count):
            prior = order[:position]
            parents[order[position]].add(rng.choice(prior))
            if position == count - 1 or rng.randrange(3) == 0:
                parents[order[position]].add(rng.choice(prior))
    else:  # staggered_merge: a narrow spine with occasional independent work
        for position in range(1, count):
            prior = order[:position]
            if position % 3 == 0 and position + 1 < count:
                continue
            parents[order[position]].add(order[position - 1])
            if position >= 3 and rng.randrange(2):
                parents[order[position]].add(rng.choice(prior[:-1] or prior))

    # Every generated graph contains at least one real convergence point.  If
    # the staggered sampler happened to produce only chains, add one edge from
    # an earlier node; this preserves acyclicity while keeping the shape seed-
    # dependent rather than selecting a named mission template.
    if not any(len(value) > 1 for value in parents):
        position = count - 1
        current = order[position]
        candidates = [index for index in order[:position] if index not in parents[current]]
        if candidates:
            parents[current].add(rng.choice(candidates))

    nodes_by_index: dict[int, TaskNode] = {}
    for index, label in enumerate(labels):
        prerequisite_ids = tuple(
            f"task-{parent}" for parent in sorted(parents[index])
        )
        nodes_by_index[index] = TaskNode(f"task-{index}", label, prerequisite_ids)
    nodes = tuple(nodes_by_index[index] for index in order)
    return GeneratedGraphSpec(seed=seed, family=family, nodes=nodes)


@dataclass(frozen=True)
class _GraphState:
    completed: frozenset[str]


class GeneratedGraphWorld:
    """A public-discovery task board with a seed-generated dependency DAG."""

    ACTIONS = ("inspect", "complete")

    def __init__(self, seed: int) -> None:
        self.spec = _sample_spec(seed)
        self._time = 0
        self._state = _GraphState(frozenset())
        self._nodes: Mapping[str, TaskNode] = {
            node.node_id: node for node in self.spec.nodes
        }

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown generated graph action")
        self._time += 1
        if action.name == "inspect":
            payload = {
                "event": "task_graph",
                "family": self.spec.family,
                "tasks": [
                    node.to_dict(node.node_id in self._state.completed)
                    for node in self.spec.nodes
                ],
                "remaining": [
                    node.node_id
                    for node in self.spec.nodes
                    if node.node_id not in self._state.completed
                ],
            }
        else:
            node = self._nodes.get(action.argument)
            if node is None:
                payload = {
                    "event": "task_rejected",
                    "accepted": False,
                    "reason": "unknown_task",
                    "task": action.argument,
                }
            else:
                missing = sorted(
                    prerequisite
                    for prerequisite in node.prerequisites
                    if prerequisite not in self._state.completed
                )
                already_done = node.node_id in self._state.completed
                accepted = not missing and not already_done
                if accepted:
                    self._state = _GraphState(
                        self._state.completed | {node.node_id}
                    )
                payload = {
                    "event": "task_completed" if accepted else "task_rejected",
                    "accepted": accepted,
                    "task": node.node_id,
                    "label": node.label,
                    "missing_prerequisites": missing,
                    "already_completed": already_done,
                    "completed_count": len(self._state.completed),
                    "total_count": len(self.spec.nodes),
                }
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _GraphState:
        return self._state
