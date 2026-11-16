"""Generated task graphs with action protocols absent from prior live runs.

This is an interactive runtime world, not a benchmark-only answer oracle.  The
agent discovers a public affordance graph, chooses among new action protocols,
and must satisfy exact arguments and dependencies at the world boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from world import Action, Observation


@dataclass(frozen=True)
class ProtocolTemplate:
    label: str
    kind: str
    protocol: str
    token: str
    output: str
    rank: int


@dataclass(frozen=True)
class ProtocolTask:
    node_id: str
    label: str
    kind: str
    protocol: str
    argument_hint: str
    output: str
    prerequisites: tuple[str, ...]

    def to_dict(self, completed: bool) -> dict[str, object]:
        return {
            "id": self.node_id,
            "label": self.label,
            "kind": self.kind,
            "protocol": self.protocol,
            "argument_hint": self.argument_hint,
            "expected_output": self.output,
            "prerequisites": list(self.prerequisites),
            "completed": completed,
        }


@dataclass(frozen=True)
class ProtocolGraphSpec:
    seed: int
    family: str
    tasks: tuple[ProtocolTask, ...]

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (parent, task.node_id)
            for task in self.tasks
            for parent in task.prerequisites
        )

    @property
    def protocols(self) -> tuple[str, ...]:
        return tuple(sorted({task.protocol for task in self.tasks}))

    @property
    def shape(self) -> dict[str, int | str]:
        indegrees = [len(task.prerequisites) for task in self.tasks]
        return {
            "family": self.family,
            "nodes": len(self.tasks),
            "edges": len(self.edges),
            "roots": sum(value == 0 for value in indegrees),
            "joins": sum(value > 1 for value in indegrees),
            "protocols": len(self.protocols),
        }


# None of these protocol names appeared in the earlier semantic-graph live run.
_TEMPLATES = (
    ProtocolTemplate("measure_signal", "measurement", "measure", "signal", "measured_signal", 0),
    ProtocolTemplate("sample_temperature", "measurement", "measure", "temperature", "temperature_sample", 0),
    ProtocolTemplate("reconcile_records", "reconciliation", "reconcile", "records", "reconciled_records", 1),
    ProtocolTemplate("normalize_payload", "normalization", "reconcile", "payload", "normalized_payload", 1),
    ProtocolTemplate("redact_secret", "redaction", "redact", "secret", "redacted_payload", 2),
    ProtocolTemplate("commit_bundle", "commitment", "commit", "bundle", "committed_bundle", 3),
    ProtocolTemplate("publish_manifest", "publication", "commit", "manifest", "published_manifest", 4),
    ProtocolTemplate("validate_attestation", "validation", "validate", "attestation", "validated_attestation", 5),
    ProtocolTemplate("release_package", "release", "release", "package", "released_package", 6),
    ProtocolTemplate("audit_lineage", "audit", "audit", "lineage", "audited_lineage", 2),
)
_FAMILIES = ("braided", "layered", "late_join", "staggered")


def _sample_spec(seed: int) -> ProtocolGraphSpec:
    rng = random.Random(seed)
    family = _FAMILIES[rng.randrange(len(_FAMILIES))]
    required = ("measurement", "reconciliation", "redaction", "commitment", "validation")
    selected: list[ProtocolTemplate] = []
    for kind in required:
        selected.append(rng.choice([item for item in _TEMPLATES if item.kind == kind]))
    optional = [item for item in _TEMPLATES if item not in selected]
    rng.shuffle(optional)
    selected.extend(optional[: rng.randrange(2, 5)])
    selected.sort(key=lambda item: (item.rank, rng.random()))

    by_kind: dict[str, list[int]] = {}
    for index, item in enumerate(selected):
        by_kind.setdefault(item.kind, []).append(index)
    parents: list[set[int]] = [set() for _ in selected]
    semantic_parents = {
        "reconciliation": ("measurement",),
        "redaction": ("reconciliation",),
        "commitment": ("redaction", "reconciliation"),
        "publication": ("commitment",),
        "validation": ("commitment", "publication"),
        "release": ("validation",),
        "audit": ("reconciliation", "commitment"),
    }
    for index, item in enumerate(selected):
        prior = list(range(index))
        for kind in semantic_parents.get(item.kind, ()):
            choices = [candidate for candidate in by_kind.get(kind, ()) if candidate < index]
            if choices:
                parents[index].add(rng.choice(choices))
        if prior:
            if family == "braided":
                parents[index].add(rng.choice(prior))
                if index >= 3:
                    parents[index].add(rng.choice(prior))
            elif family == "layered":
                parents[index].add(prior[max(0, index - rng.randrange(1, min(3, index) + 1))])
                if index == len(selected) - 1:
                    parents[index].update(rng.sample(prior, min(2, len(prior))))
            elif family == "late_join":
                if index >= 2:
                    parents[index].add(prior[-1])
                if index >= len(selected) - 2:
                    parents[index].add(rng.choice(prior[:-1] or prior))
            else:
                if index % 3:
                    parents[index].add(prior[-1])
                if index >= 3 and rng.randrange(2):
                    parents[index].add(rng.choice(prior))
    if not any(len(value) > 1 for value in parents) and len(selected) >= 3:
        parents[-1].add(rng.choice(list(range(len(selected) - 1))))

    tasks = tuple(
        ProtocolTask(
            node_id=f"task-{index}",
            label=item.label,
            kind=item.kind,
            protocol=item.protocol,
            argument_hint=f"task-{index}|{item.token}",
            output=item.output,
            prerequisites=tuple(f"task-{parent}" for parent in sorted(parents[index])),
        )
        for index, item in enumerate(selected)
    )
    return ProtocolGraphSpec(seed=seed, family=family, tasks=tasks)


@dataclass(frozen=True)
class _State:
    completed: frozenset[str]


class HeldoutProtocolWorld:
    """A graph world using action protocols not present in prior live runs."""

    ACTIONS = ("inspect", "measure", "reconcile", "redact", "commit", "validate", "release", "audit")

    def __init__(self, seed: int) -> None:
        self.spec = _sample_spec(seed)
        self._time = 0
        self._state = _State(frozenset())
        self._tasks: Mapping[str, ProtocolTask] = {task.node_id: task for task in self.spec.tasks}

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown heldout protocol action")
        self._time += 1
        if action.name == "inspect":
            payload = {
                "event": "affordance_graph",
                "family": self.spec.family,
                "tasks": [task.to_dict(task.node_id in self._state.completed) for task in self.spec.tasks],
                "remaining": [task.node_id for task in self.spec.tasks if task.node_id not in self._state.completed],
            }
        else:
            task_id = action.argument.split("|", 1)[0]
            task = self._tasks.get(task_id)
            if task is None:
                payload = {"event": "task_rejected", "accepted": False, "reason": "unknown_task"}
            else:
                missing = sorted(parent for parent in task.prerequisites if parent not in self._state.completed)
                wrong_protocol = action.name != task.protocol
                wrong_argument = action.argument != task.argument_hint
                duplicate = task.node_id in self._state.completed
                accepted = not missing and not wrong_protocol and not wrong_argument and not duplicate
                if accepted:
                    self._state = _State(self._state.completed | {task.node_id})
                payload = {
                    "event": f"{task.kind}_{'accepted' if accepted else 'rejected'}",
                    "accepted": accepted,
                    "task": task.node_id,
                    "kind": task.kind,
                    "expected_protocol": task.protocol,
                    "expected_argument": task.argument_hint,
                    "missing_prerequisites": missing,
                    "wrong_protocol": wrong_protocol,
                    "wrong_argument": wrong_argument,
                    "output": task.output if accepted else None,
                    "completed_count": len(self._state.completed),
                    "total_count": len(self.spec.tasks),
                }
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _State:
        return self._state
