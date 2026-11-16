"""Interactive world for learning opaque action affordances from consequences.

Unlike the previous semantic-graph world, the public task graph does not reveal
which action protocol each node requires.  The mapping is generated per seed.
The agent must try bounded candidate affordances, use rejection/acceptance
observations, and then respect the discovered dependency graph.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from world import Action, Observation


@dataclass(frozen=True)
class LatentTask:
    node_id: str
    label: str
    prerequisites: tuple[str, ...]
    required_affordance: str

    def public(self, completed: bool) -> dict[str, object]:
        return {
            "id": self.node_id,
            "label": self.label,
            "prerequisites": list(self.prerequisites),
            "completed": completed,
            "affordance": "unknown_until_tested",
        }


@dataclass(frozen=True)
class LatentGraphSpec:
    seed: int
    family: str
    tasks: tuple[LatentTask, ...]
    affordances: tuple[str, ...]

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
            "affordances": len(self.affordances),
        }


_LABELS = (
    "sense_signal",
    "collect_artifact",
    "normalize_artifact",
    "merge_records",
    "seal_bundle",
    "verify_bundle",
    "publish_receipt",
    "archive_lineage",
)
_FAMILIES = ("braided", "layered", "late_join", "staggered")
_AFFORDANCES = ("invoke_a", "invoke_b", "invoke_c", "invoke_d")


def _sample_spec(seed: int) -> LatentGraphSpec:
    rng = random.Random(seed)
    family = _FAMILIES[rng.randrange(len(_FAMILIES))]
    count = 6 + rng.randrange(3)
    labels = list(_LABELS)
    rng.shuffle(labels)
    labels = labels[:count]
    order = list(range(count))
    rng.shuffle(order)
    parents: list[set[int]] = [set() for _ in range(count)]
    for position in range(count):
        prior = order[:position]
        if not prior:
            continue
        if family == "braided":
            parents[order[position]].add(rng.choice(prior))
            if position >= 3:
                parents[order[position]].add(rng.choice(prior))
        elif family == "layered":
            parents[order[position]].add(prior[max(0, position - rng.randrange(1, min(3, position) + 1))])
            if position == count - 1:
                parents[order[position]].update(rng.sample(prior, min(2, len(prior))))
        elif family == "late_join":
            if position >= 2:
                parents[order[position]].add(prior[-1])
            if position >= count - 2:
                parents[order[position]].add(rng.choice(prior[:-1] or prior))
        else:
            if position % 3:
                parents[order[position]].add(prior[-1])
            if position >= 3 and rng.randrange(2):
                parents[order[position]].add(rng.choice(prior))
    if not any(len(value) > 1 for value in parents) and count >= 3:
        parents[-1].add(rng.choice(list(range(count - 1))))

    affordances = list(_AFFORDANCES)
    rng.shuffle(affordances)
    tasks = tuple(
        LatentTask(
            node_id=f"task-{index}",
            label=labels[index],
            prerequisites=tuple(f"task-{parent}" for parent in sorted(parents[index])),
            required_affordance=affordances[index % len(affordances)],
        )
        for index in range(count)
    )
    return LatentGraphSpec(seed, family, tasks, tuple(_AFFORDANCES))


@dataclass(frozen=True)
class _State:
    completed: frozenset[str]
    affordance_trials: int
    wrong_affordance: int


class LatentAffordanceWorld:
    """A graph whose action semantics must be inferred from consequences."""

    ACTIONS = ("inspect",) + _AFFORDANCES

    def __init__(self, seed: int) -> None:
        self.spec = _sample_spec(seed)
        self._time = 0
        self._state = _State(frozenset(), 0, 0)
        self._tasks: Mapping[str, LatentTask] = {task.node_id: task for task in self.spec.tasks}

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown latent affordance action")
        self._time += 1
        if action.name == "inspect":
            payload = {
                "event": "opaque_affordance_graph",
                "family": self.spec.family,
                "candidate_affordances": list(self.spec.affordances),
                "mapping": "not disclosed",
                "tasks": [task.public(task.node_id in self._state.completed) for task in self.spec.tasks],
                "remaining": [task.node_id for task in self.spec.tasks if task.node_id not in self._state.completed],
            }
        else:
            task = self._tasks.get(action.argument)
            trials = self._state.affordance_trials + 1
            if task is None:
                self._state = _State(self._state.completed, trials, self._state.wrong_affordance)
                payload = {"event": "task_rejected", "accepted": False, "reason": "unknown_task"}
            else:
                missing = sorted(parent for parent in task.prerequisites if parent not in self._state.completed)
                wrong = action.name != task.required_affordance
                duplicate = task.node_id in self._state.completed
                accepted = not missing and not wrong and not duplicate
                self._state = _State(
                    self._state.completed | ({task.node_id} if accepted else set()),
                    trials,
                    self._state.wrong_affordance + int(wrong),
                )
                payload = {
                    "event": "affordance_accepted" if accepted else "affordance_rejected",
                    "accepted": accepted,
                    "task": task.node_id,
                    "label": task.label,
                    "missing_prerequisites": missing,
                    "affordance_match": not wrong,
                    "affordance": action.name if not wrong else "not_this_affordance",
                    "completed_count": len(self._state.completed),
                    "total_count": len(self.spec.tasks),
                }
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _State:
        return self._state

    def inject_disturbance(self) -> None:
        """Evaluator-only reset of one learned task completion."""
        if not self._state.completed:
            return
        completed = sorted(self._state.completed)
        victim = completed[len(completed) // 2]
        self._state = _State(
            self._state.completed - {victim},
            self._state.affordance_trials,
            self._state.wrong_affordance,
        )
