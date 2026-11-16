from __future__ import annotations

from generated_semantic_graph_world import GeneratedSemanticGraphWorld
from world import Action


def test_seeded_runs_have_semantic_and_graph_diversity():
    worlds = [GeneratedSemanticGraphWorld(seed) for seed in (301, 313, 325, 337, 349)]
    assert len({tuple(world.spec.edges) for world in worlds}) >= 3
    assert len({world.spec.family for world in worlds}) >= 2
    assert all(world.spec.shape["semantic_kinds"] >= 5 for world in worlds)
    assert all(world.spec.shape["check_tasks"] >= 2 for world in worlds)


def test_declared_action_and_argument_are_enforced():
    world = GeneratedSemanticGraphWorld(301)
    task = world.spec.tasks[0]
    wrong_action = "check" if task.action == "perform" else "perform"
    result = world.step(Action(wrong_action, task.argument_hint))
    assert result.payload["accepted"] is False
    assert result.payload["wrong_action"] is True
    result = world.step(Action(task.action, task.node_id + "|wrong"))
    assert result.payload["accepted"] is False
    assert result.payload["wrong_argument"] is True


def test_generic_executor_can_complete_all_semantic_graphs():
    for seed in (301, 313, 325, 337, 349):
        world = GeneratedSemanticGraphWorld(seed)
        pending = {task.node_id: task for task in world.spec.tasks}
        completed: set[str] = set()
        while pending:
            for task_id, task in tuple(pending.items()):
                if set(task.prerequisites) <= completed:
                    result = world.step(Action(task.action, task.argument_hint))
                    assert result.payload["accepted"] is True
                    completed.add(task_id)
                    del pending[task_id]
        assert len(completed) == len(world.spec.tasks)
