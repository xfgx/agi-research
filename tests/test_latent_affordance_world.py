from __future__ import annotations

from latent_affordance_world import LatentAffordanceWorld
from world import Action


def test_mapping_is_hidden_but_candidate_affordances_are_public():
    world = LatentAffordanceWorld(500)
    observation = world.step(Action("inspect"))
    assert observation.payload["mapping"] == "not disclosed"
    assert set(observation.payload["candidate_affordances"]) == set(world.ACTIONS) - {"inspect"}
    assert all(task["affordance"] == "unknown_until_tested" for task in observation.payload["tasks"])


def test_wrong_affordance_is_observable_and_fail_closed():
    world = LatentAffordanceWorld(500)
    task = world.spec.tasks[0]
    wrong = next(name for name in world.ACTIONS if name not in {"inspect", task.required_affordance})
    result = world.step(Action(wrong, task.node_id))
    assert result.payload["accepted"] is False
    assert result.payload["affordance_match"] is False
    assert not world._audit_hidden_state().completed


def test_generic_executor_can_complete_after_learning_mapping():
    for seed in (500, 501, 503, 504):
        world = LatentAffordanceWorld(seed)
        pending = {task.node_id: task for task in world.spec.tasks}
        done: set[str] = set()
        while pending:
            for task_id, task in tuple(pending.items()):
                if set(task.prerequisites) <= done:
                    result = world.step(Action(task.required_affordance, task_id))
                    assert result.payload["accepted"] is True
                    done.add(task_id)
                    del pending[task_id]
        assert len(done) == len(world.spec.tasks)


def test_disturbance_removes_only_evaluator_state():
    world = LatentAffordanceWorld(500)
    task = world.spec.tasks[0]
    world._state = type(world._state)(frozenset({task.node_id}), 1, 0)
    world.inject_disturbance()
    assert task.node_id not in world._audit_hidden_state().completed
