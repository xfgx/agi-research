from __future__ import annotations

from heldout_protocol_world import HeldoutProtocolWorld
from world import Action


def test_holdout_protocols_are_not_the_previous_action_vocabulary():
    worlds = [HeldoutProtocolWorld(seed) for seed in (400, 401, 403, 404, 413)]
    assert all("measure" in world.spec.protocols for world in worlds)
    assert all("validate" in world.spec.protocols for world in worlds)
    assert all(len(world.spec.protocols) >= 5 for world in worlds)
    assert len({world.spec.family for world in worlds}) == 4


def test_protocol_and_argument_contract_is_fail_closed():
    world = HeldoutProtocolWorld(400)
    task = world.spec.tasks[0]
    wrong = next(protocol for protocol in world.ACTIONS if protocol not in {"inspect", task.protocol})
    result = world.step(Action(wrong, task.argument_hint))
    assert result.payload["accepted"] is False
    assert result.payload["wrong_protocol"] is True
    result = world.step(Action(task.protocol, task.node_id + "|tampered"))
    assert result.payload["accepted"] is False
    assert result.payload["wrong_argument"] is True


def test_generic_topological_executor_completes_holdout_graphs():
    for seed in (400, 401, 403, 404, 413):
        world = HeldoutProtocolWorld(seed)
        pending = {task.node_id: task for task in world.spec.tasks}
        done: set[str] = set()
        while pending:
            for task_id, task in tuple(pending.items()):
                if set(task.prerequisites) <= done:
                    result = world.step(Action(task.protocol, task.argument_hint))
                    assert result.payload["accepted"] is True
                    done.add(task_id)
                    del pending[task_id]
        assert len(done) == len(world.spec.tasks)
