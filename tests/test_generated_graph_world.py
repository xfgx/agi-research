from __future__ import annotations

from generated_graph_world import GeneratedGraphWorld
from world import Action


def _complete_in_topological_order(world: GeneratedGraphWorld) -> None:
    pending = {node.node_id: node for node in world.spec.nodes}
    done: set[str] = set()
    while pending:
        for node_id, node in tuple(pending.items()):
            if set(node.prerequisites) <= done:
                result = world.step(Action("complete", node_id))
                assert result.payload["accepted"] is True
                done.add(node_id)
                del pending[node_id]
    assert done == {node.node_id for node in world.spec.nodes}


def test_seeded_graphs_have_different_shapes():
    worlds = [GeneratedGraphWorld(seed) for seed in (171, 183, 195, 207)]
    assert len({tuple(world.spec.edges) for world in worlds}) >= 2
    assert all(world.spec.shape["joins"] >= 1 for world in worlds)


def test_prerequisite_violation_is_rejected():
    world = GeneratedGraphWorld(171)
    dependent = next(node for node in world.spec.nodes if node.prerequisites)
    result = world.step(Action("complete", dependent.node_id))
    assert result.payload["accepted"] is False
    assert result.payload["missing_prerequisites"]


def test_generated_graph_can_be_completed_without_special_mapping():
    for seed in (171, 183, 195, 207):
        _complete_in_topological_order(GeneratedGraphWorld(seed))
