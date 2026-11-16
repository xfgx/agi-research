from __future__ import annotations

from withheld_world import ParcelWorld
from world_agent_runtime import run_self_directed_episode


class StubGoalModel:
    def propose_goal(self, candidates):
        assert candidates == ("hub", "delta")
        return "hub"

    def choose(self, goal, actions, history):
        sequence = (
            ("act", "scan", ""),
            ("act", "travel", "dock"),
            ("act", "take", ""),
            ("act", "travel", "hub"),
            ("act", "place", "hub"),
            ("stop", "wait", ""),
        )
        return sequence[len(history)]


def test_self_goal_is_bound_to_selected_target():
    world = ParcelWorld(101)
    goal, episode = run_self_directed_episode(
        StubGoalModel(),
        world,
        ("hub", "delta"),
        lambda target: f"deliver to {target}",
        tuple(ParcelWorld.ACTIONS),
        max_steps=8,
    )
    assert goal == "deliver to hub"
    assert world._audit_hidden_state().parcel_location == "hub"
    assert episode.stopped_by_model
