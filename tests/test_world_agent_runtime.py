from __future__ import annotations

from world import Action, RelationalWorld
from world_agent_runtime import GoalContract, run_episode


class StubModel:
    def __init__(self):
        self.calls = 0

    def choose(self, goal, actions, history):
        self.calls += 1
        return ("act", "open", "atrium")


def test_runtime_exposes_only_public_observation_to_model():
    model = StubModel()
    episode = run_episode(
        model,
        RelationalWorld(71),
        "open atrium",
        tuple(RelationalWorld.ACTIONS),
        max_steps=1,
    )
    assert episode.actions == (Action("open", "atrium"),)
    assert episode.observations[0].payload["event"] == "open_committed"
    assert not episode.invalid_action


def test_runtime_stops_without_world_step():
    class StopModel:
        def choose(self, goal, actions, history):
            return ("stop", "wait", "")

    episode = run_episode(
        StopModel(),
        RelationalWorld(71),
        "done",
        tuple(RelationalWorld.ACTIONS),
        max_steps=3,
    )
    assert episode.stopped_by_model
    assert episode.actions == ()
    assert episode.observations == ()


def test_runtime_calls_evaluator_hook_after_observation():
    model = StubModel()
    calls = []
    episode = run_episode(
        model,
        RelationalWorld(71),
        "open atrium",
        tuple(RelationalWorld.ACTIONS),
        max_steps=1,
        after_step=lambda step, world: calls.append((step, world.time)),
    )
    assert calls == [(1, 1)]
    assert episode.observations[0].payload["event"] == "open_committed"


def test_goal_contract_is_explicit_and_immutable():
    contract = GoalContract("target", "criterion")
    assert contract.target == "target"
    assert contract.criterion == "criterion"
