from __future__ import annotations

from generated_mission_world import GeneratedMissionWorld
from world import Action


def test_generated_mission_accepts_its_generated_spec():
    world = GeneratedMissionWorld(171)
    spec = world.spec
    world.step(Action("travel", "dock"))
    world.step(Action("take"))
    world.step(Action("travel", spec.target))
    world.step(Action("place", spec.target))
    world.step(Action("open_mailbox"))
    world.step(Action("write_message", spec.message))
    world.step(Action("send_message"))
    world.step(Action("read_receipt"))
    state = world._audit_hidden_state()
    assert state.delivered and state.receipt and state.message == spec.message


def test_generated_mission_disturbance_resets_unfinished_progress():
    world = GeneratedMissionWorld(171)
    world.step(Action("travel", "dock"))
    world.step(Action("take"))
    world.inject_disturbance()
    state = world._audit_hidden_state()
    assert not state.delivered
    assert not state.carrying
    assert state.parcel_location == "dock"
