from __future__ import annotations

from complex_mission_world import ComplexMissionWorld
from world import Action


def test_complex_mission_enforces_ordered_subgoals():
    world = ComplexMissionWorld(151)
    assert not world.step(Action("open_mailbox")).payload["accepted"]
    world.step(Action("travel", "dock"))
    world.step(Action("take"))
    world.step(Action("travel", "delta"))
    world.step(Action("place", "delta"))
    assert world.step(Action("open_mailbox")).payload["accepted"]
    world.step(Action("write_message", "ORBIT"))
    world.step(Action("send_message"))
    assert world.step(Action("read_receipt")).payload["accepted"]
    state = world._audit_hidden_state()
    assert state.delivered and state.receipt
