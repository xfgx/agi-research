from __future__ import annotations

from withheld_world import ParcelWorld
from world import Action


def test_parcel_world_requires_delivery_sequence():
    world = ParcelWorld(101)
    assert not world._audit_hidden_state().delivered
    world.step(Action("scan"))
    world.step(Action("travel", "dock"))
    world.step(Action("take"))
    world.step(Action("travel", "delta"))
    world.step(Action("place"))
    assert world._audit_hidden_state().delivered
