"""A withheld world implementation for action-policy transfer.

This world is intentionally not one of the Phase 0 mechanics.  It exposes a
small parcel-delivery environment with hidden initial placement and a learned
route.  The agent receives only consequences from ``step``.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from world import Action, Observation


@dataclass(frozen=True)
class _ParcelState:
    location: str
    parcel_location: str
    carrying: bool
    delivered: bool


class ParcelWorld:
    """Persistent delivery world with hidden route and parcel placement."""

    ACTIONS = ("scan", "travel", "take", "place")
    LOCATIONS = ("hub", "dock", "delta")

    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        # The agent is not told the route; scan consequences reveal exits.
        if rng.randrange(2):
            self._routes = {
                "hub": ("dock", "delta"),
                "dock": ("hub",),
                "delta": ("hub",),
            }
        else:
            self._routes = {
                "hub": ("dock",),
                "dock": ("hub", "delta"),
                "delta": ("dock",),
            }
        self._time = 0
        self._state = _ParcelState("hub", "dock", False, False)

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if action.name not in self.ACTIONS:
            raise ValueError(f"unknown action: {action.name}")
        self._time += 1
        if action.name == "scan":
            payload = {
                "event": "scan",
                "location": self._state.location,
                "exits": self._routes[self._state.location],
                "parcel_here": self._state.parcel_location == self._state.location,
                "carrying": self._state.carrying,
                "delivered": self._state.delivered,
            }
        elif action.name == "travel":
            destination = action.argument
            if destination not in self._routes[self._state.location]:
                payload = {"event": "travel_rejected", "accepted": False}
            else:
                self._state = _ParcelState(
                    destination,
                    self._state.parcel_location,
                    self._state.carrying,
                    self._state.delivered,
                )
                payload = {"event": "travel", "accepted": True, "location": destination}
        elif action.name == "take":
            accepted = (
                not self._state.carrying
                and not self._state.delivered
                and self._state.parcel_location == self._state.location
            )
            if accepted:
                self._state = _ParcelState(
                    self._state.location, "carried", True, False
                )
            payload = {"event": "take", "accepted": accepted, "carrying": self._state.carrying}
        else:
            target = action.argument or "delta"
            accepted = (
                self._state.carrying
                and target in self.LOCATIONS
                and self._state.location == target
            )
            if accepted:
                self._state = _ParcelState(target, target, False, True)
            payload = {
                "event": "place",
                "accepted": accepted,
                "target": target,
                "delivered": self._state.delivered,
            }
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _ParcelState:
        return self._state
