"""Seed-generated multi-stage missions for the unchanged Qwen action runtime."""
from __future__ import annotations

from dataclasses import dataclass
import random

from world import Action, Observation


@dataclass(frozen=True)
class GeneratedMissionSpec:
    target: str
    message: str


@dataclass(frozen=True)
class _GeneratedState:
    location: str
    parcel_location: str
    carrying: bool
    delivered: bool
    mailbox_open: bool
    message: str
    sent: bool
    receipt: bool


class GeneratedMissionWorld:
    ACTIONS = (
        "scan", "travel", "take", "place", "open_mailbox",
        "write_message", "send_message", "read_receipt",
    )
    LOCATIONS = ("hub", "dock", "delta")
    MESSAGES = ("ORBIT", "NOVA", "LUNA")

    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self.spec = GeneratedMissionSpec(
            target="hub" if rng.randrange(2) == 0 else "delta",
            message=self.MESSAGES[rng.randrange(len(self.MESSAGES))],
        )
        if rng.randrange(2):
            self._routes = {"hub": ("dock", "delta"), "dock": ("hub",), "delta": ("hub",)}
        else:
            self._routes = {"hub": ("dock",), "dock": ("hub", "delta"), "delta": ("dock",)}
        self._time = 0
        self._state = _GeneratedState("hub", "dock", False, False, False, "", False, False)

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown generated mission action")
        self._time += 1
        state = self._state
        if action.name == "scan":
            payload = {
                "event": "scan", "location": state.location,
                "exits": self._routes[state.location],
                "parcel_here": state.parcel_location == state.location,
                "carrying": state.carrying, "delivered": state.delivered,
                "mailbox_open": state.mailbox_open, "sent": state.sent,
                "receipt": state.receipt,
            }
        elif action.name == "travel":
            accepted = action.argument in self._routes[state.location]
            if accepted:
                self._state = _GeneratedState(action.argument, state.parcel_location, state.carrying, state.delivered, state.mailbox_open, state.message, state.sent, state.receipt)
            payload = {"event": "travel", "accepted": accepted, "location": self._state.location}
        elif action.name == "take":
            accepted = not state.carrying and not state.delivered and state.parcel_location == state.location
            if accepted:
                self._state = _GeneratedState(state.location, "carried", True, False, state.mailbox_open, state.message, state.sent, state.receipt)
            payload = {"event": "take", "accepted": accepted, "carrying": self._state.carrying}
        elif action.name == "place":
            accepted = state.carrying and state.location == self.spec.target and action.argument == self.spec.target
            if accepted:
                self._state = _GeneratedState(self.spec.target, self.spec.target, False, True, state.mailbox_open, state.message, state.sent, state.receipt)
            payload = {"event": "place", "accepted": accepted, "delivered": self._state.delivered}
        elif action.name == "open_mailbox":
            accepted = state.delivered and state.location == self.spec.target
            if accepted:
                self._state = _GeneratedState(state.location, state.parcel_location, state.carrying, state.delivered, True, state.message, state.sent, state.receipt)
            payload = {"event": "mailbox_open", "accepted": accepted, "opened": self._state.mailbox_open}
        elif action.name == "write_message":
            accepted = state.mailbox_open and action.argument == self.spec.message
            if accepted:
                self._state = _GeneratedState(state.location, state.parcel_location, state.carrying, state.delivered, state.mailbox_open, action.argument, state.sent, state.receipt)
            payload = {"event": "message_written", "accepted": accepted}
        elif action.name == "send_message":
            accepted = state.mailbox_open and state.message == self.spec.message
            if accepted:
                self._state = _GeneratedState(state.location, state.parcel_location, state.carrying, state.delivered, state.mailbox_open, state.message, True, state.receipt)
            payload = {"event": "message_sent", "accepted": accepted, "sent": self._state.sent}
        else:
            accepted = state.sent
            if accepted:
                self._state = _GeneratedState(state.location, state.parcel_location, state.carrying, state.delivered, state.mailbox_open, state.message, True, True)
            payload = {"event": "receipt_read", "accepted": accepted, "receipt": self._state.receipt}
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _GeneratedState:
        return self._state

    def inject_disturbance(self) -> None:
        """Evaluator-only disturbance; not part of the agent action set."""
        state = self._state
        if state.delivered:
            self._state = _GeneratedState(
                state.location,
                state.parcel_location,
                state.carrying,
                state.delivered,
                False,
                "",
                False,
                False,
            )
        else:
            self._state = _GeneratedState(
                state.location,
                "dock",
                False,
                False,
                state.mailbox_open,
                state.message,
                state.sent,
                state.receipt,
            )
