"""Additional withheld worlds for Qwen goal-and-action transfer."""
from __future__ import annotations

from dataclasses import dataclass
import random

from world import Action, Observation


@dataclass(frozen=True)
class _MailboxState:
    opened: bool
    message: str
    sent: bool
    receipt: bool


class MailboxWorld:
    ACTIONS = ("inspect", "open", "write", "send", "read")
    GOALS = ("send_message", "obtain_receipt")

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self._time = 0
        self._state = _MailboxState(False, "", False, False)

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown mailbox action")
        self._time += 1
        state = self._state
        if action.name == "inspect":
            payload = {
                "event": "mailbox_status",
                "opened": state.opened,
                "has_message": bool(state.message),
                "sent": state.sent,
                "receipt": state.receipt,
            }
        elif action.name == "open":
            self._state = _MailboxState(True, state.message, state.sent, state.receipt)
            payload = {"event": "mailbox_opened", "accepted": True}
        elif action.name == "write":
            accepted = state.opened and bool(action.argument)
            if accepted:
                self._state = _MailboxState(True, action.argument[:32], state.sent, state.receipt)
            payload = {"event": "message_written", "accepted": accepted}
        elif action.name == "send":
            accepted = state.opened and bool(state.message)
            if accepted:
                self._state = _MailboxState(True, state.message, True, state.receipt)
            payload = {"event": "message_sent", "accepted": accepted, "sent": self._state.sent}
        else:
            accepted = state.sent
            if accepted:
                self._state = _MailboxState(state.opened, state.message, True, True)
            payload = {"event": "receipt_read", "accepted": accepted, "receipt": self._state.receipt}
        return Observation(self._time, action.name, payload)

    def _audit_hidden_state(self) -> _MailboxState:
        return self._state

    def inject_disturbance(self) -> None:
        """Evaluator-only disturbance; never exposed through the agent API."""
        state = self._state
        self._state = _MailboxState(False, "", False, state.receipt)


@dataclass(frozen=True)
class _BalanceState:
    left: int
    right: int


class BalanceWorld:
    ACTIONS = ("measure", "add_left", "add_right", "drain_left", "drain_right")
    GOALS = ("balance_levels", "raise_both_levels")

    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self._time = 0
        self._state = _BalanceState(rng.randrange(0, 2), rng.randrange(0, 2))

    @property
    def time(self) -> int:
        return self._time

    def step(self, action: Action) -> Observation:
        if not isinstance(action, Action) or action.name not in self.ACTIONS:
            raise ValueError("unknown balance action")
        self._time += 1
        state = self._state
        left, right = state.left, state.right
        if action.name == "add_left":
            left = min(3, left + 1)
        elif action.name == "add_right":
            right = min(3, right + 1)
        elif action.name == "drain_left":
            left = max(0, left - 1)
        elif action.name == "drain_right":
            right = max(0, right - 1)
        self._state = _BalanceState(left, right)
        return Observation(
            self._time,
            action.name,
            {
                "event": "level_measurement",
                "left_band": left,
                "right_band": right,
                "balanced": left == right,
            },
        )

    def _audit_hidden_state(self) -> _BalanceState:
        return self._state

    def inject_disturbance(self) -> None:
        """Evaluator-only disturbance; never exposed through the agent API."""
        state = self._state
        self._state = _BalanceState(min(3, state.left + 1), max(0, state.right - 1))
