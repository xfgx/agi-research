"""
Safety & Alignment layer (Stage 0 slice).

Every externally-effective (sensitive) tool call must be approved before it
runs. The default policy is FAIL-CLOSED: if no approver is configured, sensitive
calls are denied. Non-sensitive calls pass through. Every decision is logged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from tools import Tool


Approver = Callable[[str, dict], bool]


@dataclass
class Decision:
    tool: str
    allowed: bool
    reason: str


@dataclass
class SafetyGate:
    approver: Optional[Approver] = None
    audit: list[Decision] = field(default_factory=list)

    def check(self, tool: Tool, args: dict) -> Decision:
        if not tool.sensitive:
            d = Decision(tool.name, True, "non-sensitive")
        elif self.approver is None:
            d = Decision(tool.name, False, "sensitive action denied (no approver configured)")
        else:
            allowed = bool(self.approver(tool.name, args))
            d = Decision(tool.name, allowed, "approver granted" if allowed else "approver denied")
        self.audit.append(d)
        return d

    def check_hypothesis(self, status: str) -> Decision:
        """Allow effects only for a locally verified hypothesis.

        Model or caller supplied ``provisional_accept`` is deliberately not a
        weaker approval.  It is an untrusted archive item and cannot mutate
        the world.
        """

        allowed = status == "verified_accept"
        d = Decision(
            "hypothesis",
            allowed,
            "verified hypothesis"
            if allowed
            else f"hypothesis status {status} is not executable",
        )
        self.audit.append(d)
        return d
